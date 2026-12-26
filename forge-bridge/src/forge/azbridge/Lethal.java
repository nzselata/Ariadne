package forge.azbridge;

import java.util.HashSet;
import java.util.List;
import java.util.Set;

import forge.game.Game;
import forge.game.ability.AbilityUtils;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.cost.Cost;
import forge.game.cost.CostPart;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostSacrifice;
import forge.game.phase.PhaseHandler;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

/**
 * The arithmetic behind {@link NetAgent#lethalPick}: how much a candidate takes off the opponent's life on its own.
 * Every answer here is a LOWER bound on what the play does -- an amount it cannot read (a variable X, a condition) is
 * not counted -- so a candidate it calls lethal is lethal unless something outside the play intervenes, which is
 * what the game-copy confirmation (burn) or the opponent's response (pumps) decides.
 */
public final class Lethal {

    /** Zero this class's counters at the start of every SelfPlay batch (a serve JVM plays many). Read only for reports. */
    static void resetCounters() {
        GUARDED.set(0);
        REACH_BURN.set(0);
        REACH_DEATH.set(0);
        REACH_FORCED.set(0);
        TARGET_LETHAL.set(0);
    }

    private Lethal() {
    }

    private static final String WUBRG = "WUBRG";
    /** Pump activations counted at most: past it a pump is lethal on any board the solver meets. */
    static final int MAX_REPEATS = 20;

    /** How many times a pump's mana can be paid, up to {@code cap}; -1 when it cannot be said (nothing counted). */
    interface Repeats {
        int of(SpellAbility sa, int cap);
    }

    /**
     * THIS combat's answer: the planner's count from {@code who}'s sources now (ManaPlans.maxRepeats), memoised in
     * {@code memo} for the caller's scope (a declaration: no outcome changes the sources).
     */
    static Repeats plannerRepeats(Player who, java.util.Map<SpellAbility, Integer> memo) {
        return (sa, cap) -> memo.computeIfAbsent(sa, x -> ManaPlans.maxRepeats(x, who, cap));
    }

    /** A NEXT turn's answer, for the crack-back and race models: the planner on that turn's sources
     *  (ManaPlans.maxRepeatsNextTurn, kept by the mana table). */
    static Repeats nextTurnRepeats(Player who) {
        return (sa, cap) -> ManaPlans.maxRepeatsNextTurn(sa, who, cap);
    }

    /**
     * Damage or life loss this candidate deals to the opponent's face: DealDamage / LoseLife parts aimed at them, by
     * the bundled target (which belongs to the first targeted part, as the probe casts it) or by an untargeted
     * Defined that names opponents or every player, DamageAll parts whose ValidPlayers include them (Earthquake), and
     * an unconditional part at the controller of a creature of theirs the option targets (Chandra's Outrage).
     * {@code x}: the X the amounts are read at (the option's X or a bound on it, XDecision); null reads an amount that
     * depends on X at whatever X the ability holds now, which before its cast is none.
     */
    static int faceAmount(ExternalDecisionOption opt, Player me, Integer x) {
        final SpellAbility sa = opt.sourceAbility;
        if (sa == null || opt.isPass) {
            return 0;
        }
        if (x == null) {
            return faceAmount0(opt, sa);
        }
        // the amount reads X from the root (Count$xPaid): set there for the read, and put back
        final SpellAbility root = sa.getRootAbility();
        final Integer xBefore = root.getXManaCostPaid();
        root.setXManaCostPaid(x);
        try {
            return faceAmount0(opt, sa);
        } finally {
            root.setXManaCostPaid(xBefore);
        }
    }

    private static int faceAmount0(ExternalDecisionOption opt, SpellAbility sa) {
        final boolean bundledOpp = opt.secondaryIsPlayerEntity && !opt.secondaryOwnedByDecider;
        int total = 0;
        boolean firstTargeted = true;
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            final String amt = api == ApiType.DealDamage || api == ApiType.DamageAll ? x.getParam("NumDmg")
                    : api == ApiType.LoseLife ? x.getParam("LifeAmount") : null;
            boolean hits = false;
            if (api == ApiType.DamageAll) {
                final String vp = x.getParam("ValidPlayers");
                hits = vp != null && (vp.contains("Opponent") || vp.equals("Player"));
            } else if (x.usesTargeting()) {
                hits = firstTargeted && bundledOpp;
                firstTargeted = false;
            } else if (amt != null && "TargetedController".equals(x.getParam("Defined"))) {
                // Chandra's Outrage: 2 to the controller of the creature it targets, theirs by the bundled target;
                // a conditional link ("if it died", kicked) is no lower bound and is not counted
                hits = !opt.secondaryIsPlayerEntity && opt.secondaryEntityId >= 0 && !opt.secondaryOwnedByDecider
                        && x.getMapParams().keySet().stream().noneMatch(k -> k.startsWith("Condition"));
            } else if (amt != null) {
                final String d = x.getParam("Defined");
                hits = d != null && (d.contains("Opponent") || d.equals("Player"));
            }
            if (amt == null || !hits) {
                continue;
            }
            try {
                total += Math.max(0, AbilityUtils.calculateAmount(x.getHostCard(), amt, x));
            } catch (RuntimeException e) {
                Failures.fail("Lethal.faceAmount", e);
                // an amount it cannot read is not counted
            }
        }
        return total;
    }

    /**
     * After blocks on our own turn: the pump candidate on an unblocked attacker whose repeatable total, added to the
     * damage our unblocked attackers already deal, covers the opponent's life; the largest such total, then the
     * policy's preference. When the unblocked damage already covers it, the pass. -1 when neither applies.
     */
    static int pumpPick(Game g, Player me, Player opp, List<ExternalDecisionOption> options, float[] logits) {
        FODDER_GUARD.remove();
        if (CombatSolver.lifeGuarded(opp)) {
            return -1;                                     // their life is not arithmetic: no pump is proven lethal
        }
        final PhaseHandler ph = g.getPhaseHandler();
        if (ph == null || ph.getPhase() != PhaseType.COMBAT_DECLARE_BLOCKERS || !me.equals(ph.getPlayerTurn())) {
            return -1;
        }
        final Combat c = ph.getCombat();
        if (c == null) {
            return -1;
        }
        final Set<Card> free = new HashSet<>();
        int unblocked = 0;
        for (Card a : c.getAttackers()) {
            if (!me.equals(a.getController()) || c.isBlocked(a) || !opp.equals(c.getDefenderPlayerByAttacker(a))) {
                continue;
            }
            free.add(a);
            unblocked += Math.max(0, CardStats.damage(a) + pendingPump(g, me, a)[0]);
        }
        final int life = opp.getLife();
        if (free.isEmpty()) {
            return -1;
        }
        if (unblocked >= life) {
            // *** LETHAL ON BOARD: PASS. *** Combat damage finishes the game; any action now can only take damage away
            // -- a pump whose sacrifice cost, with the fodder gone, took the pumper itself before damage.
            for (int i = 0; i < options.size(); i++) {
                if (options.get(i).isPass) {
                    return i;
                }
            }
            return -1;
        }
        final Repeats reps = plannerRepeats(me, new java.util.HashMap<>());
        PUMP_NEED.remove();
        int best = -1;
        int bestAdd = 0;
        int bestPer = 0;
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption opt = options.get(i);
            final SpellAbility sa = opt.sourceAbility;
            if (opt.isPass || sa == null || sa.getApi() != ApiType.Pump) {
                continue;
            }
            if (sacrificesItself(sa)) {
                continue;
            }
            final int n;
            try {
                n = CombatTricks.num(sa, "NumAtt");
            } catch (RuntimeException e) {
                Failures.fail("Lethal.pumpPick", e);
                continue;
            }
            if (n <= 0) {
                continue;
            }
            Card target = null;
            if (sa.usesTargeting()) {
                if (opt.secondaryIsPlayerEntity) {
                    continue;
                }
                for (Card a : free) {
                    if (a.getId() == opt.secondaryEntityId) {
                        target = a;
                    }
                }
            } else {
                final String d = sa.getParam("Defined");
                if (d == null || "Self".equals(d)) {
                    target = sa.getHostCard();
                }
            }
            if (target == null || !free.contains(target)) {
                continue;
            }
            int add = sa.isActivatedAbility() ? total(sa, n, me, free, null, reps) : n;
            // *** A PUMP THAT COSTS TOUGHNESS STOPS BEFORE IT KILLS. *** +1/-1 (Aetherling) counted as +1 power walked an
            // unblocked 4/5 to 9/0 against 10 life: every activation looked lethal, the stacked ones were not counted,
            // and the creature died before damage. Activations stop at one toughness left, our pumps already on the
            // stack included.
            final int cap = toughnessCap(sa, target, pendingPump(g, me, target)[1]);
            add = Math.min(add, n * cap);
            if (add <= 0) {
                continue;
            }
            if (unblocked + add >= life && (best < 0 || add > bestAdd || (add == bestAdd && logits[i] > logits[best]))) {
                best = i;
                bestAdd = add;
                bestPer = n * (target.hasDoubleStrike() ? 2 : 1);
            }
        }
        if (best >= 0) {
            final SpellAbility sa = options.get(best).sourceAbility;
            if (sa.isActivatedAbility() && bestPer > 0) {
                // the activations this line still makes, this one included: the live cast pays its part of them
                PUMP_NEED.set(new Object[]{sa, (life - unblocked + bestPer - 1) / bestPer});
            }
            if (sa.getPayCosts() != null && sa.getPayCosts().hasSpecificCostType(CostSacrifice.class)) {
                final int n = Math.max(0, CombatTricks.num(sa, "NumAtt"));   // read above for this very candidate
                FODDER_GUARD.set(new Object[]{sa.getHostCard(), new HashSet<>(free), n});
            }
        }
        return best;
    }

    /**
     * *** A LETHAL PUMP'S SACRIFICE NEVER FEEDS THE DAMAGE THAT MAKES IT LETHAL. *** Paying a sacrifice cost is its
     * own choice, made by Forge's AI chooser: forced to pump for lethal, the seat fed an unblocked attacker and then
     * the pumper itself to the cost. While a lethal pump is paid, {@link #fodder} (called from the patched
     * ComputerUtil.chooseSacrificeType) offers the creatures the count assumed, in its order: never the pumper,
     * the free fodder while any is left, and only then an unblocked attacker that deals less than the pump adds. Keyed on the pumping card, so any other
     * sacrifice on this thread is untouched; set when the pump is chosen, replaced at the next choice.
     */
    static final ThreadLocal<Object[]> FODDER_GUARD = new ThreadLocal<>();

    /** {ability, activations}: the pump {@link #pumpPick} just picked and how many activations its lethal line still
     *  makes, this one included (NetAgent stages this cast's part of their joint payment); unset otherwise. */
    static final ThreadLocal<Object[]> PUMP_NEED = new ThreadLocal<>();

    /** The sacrifice choices for a cost of {@code ability}, minus the guarded creatures while its lethal pump is paid. */
    public static forge.game.card.CardCollection fodder(SpellAbility ability, boolean effect,
                                                       forge.game.card.CardCollection typeList) {
        final Object[] g = FODDER_GUARD.get();
        if (g == null || effect || ability == null || ability.getHostCard() == null || !ability.getHostCard().equals(g[0])) {
            if (!effect && DRAIN_GUARD.get() != null) {
                final List<Card> d = drainLast(ability, typeList);
                if (d.size() < typeList.size()) {
                    return new forge.game.card.CardCollection(d);
                }
            }
            return typeList;
        }
        @SuppressWarnings("unchecked") final Set<Card> free = (Set<Card>) g[1];
        final int n = (Integer) g[2];
        final Card host = (Card) g[0];
        // the free fodder first; only when none is left, an unblocked attacker that deals less than the pump adds
        final forge.game.card.CardCollection out = new forge.game.card.CardCollection();
        for (Card c : typeList) {
            if (!c.equals(host) && !free.contains(c)) {
                out.add(c);
            }
        }
        if (out.isEmpty()) {
            for (Card c : typeList) {
                if (!c.equals(host) && free.contains(c) && CardStats.damage(c) < n) {
                    out.add(c);
                }
            }
        }
        GUARDED.incrementAndGet();
        return out;
    }

    static final java.util.concurrent.atomic.AtomicLong GUARDED = new java.util.concurrent.atomic.AtomicLong();

    /** A cost that sacrifices the pumping card itself ends its damage: never a lethal pump. */
    static boolean sacrificesItself(SpellAbility sa) {
        final Cost cost = sa.getPayCosts();
        if (cost == null) {
            return false;
        }
        for (CostPart part : cost.getCostParts()) {
            if (part instanceof CostSacrifice && ((CostSacrifice) part).payCostFromSource()) {
                return true;
            }
        }
        return false;
    }

    /** Does {@code a} have an ability {@link #pumpTotal} could count? The solver asks once per card per declaration. */
    static boolean canPump(Card a) {
        for (SpellAbility sa : a.getSpellAbilities()) {
            try {
                if (sa.isActivatedAbility() && !sa.isManaAbility() && sa.getApi() == ApiType.Pump && !sa.usesTargeting()
                        && !sa.hasParam("SorcerySpeed") && !sa.hasParam("ActivationPhases") && !sacrificesItself(sa)
                        && (sa.getParam("Defined") == null || "Self".equals(sa.getParam("Defined")))
                        && sa.getParam("NumAtt") != null) {
                    return true;
                }
            } catch (RuntimeException ignored) {
                Failures.fail("Lethal.canPump", ignored);
                // an unreadable ability is not a pump this can count
            }
        }
        return false;
    }

    /** Does any pump {@link #pumpTotal} counts on {@code a} have a sacrifice cost (so its total depends on the outcome)? */
    static boolean sacPump(Card a) {
        for (SpellAbility sa : a.getSpellAbilities()) {
            if (sa.isActivatedAbility() && sa.getApi() == ApiType.Pump && sa.getPayCosts() != null
                    && sa.getPayCosts().hasSpecificCostType(CostSacrifice.class)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Our pump total on {@code a} alone, for the combat solver's outcome: its best activated pump (its mana activations
     * counted by {@code reps}: this combat's planner or a next turn's counts, sacrifice paid from creatures that are neither in
     * {@code free} nor {@code gone}), at least 0. Only one pumper is counted, as for the opponent's pumps: mana pumps
     * share one pool.
     */
    static int pumpTotal(Card a, Player me, Set<Card> free, Set<Integer> gone, Repeats reps) {
        int best = 0;
        for (SpellAbility sa : a.getSpellAbilities()) {
            try {
                if (!sa.isActivatedAbility() || sa.isManaAbility() || sa.getApi() != ApiType.Pump
                        || sa.usesTargeting() || sa.hasParam("SorcerySpeed") || sa.hasParam("ActivationPhases")
                        || sacrificesItself(sa)) {
                    continue;
                }
                final String d = sa.getParam("Defined");
                if (d != null && !"Self".equals(d)) {
                    continue;
                }
                final int n = CombatTricks.num(sa, "NumAtt");
                if (n <= 0) {
                    continue;
                }
                best = Math.max(best, Math.min(total(sa, n, me, free, gone, reps), n * toughnessCap(sa, a, 0)));
            } catch (RuntimeException ignored) {
                Failures.fail("Lethal.pumpTotal", ignored);
                // a variable amount or an unusual cost: not counted
            }
        }
        return best;
    }

    /**
     * Activations of pump {@code sa} on {@code c} before it dies to its own toughness cost: unlimited for a pump that
     * does not lower toughness, else as many as leave it at least one toughness ({@code pendingDef}: toughness our
     * pumps already on the stack will add or take).
     */
    static int toughnessCap(SpellAbility sa, Card c, int pendingDef) {
        int d = 0;
        try {
            d = CombatTricks.num(sa, "NumDef");
        } catch (RuntimeException e) {
            Failures.fail("Lethal.toughnessCap", e);
            return Integer.MAX_VALUE / 64;
        }
        if (d == Integer.MIN_VALUE) {
            return Integer.MAX_VALUE / 64;                 // a toughness change not modelled (counted by num)
        }
        if (d >= 0) {
            return Integer.MAX_VALUE / 64;
        }
        final int left = c.getNetToughness() - c.getDamage() + pendingDef;
        return Math.max(0, (left - 1) / -d);
    }

    /**
     * {power, toughness} our pumps on the stack will add to {@code c} when they resolve: a fixed NumAtt/NumDef of our
     * own Pump that is defined as its host (and that host is {@code c}) or targets {@code c}.
     */
    static int[] pendingPump(Game g, Player me, Card c) {
        final int[] out = new int[2];
        for (forge.game.spellability.SpellAbilityStackInstance si : g.getStack()) {
            final SpellAbility x = si.getSpellAbility();
            if (x == null || x.getApi() != ApiType.Pump || !me.equals(x.getActivatingPlayer())) {
                continue;
            }
            boolean on = false;
            final String d = x.getParam("Defined");
            if (!x.usesTargeting() && (d == null || "Self".equals(d))) {
                on = c.equals(x.getHostCard());
            } else if (x.getTargets() != null) {
                for (forge.game.GameObject o : x.getTargets()) {
                    on |= c.equals(o);
                }
            }
            if (!on) {
                continue;
            }
            try {
                final int att = CombatTricks.num(x, "NumAtt");
                final int def = CombatTricks.num(x, "NumDef");
                if (att != Integer.MIN_VALUE && def != Integer.MIN_VALUE) {
                    out[0] += att;
                    out[1] += def;
                }
            } catch (RuntimeException ignored) {
                Failures.fail("Lethal.pendingPump", ignored);
                // a variable amount: not counted
            }
        }
        return out;
    }


    /**
     * The power an activated pump adds at {@code n} per activation, activated as often as it can be paid for now: by
     * its mana ({@code reps}: how many activations its mana pays) and by its sacrifice, each one adding what {@link #sacrificeGains} says. Any other cost counts once.
     */
    private static int total(SpellAbility sa, int n, Player me, Set<Card> free, Set<Integer> gone, Repeats reps) {
        final Cost cost = sa.getPayCosts();
        if (cost == null || cost.hasTapCost()) {
            return n;
        }
        int acts = Integer.MAX_VALUE;
        boolean counted = false;
        List<Integer> gains = null;
        for (CostPart part : cost.getCostParts()) {
            if (part instanceof CostPartMana) {
                final forge.card.mana.ManaCost mc = cost.getTotalMana();
                if (mc == null || mc.getCMC() <= 0) {
                    continue;
                }
                final int left = Math.max(0, Math.min(MAX_REPEATS, CombatTricks.activationsLeft(sa)));
                final int m = reps.of(sa, left);
                acts = Math.min(acts, Math.max(0, m));            // -1: a cost the planner cannot say about pays nothing
                counted = true;
            } else if (part instanceof CostSacrifice) {
                final CostSacrifice cs = (CostSacrifice) part;
                final Integer per = cs.convertAmount();
                if (per != null && per != 1) {
                    return n;                   // several creatures per activation: counted once, as offered
                }
                gains = sacrificeGains(sa, cs, n, me, free, gone);
                acts = Math.min(acts, gains.size());
                counted = true;
            } else {
                return 1;
            }
        }
        if (!counted) {
            return n;
        }
        acts = Math.min(acts, Math.max(0, CombatTricks.activationsLeft(sa)));
        acts = Math.max(0, acts);
        if (gains == null) {
            return n * acts;
        }
        int sum = 0;
        for (int k = 0; k < acts && k < gains.size(); k++) {
            sum += gains.get(k);            // best first
        }
        return sum;
    }

    /**
     * *** A SACRIFICE ADDS THE PUMP AND TAKES AWAY WHAT THE FODDER WOULD HAVE DEALT. *** Per activation: a creature
     * that is not an unblocked attacker (nor dead in the outcome) adds all n; another unblocked attacker of power p adds
     * n - p, so only one smaller than the pump is worth it (an unblocked 1/1 into a +2/+2 outlet is +1); never the
     * pumper. Sorted best first: the free fodder, then the unblocked attackers by the least damage they give up.
     */
    private static List<Integer> sacrificeGains(SpellAbility sa, CostSacrifice cs, int n, Player me, Set<Card> free,
                                                Set<Integer> gone) {
        final List<Integer> g = new java.util.ArrayList<>();
        for (Card x : forge.game.card.CardLists.getValidCards(me.getCardsIn(ZoneType.Battlefield),
                cs.getType().split(";"), me, sa.getHostCard(), sa)) {
            if (x.equals(sa.getHostCard()) || (gone != null && gone.contains(x.getId()))) {
                continue;
            }
            final int add = free.contains(x) ? n - Math.max(0, CardStats.damage(x)) : n;
            if (add > 0) {
                g.add(add);
            }
        }
        g.sort(java.util.Collections.reverseOrder());
        return g;
    }

    // ========================================================================================= LETHAL ACROSS ACTIONS

    /*
     * *** A WIN THAT TAKES SEVERAL ACTIONS IS STILL ARITHMETIC. *** The single-candidate checks above miss two burn
     * spells that together cover the opponent's life, and the aristocrats' kill: sacrifice creatures to an outlet while a
     * Blood Artist-style permanent drains on every death. Both are a sum over things we can do right now, paid from one
     * pool of mana, and a policy that has to learn them from rare labels misses wins it had. So, at a spell decision:
     *
     * <ul>
     *   <li>BURN: the face damage of the burn and drain candidates ({@link #faceAmount}, one per card), in every set we
     *       can pay for together from our untapped sources ({@link CombatTricks#pay}, colours included);</li>
     *   <li>DEATHS: with what mana the burn leaves, one sacrifice outlet used once per creature it can take, each death
     *       draining what our death triggers make the opponent lose ({@link #drains}, read from each trigger's own
     *       effect, never a card name), the outlet's own face damage added, any drain that costs mana paid while it
     *       can be. Our drain permanents are fed LAST: each one's death drains for itself and then takes its trigger
     *       out of every later death.</li>
     * </ul>
     *
     * When the total covers their life, the first step is taken (an outlet use before any burn: a death cannot be
     * countered), and every later decision re-checks, so the line continues exactly while it still adds up. While a
     * line is live ({@link #LINE}), our drain triggers are aimed at the opponent and their optional payments accepted
     * ({@link #linePick}), and a sacrifice cost never takes a drain permanent while other fodder is left
     * ({@link #DRAIN_GUARD}). Every amount is a lower bound (an X or a condition counts 0), a life total that is not
     * plain arithmetic ({@link CombatSolver#lifeGuarded}) is never attacked, and the state alone decides, so a
     * rollout's replays take the same line.
     */
    /** {game id, turn, opponent id} while a line found by {@link #reachPick} is being played on this thread. */
    static final ThreadLocal<int[]> LINE = new ThreadLocal<>();
    /** {outlet host, our drain permanents}: the creatures a sacrifice for that outlet takes last. */
    static final ThreadLocal<Object[]> DRAIN_GUARD = new ThreadLocal<>();
    static final java.util.concurrent.atomic.AtomicLong REACH_BURN = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong REACH_DEATH = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong REACH_FORCED = new java.util.concurrent.atomic.AtomicLong();
    /** Burn candidates enumerated together at most: the strongest this many, every subset of them. */
    private static final int MAX_BURNS = 10;

    /** A candidate's reach: face damage, plus what our creatures pass on and our drains take from the deaths it causes;
     *  {@code sweeps}: it kills creatures en masse, so no outlet has fodder after it. */
    private record Burn(int opt, int host, int[] need, int dmg, boolean sweeps) {}

    private record Outlet(int opt, SpellAbility sa, CostSacrifice cs, int[] need, boolean taps, int face) {}

    private record Drain(Card src, forge.game.trigger.Trigger t, int amount, int[] need) {}

    /**
     * One burn spell in hand as the combat search reads it ({@link #handBurns}): its damage at the opponent's face, and,
     * for a spell that deals it only at a life total (Hidetsugu's Second Rite: "if target player has exactly 10 life"),
     * the comparison its condition makes ({@code op} as Forge's Expressions take it, {@code n}); op null when it always
     * deals it.
     */
    record HandBurn(SpellAbility sa, int amount, String op, int n, boolean x) {}

    /**
     * Our hand's burn at the opponent's face, castable in our second main phase: every spell whose links deal damage or
     * life loss to a player it targets first, to "each opponent" or every player, read as {@link #faceAmount} reads one
     * aimed at them; a link conditional on the targeted player's life total keeps its comparison. A spell whose X is paid
     * in mana (Volcanic Geyser) is kept as an X burn, its amount read at the X a set pays ({@link #burnAt}). A spell
     * whose X is paid otherwise, a cost beyond mana, or any other condition is left out, so it is never counted on a guess.
     */
    static List<HandBurn> handBurns(Player me) {
        final List<HandBurn> out = new java.util.ArrayList<>();
        for (Card c : me.getCardsIn(ZoneType.Hand)) {
            if (c.isLand()) {
                continue;
            }
            for (SpellAbility sa : c.getSpells()) {
                try {
                    sa.setActivatingPlayer(me);
                    if (XDecision.hasNonManaX(sa) || (sa.getPayCosts() != null && !sa.getPayCosts().isOnlyManaCost())) {
                        continue;
                    }
                    final boolean xs = XDecision.hasXCost(sa);
                    final int[] read = burnAt(sa, xs ? 1 : -1);
                    if (read == null) {
                        continue;
                    }
                    final String[] ops = {null, "EQ", "NE", "GE", "GT", "LE", "LT"};
                    if (xs && read[1] != 0) {
                        continue;                              // an X burn with a life condition: not read
                    }
                    if (read[0] > 0) {
                        out.add(new HandBurn(sa, read[0], ops[read[1]], read[2], xs));
                    }
                } catch (RuntimeException e) {
                    Failures.fail("Lethal.handBurns", e);
                    // a spell this cannot read is not counted
                }
            }
        }
        return out;
    }

    /**
     * {total face damage, condition op index (0 none, 1.. EQ NE GE GT LE LT), its value} of {@code sa} with its X at
     * {@code x} (-1: as it stands); null when a link is one this does not read.
     */
    static int[] burnAt(SpellAbility sa, int xAt) {
        final SpellAbility root = sa.getRootAbility();
        final Integer xWas = root.getXManaCostPaid();
        if (xAt >= 0) {
            root.setXManaCostPaid(xAt);
        }
        try {
            int total = 0;
            String op = null;
            int n = 0;
            boolean ok = true;
            boolean firstTargeted = true;
            for (SpellAbility x = sa; x != null && ok; x = x.getSubAbility()) {
                final ApiType api = x.getApi();
                final String amt = api == ApiType.DealDamage || api == ApiType.DamageAll ? x.getParam("NumDmg")
                        : api == ApiType.LoseLife ? x.getParam("LifeAmount") : null;
                boolean hits = false;
                if (api == ApiType.DamageAll) {
                    final String vp = x.getParam("ValidPlayers");
                    hits = vp != null && (vp.contains("Opponent") || vp.equals("Player"));
                } else if (x.usesTargeting()) {
                    final String vt = String.valueOf(x.getParam("ValidTgts"));
                    hits = firstTargeted && (vt.contains("Player") || vt.contains("Opponent") || vt.contains("Any"));
                    firstTargeted = false;
                } else if (amt != null) {
                    final String d = x.getParam("Defined");
                    hits = d != null && (d.contains("Opponent") || d.equals("Player"));
                }
                if (amt == null || !hits) {
                    continue;
                }
                if (x.hasParam("ConditionCheckSVar")) {
                    final String sv = x.getSVar(x.getParam("ConditionCheckSVar"));
                    final String cmp = x.getParamOrDefault("ConditionSVarCompare", "GE1");
                    if (op != null || !"TargetedPlayer$LifeTotal".equals(sv) || cmp.length() < 3) {
                        ok = false;
                        break;
                    }
                    op = cmp.substring(0, 2);
                    n = Integer.parseInt(cmp.substring(2));
                } else if (x.getMapParams().keySet().stream().anyMatch(k -> k.startsWith("Condition"))) {
                    ok = false;
                    break;
                }
                total += Math.max(0, AbilityUtils.calculateAmount(x.getHostCard(), amt, x));
            }
            if (!ok) {
                return null;
            }
            final int idx = op == null ? -1 : java.util.List.of("EQ", "NE", "GE", "GT", "LE", "LT").indexOf(op);
            if (op != null && idx < 0) {
                return null;                           // a comparison this does not read
            }
            return new int[]{total, idx + 1, n};
        } finally {
            if (xAt >= 0) {
                root.setXManaCostPaid(xWas);
            }
        }
    }

    static final java.util.concurrent.atomic.AtomicLong BURN_FINISHES = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** BURN IN HAND FINISHES A COMBAT. *** Does a set of {@code burns}, paid from {@code avail} by the judge's plan,
     * take an opponent at {@code life} to 0 in our second main phase? The unconditional ones reach it alone, or one
     * conditional spell cast last does: it resolves at what the others left, and deals its damage only if its
     * comparison holds there (Second Rite at exactly 10 after the rest). One set per card, at most
     * {@link #MAX_BURNS} cards.
     */
    static boolean burnFinishes(List<HandBurn> burns, int life, List<CombatTricks.Source> avail) {
        if (burns.isEmpty() || life <= 0) {
            return life <= 0;
        }
        final int nb = Math.min(burns.size(), MAX_BURNS);
        for (int mask = 1; mask < (1 << nb); mask++) {
            int d = 0;
            HandBurn cond = null;
            HandBurn xb = null;
            boolean twoConds = false;
            final java.util.Set<Card> hosts = new java.util.HashSet<>();
            boolean dupHost = false;
            for (int k = 0; k < nb; k++) {
                if ((mask >> k & 1) == 0) {
                    continue;
                }
                final HandBurn b = burns.get(k);
                dupHost |= !hosts.add(b.sa().getHostCard());   // one card is one cast
                if (b.x()) {
                    twoConds |= xb != null || cond != null;
                    xb = b;
                } else if (b.op() == null) {
                    d += b.amount();
                } else if (cond == null && xb == null) {
                    cond = b;
                } else {
                    twoConds = true;
                }
            }
            if (dupHost || twoConds) {
                continue;
            }
            // an X burn is cast last, at the X that covers what the rest left: its damage read at that X
            final int need = life - d;
            int xAt = -1;
            if (xb != null) {
                if (need <= 0) {
                    continue;                                  // lethal without it: the set without it is the one
                }
                final int[] at = burnAt(xb.sa(), need);
                if (at == null || at[0] < need) {
                    continue;
                }
                xAt = need;
            }
            final boolean lethal = xb != null || (cond == null ? d >= life
                    : need > 0 && forge.util.Expressions.compare(need, cond.op(), cond.n()) && cond.amount() >= need);
            if (!lethal) {
                continue;
            }
            final List<CombatTricks.Use> uses = new java.util.ArrayList<>();
            for (int k = 0; k < nb; k++) {
                if ((mask >> k & 1) != 0) {
                    final HandBurn b = burns.get(k);
                    uses.add(new CombatTricks.Use(b.sa(), b == xb ? CombatTricks.dueAtX(b.sa(), xAt) : null, 1));
                }
            }
            if (CombatTricks.paySet(uses, avail, null) != null) {
                BURN_FINISHES.incrementAndGet();
                return true;
            }
        }
        return false;
    }

    /** The option to take now to start or continue a lethal line, or -1. */
    static int reachPick(Game g, Player me, Player opp, List<ExternalDecisionOption> options, float[] logits) {
        final boolean wasLive = liveLine(g, opp) != null;
        DRAIN_GUARD.remove();
        if (CombatSolver.lifeGuarded(opp)) {
            LINE.remove();
            return -1;
        }
        final int life = opp.getLife();
        int pass = -1;
        for (int i = 0; i < options.size(); i++) {
            if (options.get(i).isPass) {
                pass = i;
            }
        }
        // our own action on the stack resolves before anything is re-counted: its drains are not yet on their life
        if (wasLive && pass >= 0 && !g.getStack().isEmpty()) {
            final SpellAbility top = g.getStack().peekAbility();
            if (top != null && me.equals(top.getActivatingPlayer())) {
                return pass;
            }
        }
        LINE.remove();
        final List<Drain> drains = drains(me);
        final List<Burn> burns = burns(me, options, life, drains);
        final List<Outlet> outlets = outlets(me, options);
        // a cheap upper bound first: no line is anywhere near, at almost every decision
        int bound = 0;
        for (Burn b : burns) {
            bound += b.dmg;
        }
        int perDeath = 0;
        for (Drain d : drains) {
            perDeath += d.amount;
        }
        int outletFace = 0;
        for (Outlet o : outlets) {
            outletFace = Math.max(outletFace, o.face);
        }
        if (!outlets.isEmpty()) {
            bound += (perDeath + outletFace) * me.getCreaturesInPlay().size();
        }
        if (bound < life) {
            return -1;
        }
        final List<CombatTricks.Source> avail = CombatTricks.sources(me, java.util.Collections.emptySet());
        final int nb = Math.min(burns.size(), MAX_BURNS);
        int bestMask = -1;
        Outlet bestOutlet = null;
        int bestDeaths = 0;
        for (int mask = 0; mask < (1 << nb); mask++) {
            final List<CombatTricks.Use> uses = new java.util.ArrayList<>();
            int dmg = 0;
            boolean swept = false;
            for (int k = 0; k < nb; k++) {
                if ((mask >> k & 1) != 0) {
                    uses.add(new CombatTricks.Use(options.get(burns.get(k).opt).sourceAbility, null, 1));
                    dmg += burns.get(k).dmg;
                    swept |= burns.get(k).sweeps;
                }
            }
            final List<Card> paid = CombatTricks.paySet(uses, avail, null);
            if (paid == null) {
                continue;
            }
            if (dmg >= life) {
                if (bestMask < 0 || Integer.bitCount(mask) < Integer.bitCount(bestMask) || bestOutlet != null) {
                    bestMask = mask;
                    bestOutlet = null;
                }
                continue;
            }
            if ((bestMask >= 0 && bestOutlet == null) || swept) {
                continue;                                  // burn alone already wins, or a sweep left no fodder
            }
            final List<CombatTricks.Source> rest = without(avail, paid);
            for (Outlet o : outlets) {
                final int deaths = deathsToLethal(o, me, drains, rest, life - dmg);
                if (deaths > 0 && (bestMask < 0 || deaths < bestDeaths)) {
                    bestMask = mask;
                    bestOutlet = o;
                    bestDeaths = deaths;
                }
            }
        }
        if (bestMask < 0) {
            return -1;
        }
        LINE.set(new int[]{g.getId(), g.getPhaseHandler().getTurn(), opp.getId()});
        if (bestOutlet != null) {
            final Set<Card> sources = new HashSet<>();
            for (Drain d : drains) {
                sources.add(d.src);
            }
            DRAIN_GUARD.set(new Object[]{bestOutlet.sa.getHostCard(), sources});
            REACH_DEATH.incrementAndGet();
            return bestOutlet.opt;
        }
        int pick = -1;
        for (int k = 0; k < nb; k++) {
            if ((bestMask >> k & 1) != 0 && (pick < 0 || burns.get(k).dmg > burns.get(pick).dmg
                    || (burns.get(k).dmg == burns.get(pick).dmg && logits[burns.get(k).opt] > logits[burns.get(pick).opt]))) {
                pick = k;
            }
        }
        REACH_BURN.incrementAndGet();
        return burns.get(pick).opt;
    }

    /** {@link #LINE} for this game and turn and opponent, or null. */
    static int[] liveLine(Game g, Player opp) {
        final int[] l = LINE.get();
        return l != null && l[0] == g.getId() && l[1] == g.getPhaseHandler().getTurn() && l[2] == opp.getId() ? l : null;
    }

    /**
     * While a line is live: our drain trigger's target is the opponent, and its optional use or payment is accepted.
     * {@code ctx} is the ability the decision is about. -1 when this decision is not part of a line.
     */
    static int linePick(Game g, Player opp, String type, List<ExternalDecisionOption> options, SpellAbility ctx) {
        // a trigger whose amount is known only as it resolves ("that much damage") still counts as hitting a player
        if (liveLine(g, opp) == null || ctx == null || !hitsPlayer(ctx)) {
            return -1;
        }
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            if ("target".equals(type) && o.isPlayerEntity && o.entityId == opp.getId()) {
                REACH_FORCED.incrementAndGet();
                return i;
            }
            if (("confirm_trigger".equals(type) || "confirm_pay".equals(type)) && !o.isPass) {
                REACH_FORCED.incrementAndGet();
                return i;
            }
        }
        return -1;
    }

    /** One burn per card: the candidate whose reach is largest, its mana cost plain. */
    private static List<Burn> burns(Player me, List<ExternalDecisionOption> options, int life, List<Drain> drains) {
        final java.util.Map<Integer, Burn> byHost = new java.util.HashMap<>();
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            final SpellAbility sa = o.sourceAbility;
            if (o.isPass || sa == null || sa.getHostCard() == null || sa.isLandAbility() || sa.isManaAbility()) {
                continue;
            }
            // an X spell's reach is the single-burn check's, at the option's own X: here its mana would be counted as
            // its base cost while its damage needs the X on top
            if (XDecision.hasXCost(sa) || XDecision.hasNonManaX(sa)) {
                continue;
            }
            final int face = faceAmount(o, me, null);
            // one candidate whose FACE damage covers their life alone is the single-burn check's, confirmed on a game
            // copy; counted here it would be cast even when that copy refuted it
            if (face >= life) {
                continue;
            }
            final int[] side = sideEffects(o, me, drains);
            if (side[2] >= me.getLife()) {
                continue;                                  // their creature would pass back enough to kill us
            }
            final int dmg = face + side[0];
            if (dmg <= 0) {
                continue;
            }
            final int[] need = plainNeed(sa);
            if (need == null) {
                continue;
            }
            final int host = sa.getHostCard().getId();
            final Burn prev = byHost.get(host);
            if (prev == null || dmg > prev.dmg) {
                byHost.put(host, new Burn(i, host, need, dmg, side[1] > 0));
            }
        }
        final List<Burn> out = new java.util.ArrayList<>(byHost.values());
        out.sort((a, b) -> Integer.compare(b.dmg, a.dmg));
        return out;
    }

    /** [generic, W, U, B, R, G] when the cost is plain mana (and at most a tap or a single sacrifice), else null. */
    private static int[] plainNeed(SpellAbility sa) {
        final Cost cost = sa.getPayCosts();
        if (cost == null) {
            return new int[6];
        }
        for (CostPart part : cost.getCostParts()) {
            if (!(part instanceof CostPartMana) && !(part instanceof forge.game.cost.CostTap)
                    && !(part instanceof CostSacrifice)) {
                return null;
            }
        }
        if (cost.hasSpecificCostType(CostSacrifice.class)) {
            return null;                                   // a sacrifice is an outlet's, counted by deaths
        }
        // the cost as it will be paid: reductions (Blasphemous Act) and increases applied
        Cost paid = cost;
        try {
            paid = forge.game.cost.CostAdjustment.adjust(cost, sa, false);
        } catch (RuntimeException ignored) {
            Failures.fail("Lethal.plainNeed", ignored);
            // an adjustment that cannot be computed leaves the printed cost
        }
        return paid.getTotalMana() == null ? new int[6] : CombatTricks.costOf(paid.getTotalMana());
    }

    /**
     * *** WHAT A CANDIDATE DOES THROUGH OUR BOARD. *** {gain, sweeps, theirs}: the life our creatures take from the
     * opponent because of it -- a creature of ours that passes on the damage it is dealt (Boros Reckoner turns a
     * sweeper's damage into the same damage at their face; read from a damage-dealt trigger on itself whose effect deals
     * "that much" damage at a player-capable target) and our free drains for every creature its damage or destruction
     * kills, ours and theirs, all at once so a dying drain permanent still drains for each; whether it kills en masse;
     * and what THEIR creatures would pass back to us.
     */
    private static int[] sideEffects(ExternalDecisionOption o, Player me, List<Drain> drains) {
        final SpellAbility sa = o.sourceAbility;
        final Game game = me.getGame();
        final java.util.Map<Card, Integer> dealt = new java.util.HashMap<>();
        final Set<Card> destroyed = new HashSet<>();
        boolean sweeps = false;
        boolean firstTargeted = true;
        try {
            for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                final ApiType api = x.getApi();
                if (api == ApiType.DealDamage && x.usesTargeting()) {
                    if (firstTargeted && !o.secondaryIsPlayerEntity && o.secondaryEntityId >= 0) {
                        final Card t = game.findById(o.secondaryEntityId);
                        if (t != null && t.isCreature() && t.isInZone(ZoneType.Battlefield)) {
                            dealt.merge(t, Math.max(0, AbilityUtils.calculateAmount(x.getHostCard(), x.getParam("NumDmg"),
                                    x)), Integer::sum);
                        }
                    }
                    firstTargeted = false;
                } else if (api == ApiType.DamageAll || api == ApiType.DestroyAll) {
                    final String valid = x.getParam("ValidCards");
                    if (valid == null) {
                        continue;
                    }
                    final int n = api == ApiType.DamageAll
                            ? Math.max(0, AbilityUtils.calculateAmount(x.getHostCard(), x.getParam("NumDmg"), x)) : 0;
                    for (Card c : forge.game.card.CardLists.getValidCards(game.getCardsIn(ZoneType.Battlefield),
                            valid.split(";"), me, x.getHostCard(), x)) {
                        if (!c.isCreature()) {
                            continue;
                        }
                        if (api == ApiType.DamageAll) {
                            dealt.merge(c, n, Integer::sum);
                        } else {
                            destroyed.add(c);
                        }
                        sweeps = true;
                    }
                } else if (x.usesTargeting()) {
                    firstTargeted = false;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("Lethal.sideEffects", e);
            return new int[3];
        }
        int gain = 0;
        int theirs = 0;
        final List<Card> dying = new java.util.ArrayList<>();
        for (java.util.Map.Entry<Card, Integer> e : dealt.entrySet()) {
            final Card c = e.getKey();
            final int n = e.getValue();
            if (n > 0 && passesOnDamage(c)) {
                if (me.equals(c.getController())) {
                    gain += n;
                } else {
                    theirs += n;
                }
            }
            if (n > 0 && n >= c.getNetToughness() - c.getDamage()
                    && !c.hasKeyword(forge.game.keyword.Keyword.INDESTRUCTIBLE)) {
                dying.add(c);
            }
        }
        for (Card c : destroyed) {
            if (!c.hasKeyword(forge.game.keyword.Keyword.INDESTRUCTIBLE) && !dying.contains(c)) {
                dying.add(c);
            }
        }
        for (Drain d : drains) {
            if (d.need[0] + d.need[1] + d.need[2] + d.need[3] + d.need[4] + d.need[5] > 0) {
                continue;                                  // a paid drain is counted only on the outlet path
            }
            for (Card x : dying) {
                try {
                    if (d.t.matchesValidParam("ValidCard", x)) {
                        gain += d.amount;
                    }
                } catch (RuntimeException ignored) {
                    Failures.fail("Lethal.sideEffects.filter", ignored);
                    // a filter it cannot evaluate is not counted
                }
            }
        }
        return new int[]{gain, sweeps ? 1 : 0, theirs};
    }

    /** Does {@code c} deal the damage it is dealt to a target that can be a player ("that much damage")? */
    private static boolean passesOnDamage(Card c) {
        for (forge.game.trigger.Trigger t : c.getTriggers()) {
            try {
                if ((t.getMode() != forge.game.trigger.TriggerType.DamageDone
                        && t.getMode() != forge.game.trigger.TriggerType.DamageDoneOnce)
                        || !String.valueOf(t.getParam("ValidTarget")).contains("Card.Self")) {
                    continue;
                }
                final SpellAbility ex = t.ensureAbility();
                if (ex == null || ex.getApi() != ApiType.DealDamage || !hitsPlayer(ex)) {
                    continue;
                }
                final String amt = ex.getParam("NumDmg");
                final String x = amt == null ? null : c.getSVar(amt);
                if (x != null && x.contains("DamageAmount")) {
                    return true;
                }
            } catch (RuntimeException ignored) {
                Failures.fail("Lethal.passesOnDamage", ignored);
                // a trigger that cannot be read is not counted
            }
        }
        return false;
    }

    /**
     * *** A FREE DEATH DRAIN, AS THE COMBAT SOLVER CARRIES IT. *** {life its controller's opponent loses, life its
     * controller gains} per matching death, for a "dies" trigger (battlefield to graveyard) with no option, cost or
     * condition whose effects are only a fixed life loss or damage at a player (aimed at the opponent: the self-harm
     * rule makes ours, Forge aims its own there), and a fixed gain for its controller -- Blood Artist, Zulaport
     * Cutthroat, Falkenrath Noble. Null for anything else, which stays the engine's.
     */
    static int[] freeDrain(Card host, forge.game.trigger.Trigger t) {
        try {
            if (t.getMode() != forge.game.trigger.TriggerType.ChangesZone
                    || !String.valueOf(t.getParam("Origin")).contains("Battlefield")
                    || !String.valueOf(t.getParam("Destination")).contains("Graveyard")) {
                return null;
            }
            for (String p : new String[]{"OptionalDecider", "Optional", "UnlessCost", "CheckSVar", "IsPresent",
                    "Condition", "ConditionCheckSVar", "ConditionPresent"}) {
                if (t.hasParam(p)) {
                    return null;
                }
            }
            final SpellAbility ex = t.ensureAbility();
            if (ex == null) {
                return null;
            }
            int loss = 0;
            int gain = 0;
            for (SpellAbility x = ex; x != null; x = x.getSubAbility()) {
                final ApiType api = x.getApi();
                if (x.hasParam("UnlessCost") || x.hasParam("Condition") || x.hasParam("ConditionCheckSVar")) {
                    return null;
                }
                final String tg = x.getParam("ValidTgts");
                final String d = x.getParam("Defined");
                final boolean atOpp = (tg != null && (tg.equals("Player") || tg.contains("Opponent")))
                        || (d != null && d.contains("Opponent"));
                if (api == ApiType.LoseLife && atOpp) {
                    loss += Integer.parseInt(x.getParam("LifeAmount").trim());
                } else if (api == ApiType.DealDamage && atOpp) {
                    loss += Integer.parseInt(x.getParam("NumDmg").trim());
                } else if (api == ApiType.GainLife && (d == null || d.equals("You"))) {
                    gain += Integer.parseInt(x.getParam("LifeAmount").trim());
                } else {
                    return null;
                }
            }
            if (loss <= 0) {
                return null;
            }
            // the cost last: it runs Forge's cost adjustment, and the solver asks this of every trigger it gates
            final int[] need = plainNeed(ex);
            if (need == null || need[0] + need[1] + need[2] + need[3] + need[4] + need[5] > 0) {
                return null;
            }
            return new int[]{loss, gain};
        } catch (RuntimeException e) {
            Failures.fail("Lethal.freeDrain", e);
            return null;                                   // a variable amount or an unreadable trigger: the engine's
        }
    }

    /** Does {@code c}'s death pay us: one of our drains takes life for it, or it returns (undying, persist)? */
    static boolean deathPays(Card c, Player me) {
        if (c.hasKeyword(forge.game.keyword.Keyword.UNDYING) || c.hasKeyword(forge.game.keyword.Keyword.PERSIST)) {
            return true;
        }
        for (Drain d : drains(me)) {
            try {
                if (d.t.matchesValidParam("ValidCard", c)) {
                    return true;
                }
            } catch (RuntimeException ignored) {
                Failures.fail("Lethal.deathPays", ignored);
                // a filter it cannot evaluate does not pay
            }
        }
        return false;
    }

    static final java.util.concurrent.atomic.AtomicLong TARGET_LETHAL = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** A TARGET THAT WINS IS TAKEN. *** The lethal check for a target decision: our ability (a trigger's too --
     * Boros Reckoner passing on combat damage with the opponent on 4) whose damage or life loss at the opponent's face
     * covers their life aims there, whatever the policy prefers. -1 when no face option is lethal.
     */
    static int targetLethalPick(Player opp, List<ExternalDecisionOption> options, SpellAbility ctx) {
        if (ctx == null || CombatSolver.lifeGuarded(opp) || !hitsPlayer(ctx)) {
            return -1;
        }
        int amount = 0;
        for (SpellAbility x = ctx; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            final String amt = api == ApiType.LoseLife ? x.getParam("LifeAmount")
                    : api == ApiType.DealDamage ? x.getParam("NumDmg") : null;
            if (amt == null || !x.usesTargeting()) {
                continue;
            }
            try {
                amount += Math.max(0, AbilityUtils.calculateAmount(x.getHostCard(), amt, x));
            } catch (RuntimeException e) {
                Failures.fail("Lethal.targetLethalPick", e);
                return -1;
            }
            break;                                         // the first targeted link is the one this target is for
        }
        if (amount < opp.getLife()) {
            return -1;
        }
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPlayerEntity && o.entityId == opp.getId()) {
                TARGET_LETHAL.incrementAndGet();
                return i;
            }
        }
        return -1;
    }

    /** Can {@code sa}'s life loss or damage land on a player (targeted at a player-capable target, or at opponents)? */
    static boolean hitsPlayer(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            if (api != ApiType.LoseLife && api != ApiType.DealDamage) {
                continue;
            }
            final String tg = x.getParam("ValidTgts");
            final String d = x.getParam("Defined");
            if ((tg != null && (tg.contains("Player") || tg.contains("Opponent") || tg.equals("Any")))
                    || (d != null && d.contains("Opponent"))) {
                return true;
            }
        }
        return false;
    }

    /** Our activated abilities that sacrifice ONE other creature per use, by option; the strongest per ability. */
    private static List<Outlet> outlets(Player me, List<ExternalDecisionOption> options) {
        final java.util.Map<SpellAbility, Outlet> by = new java.util.HashMap<>();
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            final SpellAbility sa = o.sourceAbility;
            if (o.isPass || sa == null || !sa.isActivatedAbility() || sa.isManaAbility() || sa.getHostCard() == null
                    || sa.getPayCosts() == null) {
                continue;
            }
            CostSacrifice cs = null;
            boolean taps = false;
            boolean plain = true;
            for (CostPart part : sa.getPayCosts().getCostParts()) {
                if (part instanceof CostSacrifice s && !s.payCostFromSource()) {
                    final Integer per = s.convertAmount();
                    if (per == null || per != 1 || cs != null) {
                        plain = false;
                    }
                    cs = s;
                } else if (part instanceof forge.game.cost.CostTap) {
                    taps = true;
                } else if (!(part instanceof CostPartMana)) {
                    plain = false;
                }
            }
            if (cs == null || !plain) {
                continue;
            }
            final int[] need = CombatTricks.dueCost(sa, me);
            if (need == null) {
                continue;
            }
            final int face = faceAmount(o, me, null);
            final Outlet prev = by.get(sa);
            if (prev == null || face > prev.face) {
                by.put(sa, new Outlet(i, sa, cs, need, taps, face));
            }
        }
        return new java.util.ArrayList<>(by.values());
    }

    /**
     * Our death triggers that make the opponent lose life: a ChangesZone from the battlefield to the graveyard whose
     * effect is a fixed LoseLife or DealDamage at a player we can aim at them, with what each costs in mana.
     */
    private static List<Drain> drains(Player me) {
        final List<Drain> out = new java.util.ArrayList<>();
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                try {
                    if (t.getMode() != forge.game.trigger.TriggerType.ChangesZone
                            || !String.valueOf(t.getParam("Origin")).contains("Battlefield")
                            || !String.valueOf(t.getParam("Destination")).contains("Graveyard")) {
                        continue;
                    }
                    final SpellAbility ex = t.ensureAbility();
                    final int amount = ex == null ? 0 : drainAmount(ex);
                    if (amount <= 0) {
                        continue;
                    }
                    final int[] need = plainNeed(ex);
                    if (need == null) {
                        continue;
                    }
                    out.add(new Drain(c, t, amount, need));
                } catch (RuntimeException ignored) {
                    Failures.fail("Lethal.drains", ignored);
                    // a trigger that cannot be read is not counted
                }
            }
        }
        return out;
    }

    /** Life an ability makes the opponent lose: LoseLife / DealDamage at a targeted player or at opponents. */
    static int drainAmount(SpellAbility sa) {
        int total = 0;
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            final String amt = api == ApiType.LoseLife ? x.getParam("LifeAmount")
                    : api == ApiType.DealDamage ? x.getParam("NumDmg") : null;
            if (amt == null) {
                continue;
            }
            final String tg = x.getParam("ValidTgts");
            final String d = x.getParam("Defined");
            final boolean atOpp = (tg != null && (tg.contains("Player") || tg.contains("Opponent") || tg.equals("Any")))
                    || (d != null && d.contains("Opponent"));
            if (!atOpp) {
                continue;
            }
            try {
                total += Math.max(0, AbilityUtils.calculateAmount(x.getHostCard(), amt, x));
            } catch (RuntimeException ignored) {
                Failures.fail("Lethal.drainAmount", ignored);
                // an amount it cannot read is not counted
            }
        }
        return total;
    }

    /**
     * How many uses of outlet {@code o} reach {@code need} more life loss, feeding non-drain creatures first and our
     * drain permanents last, paying the outlet and any paid drain from {@code rest}; 0 if they do not reach it.
     */
    private static int deathsToLethal(Outlet o, Player me, List<Drain> drains, List<CombatTricks.Source> rest, int need) {
        final Card host = o.sa.getHostCard();
        final List<Card> fodder = new java.util.ArrayList<>();
        final List<Card> last = new java.util.ArrayList<>();
        final Set<Card> sources = new HashSet<>();
        for (Drain d : drains) {
            sources.add(d.src);
        }
        for (Card x : forge.game.card.CardLists.getValidCards(me.getCardsIn(ZoneType.Battlefield),
                o.cs.getType().split(";"), me, host, o.sa)) {
            if (x.equals(host)) {
                continue;
            }
            (sources.contains(x) ? last : fodder).add(x);
        }
        fodder.addAll(last);
        List<CombatTricks.Source> pool = new java.util.ArrayList<>(rest);
        final List<Drain> alive = new java.util.ArrayList<>(drains);
        int total = 0;
        int deaths = 0;
        for (Card f : fodder) {
            if (o.taps && deaths >= 1) {
                break;
            }
            final List<Card> paid = CombatTricks.paySet(List.of(new CombatTricks.Use(o.sa, null, 1)), pool, null);
            if (paid == null) {
                break;
            }
            pool = without(pool, paid);
            deaths++;
            total += o.face;
            for (Drain d : alive) {
                boolean fires;
                try {
                    fires = d.t.matchesValidParam("ValidCard", f);
                } catch (RuntimeException e) {
                    Failures.fail("Lethal.deathsToLethal", e);
                    fires = false;
                }
                if (!fires) {
                    continue;
                }
                final List<Card> dp = CombatTricks.paySet(List.of(new CombatTricks.Use(d.t.ensureAbility(), null, 1)), pool,
                        null);
                if (dp == null) {
                    continue;                              // a drain we cannot pay for this time: not counted
                }
                pool = without(pool, dp);
                total += d.amount;
            }
            alive.removeIf(d -> d.src.equals(f));
            if (total >= need) {
                return deaths;
            }
        }
        return 0;
    }

    private static List<CombatTricks.Source> without(List<CombatTricks.Source> avail, List<Card> used) {
        final Set<Card> u = new HashSet<>(used);
        final List<CombatTricks.Source> out = new java.util.ArrayList<>();
        for (CombatTricks.Source s : avail) {
            if (!u.contains(s.card())) {
                out.add(s);
            }
        }
        return out;
    }

    /**
     * A sacrifice for the outlet of a live line, from {@code valid}: our drain permanents only once nothing else is
     * left. Any other sacrifice is untouched.
     */
    static <T extends Iterable<Card>> java.util.List<Card> drainLast(SpellAbility ability, T valid) {
        final java.util.List<Card> all = new java.util.ArrayList<>();
        for (Card c : valid) {
            all.add(c);
        }
        final Object[] g = DRAIN_GUARD.get();
        if (g == null || ability == null || ability.getHostCard() == null || !ability.getHostCard().equals(g[0])) {
            return all;
        }
        @SuppressWarnings("unchecked") final Set<Card> sources = (Set<Card>) g[1];
        final java.util.List<Card> first = new java.util.ArrayList<>();
        for (Card c : all) {
            if (!sources.contains(c)) {
                first.add(c);
            }
        }
        return first.isEmpty() ? all : first;
    }

}
