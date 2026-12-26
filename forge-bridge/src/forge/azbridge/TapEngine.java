package forge.azbridge;

import forge.game.Game;
import forge.game.ability.AbilityUtils;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.cost.CostPart;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** A CREATURE KEPT HOME CAN STILL USE ITS {T} ABILITY IN THE SECOND MAIN PHASE. ***
 * The combat solver values each attack by the board after combat. A creature with a {T} ability that stays home leaves
 * that board untapped, and the judge prices an untapped engine at almost nothing: it values the tokens Krenko makes once
 * they exist, never the activation it has not made. So "attack with Krenko for 3" beat "keep him home", every time.
 *
 * <p>Here, on our net seat's own turn, every post-combat outcome in which one of our creatures can still pay for a
 * non-mana {T} ability gets the boards of that ability played in our second main phase, built on the outcome's overlay
 * and valued by the same judge in the same batch; the outcome's value is the best of not activating and each activation
 * (the pilot may still decline). What an activation does to the board:
 *
 * <ul>
 *   <li>Token: the tokens (Forge's own prototype of the script), their number counted on the outcome's board, so a
 *       Krenko whose goblins died in combat makes fewer;</li>
 *   <li>DealDamage: to the opponent, or to one of their creatures it kills (damage that does not kill wears off at end
 *       of turn and changes nothing a main-2 board can show); each target its own board;</li>
 *   <li>Destroy: each creature of theirs it may target, its own board;</li>
 *   <li>Draw: the cards as MEAN DRAWS (CombatOverlay.meanDrawn: each encoded as the mean over our library, the encoder's
 *       lookahead slot), and a discard, as a cost (a rummage) or the ability's own (a loot), of the card in hand whose
 *       board the judge likes best;</li>
 *   <li>+1/+1 counters (PutCounter on a creature of ours, PutCounterAll), GainLife, LoseLife;</li>
 *   <li>Discard by the opponent (Tinybones, Bauble Burglar): their hand that many cards smaller, and, where a permanent
 *       of ours stashes what they discard for us to play ({@link #stashes}), those cards in our hand, each shown as the
 *       mean over their hidden cards as we estimate them (CombatOverlay.meanStashed). The discarded cards are not put
 *       into their graveyard: which cards they hold is not ours to read.</li>
 * </ul>
 *
 * Costs: the tap, mana (CombatTricks.paySet over the sources the outcome leaves untapped, which are then tapped), a
 * discard and life. Anything else -- another cost, another effect, a sub-ability other than a discard or damage to
 * ourselves -- is NOT modelled: the creature keeps the outcome's own value, and the miss is counted by kind
 * ({@link #UNMODELLED}). Two engines on one board are valued one at a time (the best single activation).
 *
 * <p>A mean draw keeps the library view as it was (the encoder does not subtract a mean-drawn slot), one card short of
 * the deck the draw leaves: the composition is the same in expectation.
 */
final class TapEngine {
    private TapEngine() {
    }


    /** Outcomes with at least one modelled activation; outcomes whose best board was an activation. */
    static final AtomicLong OUTCOMES = new AtomicLong(), CHOSEN = new AtomicLong();
    /** Activation boards valued; abilities seen but not payable on the outcome's board. */
    static final AtomicLong BOARDS = new AtomicLong(), UNPAYABLE = new AtomicLong();
    /** Amounts read off the live board because their expression is not a count of our permanents. */
    static final AtomicLong LIVE_AMOUNT = new AtomicLong();
    /** Abilities not modelled, by kind (the api, or the cost part / sub-ability that stopped it). */
    static final Map<String, AtomicLong> UNMODELLED = new java.util.concurrent.ConcurrentHashMap<>();

    static String readout() {
        final StringBuilder um = new StringBuilder();
        UNMODELLED.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().get(), a.getValue().get())).limit(8)
                .forEach(e -> um.append(um.length() == 0 ? "" : ", ").append(e.getKey()).append(' ').append(e.getValue().get()));
        return String.format(" [tap engines: %,d outcomes offered %,d activation boards, %,d outcomes valued at an"
                        + " activation; %,d not payable; %,d amounts read live; not modelled: %s]", OUTCOMES.get(),
                BOARDS.get(), CHOSEN.get(), UNPAYABLE.get(), LIVE_AMOUNT.get(), um.length() == 0 ? "none" : um);
    }

    private static void miss(String kind) {
        UNMODELLED.computeIfAbsent(kind, k -> new AtomicLong()).incrementAndGet();
    }

    /**
     * {@code v[i]} becomes the best of itself and the values of outcome {@code i}'s activation boards, for each outcome
     * that is not already decided. {@code me} is our net seat on {@code g}, and it must be our turn.
     */
    static void apply(Valuer valuer, ExternalController ctl, Game g, List<CombatOverlay> overlays, float[] v) {
        final int seat = ctl.seatIndex();
        final Player me = seat >= 0 && seat < g.getPlayers().size() ? g.getPlayers().get(seat) : null;
        if (me == null || g.getPhaseHandler().getPlayerTurn() != me || !ctl.isNetSeat()) {
            return;
        }
        final List<CombatOverlay> boards = new ArrayList<>();
        final List<Integer> of = new ArrayList<>();
        // each activation's boards are one group: the best of ours, or the worst for us where the opponent chooses
        final List<Integer> group = new ArrayList<>();
        final List<Boolean> theirs = new ArrayList<>();
        for (int i = 0; i < overlays.size(); i++) {
            final CombatOverlay o = overlays.get(i);
            if (Valuer.terminalOf(g, seat, o) != null) {
                continue;
            }
            final int before = boards.size();
            for (Card x : engines(me, o)) {
                for (SpellAbility sa : tapAbilities(x)) {
                    final Boards b = activated(valuer, ctl, g, me, o, x, sa);
                    if (b.boards().isEmpty()) {
                        continue;
                    }
                    for (CombatOverlay bo : b.boards()) {
                        boards.add(bo);
                        of.add(i);
                        group.add(theirs.size());
                    }
                    theirs.add(b.theirs());
                }
            }
            if (boards.size() > before) {
                OUTCOMES.incrementAndGet();
            }
        }
        if (boards.isEmpty()) {
            return;
        }
        BOARDS.addAndGet(boards.size());
        final float[] bv = valuer.rawPostCombatValues(ctl, g, boards);
        final float[] gv = new float[theirs.size()];
        final int[] gOf = new int[theirs.size()];
        java.util.Arrays.fill(gv, Float.NaN);
        for (int k = 0; k < bv.length; k++) {
            final int gi = group.get(k);
            gOf[gi] = of.get(k);
            gv[gi] = Float.isNaN(gv[gi]) ? bv[k] : theirs.get(gi) ? Math.min(gv[gi], bv[k]) : Math.max(gv[gi], bv[k]);
        }
        final Set<Integer> raised = new HashSet<>();
        for (int gi = 0; gi < gv.length; gi++) {
            final int i = gOf[gi];
            if (gv[gi] > v[i]) {
                v[i] = gv[gi];
                raised.add(i);
            }
        }
        CHOSEN.addAndGet(raised.size());
    }

    /** The activation's worth on {@code g} as it stands (a rolled copy after combat): best board minus none, 0 if none. */
    static float bonus(Valuer valuer, ExternalController ctl, Game g) {
        final float[] base = valuer.rawPostCombatValues(ctl, g, List.of(new CombatOverlay()));
        final float[] v = base.clone();
        apply(valuer, ctl, g, List.of(new CombatOverlay()), v);
        return v[0] - base[0];
    }

    /**
     * For TapEngineProbe: the judge's value of {@code g} as it stands as a second-main-phase board, the best of {@code x}'s
     * activation boards on it (NaN when none is modelled or payable), and how many boards were valued.
     */
    static float[] probe(Valuer valuer, ExternalController ctl, Game g, Player me, Card x) {
        final CombatOverlay none = new CombatOverlay();
        final List<CombatOverlay> boards = new ArrayList<>();
        for (SpellAbility sa : tapAbilities(x)) {
            boards.addAll(activated(valuer, ctl, g, me, none, x, sa).boards());
        }
        final List<CombatOverlay> all = new ArrayList<>();
        all.add(none);
        all.addAll(boards);
        final float[] v = valuer.rawPostCombatValues(ctl, g, all);
        float best = Float.NaN;
        for (int k = 1; k < v.length; k++) {
            best = Float.isNaN(best) ? v[k] : Math.max(best, v[k]);
        }
        return new float[]{v[0], best, boards.size()};
    }

    /** Our creatures on the outcome's board that could tap now: there, untapped on that board, not summoning sick. */
    private static List<Card> engines(Player me, CombatOverlay o) {
        final List<Card> out = new ArrayList<>();
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (!c.isCreature() || o.gone.contains(c.getId()) || o.bounced.contains(c.getId())
                    || o.exiledFromPlay.contains(c.getId()) || c.isSick()) {
                continue;
            }
            final Boolean t = o.tapped.get(c.getId());
            if (t != null ? t : c.isTapped()) {
                continue;
            }
            if (!tapAbilities(c).isEmpty()) {
                out.add(c);
            }
        }
        return out;
    }

    /** {@code c}'s non-mana activated abilities with {T} in their cost and an activation left this turn. */
    static List<SpellAbility> tapAbilities(Card c) {
        final List<SpellAbility> out = new ArrayList<>();
        for (SpellAbility sa : c.getSpellAbilities()) {
            if (sa.isActivatedAbility() && !sa.isManaAbility() && sa.getPayCosts() != null
                    && sa.getPayCosts().hasTapCost() && CombatTricks.activationsLeft(sa) > 0) {
                out.add(sa);
            }
        }
        return out;
    }

    /** The boards of {@code x} playing {@code sa} on outcome {@code o} (one per target or discard choice), or none. */
    private static Boards activated(Valuer valuer, ExternalController ctl, Game g, Player me,
                                    CombatOverlay o, Card x, SpellAbility sa) {
        final ApiType api = sa.getApi();
        if (api == null) {
            miss("no api");
            return Boards.NONE;
        }
        // the costs: the tap, mana, a discard, life; anything else is not modelled
        int discardCost = 0;
        int lifeCost = 0;
        for (CostPart p : sa.getPayCosts().getCostParts()) {
            final String k = p.getClass().getSimpleName();
            switch (k) {
                case "CostTap", "CostPartMana" -> {
                }
                case "CostDiscard" -> {
                    if (!"Card".equals(((forge.game.cost.CostDiscard) p).getType())) {
                        miss("cost discard " + ((forge.game.cost.CostDiscard) p).getType());
                        return Boards.NONE;
                    }
                    discardCost += ((forge.game.cost.CostDiscard) p).convertAmount() == null ? 1
                            : ((forge.game.cost.CostDiscard) p).convertAmount();
                }
                case "CostPayLife" -> lifeCost += ((forge.game.cost.CostPayLife) p).convertAmount() == null ? 0
                        : ((forge.game.cost.CostPayLife) p).convertAmount();
                default -> {
                    miss("cost " + k);
                    return Boards.NONE;
                }
            }
        }
        // the sub-abilities: a discard of ours (a loot) and damage to ourselves; anything else is not modelled
        final boolean whole = wholeChain(sa);
        final int[] sub = whole ? new int[]{0, 0} : subs(me, o, x, sa, api);
        if (sub == null) {
            return Boards.NONE;
        }
        final int discardAfter = sub[0];
        final int selfDamage = sub[1];
        // the base board: x tapped, the mana paid from what the outcome leaves untapped, life paid
        final Set<Integer> tapped = Bloodthirst.tappedIn(o);
        tapped.add(x.getId());
        final List<Card> paid;
        try {
            paid = CombatTricks.paySet(List.of(new CombatTricks.Use(sa, null, 1)), CombatTricks.sources(me, tapped), null);
        } catch (RuntimeException e) {
            Failures.fail("TapEngine.pay", e);
            return Boards.NONE;
        }
        if (paid == null || lifeOn(me, o) <= lifeCost || handOf(me, o).size() < discardCost) {
            UNPAYABLE.incrementAndGet();
            return Boards.NONE;
        }
        final CombatOverlay base = new CombatOverlay();
        base.copyBoardFrom(o);
        base.phase = o.phase;
        base.turn = o.turn;
        base.activeSeat = o.activeSeat;
        base.canBlockMemo = o.canBlockMemo;
        base.tapped.put(x.getId(), true);
        for (Card c : paid) {
            base.tapped.put(c.getId(), true);
        }
        if (lifeCost + selfDamage > 0) {
            base.life.put(me, lifeOn(me, o) - lifeCost - selfDamage);
        }
        if (whole) {
            return wholeBoards(valuer, ctl, g, me, o, base, x, sa, discardCost);
        }
        return new Boards(effects(valuer, ctl, g, me, o, base, x, sa, tapped, paid, discardCost, discardAfter), false);
    }

    /** An effect's boards, and whether the OPPONENT chooses among them (then the worst for us stands for it). */
    record Boards(List<CombatOverlay> boards, boolean theirs) {
        static final Boards NONE = new Boards(List.of(), false);
    }

    /**
     * The boards of {@code sa}'s whole chain played on {@code base} ({@code o} with what paid for it laid on): the
     * chains read as one effect ({@link #wholeChain}), else the effect and its modelled sub-abilities ({@link #subs},
     * {@link #effects}). For a trigger, whose effect costs nothing (Raid).
     */
    static Boards chain(Valuer valuer, ExternalController ctl, Game g, Player me, CombatOverlay o, CombatOverlay base,
                        Card x, SpellAbility sa) {
        final ApiType api = sa.getApi();
        if (api == null) {
            miss("no api");
            return Boards.NONE;
        }
        if (wholeChain(sa)) {
            return wholeBoards(valuer, ctl, g, me, o, base, x, sa, 0);
        }
        final int[] sub = subs(me, o, x, sa, api);
        if (sub == null) {
            return Boards.NONE;
        }
        CombatOverlay b = base;
        if (sub[1] > 0) {
            b = fork(base);
            b.life.put(me, lifeOn(me, base) - sub[1]);
        }
        return new Boards(effects(valuer, ctl, g, me, o, b, x, sa, Bloodthirst.tappedIn(b), List.of(), 0, sub[0]), false);
    }

    /**
     * *** CHAINS THAT ARE ONE EFFECT. *** Some scripts spell one effect as several links, none of which is an effect the
     * boards model alone:
     * <ul>
     *   <li>IMPULSE: a Dig into exile with a link granting MayPlay on what it exiled (Strongbox Raider: exile two, choose
     *       one, play it until the end of your next turn): that many MEAN DRAWS into our hand, as a draw is shown. The
     *       card sits in exile, playable for a turn and a half, not in hand; a hand slot is the nearest the encoder has.</li>
     *   <li>THEIR CHOICE: a generic choice the opponent makes (Defined Opponent), each option a loss of life unless they
     *       pay a cost (Perforating Artist's torment: lose 3, unless they sacrifice a nonland permanent or discard): a
     *       board per choice open to them, the worst for us standing for it, as the minimax takes their blocks.</li>
     * </ul>
     */
    static boolean wholeChain(SpellAbility sa) {
        return impulse(sa) || theirChoice(sa);
    }

    private static boolean impulse(SpellAbility sa) {
        if (sa.getApi() != ApiType.Dig || !"Exile".equals(sa.getParam("DestinationZone"))) {
            return false;
        }
        for (SpellAbility x = sa.getSubAbility(); x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.Effect && x.hasParam("StaticAbilities")) {
                for (String n : x.getParam("StaticAbilities").split(",")) {
                    if (String.valueOf(x.getSVar(n.trim())).contains("MayPlay$ True")) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    private static boolean theirChoice(SpellAbility sa) {
        return sa.getApi() == ApiType.GenericChoice && "Opponent".equals(sa.getParam("Defined"))
                && sa.getSubAbility() == null;
    }

    private static Boards wholeBoards(Valuer valuer, ExternalController ctl, Game g, Player me, CombatOverlay o,
                                      CombatOverlay base, Card x, SpellAbility sa, int discardCost) {
        if (impulse(sa)) {
            // the cards playable: one when a link chooses one of those exiled, else every card dug
            boolean choose = false;
            for (SpellAbility l = sa.getSubAbility(); l != null; l = l.getSubAbility()) {
                choose |= l.getApi() == ApiType.ChooseCard;
            }
            final int dig = amount(me, o, x, sa, "DigNum", "1");
            final int n = choose ? 1 : dig;
            final List<Card> lib = new ArrayList<>(me.getCardsIn(ZoneType.Library));
            if (lib.size() < dig) {
                return Boards.NONE;
            }
            final List<CombatOverlay> out = new ArrayList<>();
            for (CombatOverlay a : discards(fork(base), me, new ArrayList<>(handOf(me, base)), discardCost, Set.of())) {
                final List<Card> h = new ArrayList<>(a.hand.get(me));
                for (int k = 0; k < n; k++) {
                    h.add(lib.get(k));                   // a placeholder: the encoder shows it as the mean of our library
                    a.meanDrawn.add(lib.get(k).getId());
                }
                a.hand.put(me, h);
                out.add(a);
            }
            return new Boards(out, false);
        }
        // their choice: each option a life loss unless they pay; the fallback (no cost payable) is the loss itself
        final Player opp = opponent(g, me);
        if (opp == null || discardCost > 0) {
            miss("their choice");
            return Boards.NONE;
        }
        final List<CombatOverlay> out = new ArrayList<>();
        boolean lossAdded = false;
        for (SpellAbility c : sa.getAdditionalAbilityList("Choices")) {
            if (c.getApi() != ApiType.LoseLife) {
                miss("their choice " + c.getApi());
                return Boards.NONE;
            }
            final int loss = amount(me, o, x, c, "LifeAmount", "1");
            if (!lossAdded) {
                final CombatOverlay b = fork(base);
                b.life.put(opp, lifeOn(opp, base) - loss);
                out.add(b);
                lossAdded = true;
            }
            final String unless = String.valueOf(c.getParam("UnlessCost"));
            if (unless.startsWith("Discard<1/Card>")) {
                final List<Card> theirHand = new ArrayList<>(handOf(opp, base));
                if (!theirHand.isEmpty()) {
                    out.add(theirDiscard(valuer, ctl, g, me, opp, base, theirHand, 1));
                }
            } else if (unless.startsWith("Sac<1/Permanent.nonLand")) {
                for (Card p : opp.getCardsIn(ZoneType.Battlefield)) {
                    if (!p.isLand() && !base.gone.contains(p.getId()) && !base.bounced.contains(p.getId())
                            && !base.exiledFromPlay.contains(p.getId())) {
                        final CombatOverlay b = fork(base);
                        b.kill(p);
                        out.add(b);
                    }
                }
            } else {
                miss("their choice unless " + unless);
                return Boards.NONE;
            }
        }
        return out.isEmpty() ? Boards.NONE : new Boards(out, true);
    }

    /**
     * {@code base} with {@code n} cards of the opponent's hand discarded: their hand that much smaller, and where a
     * permanent of ours stashes what they discard ({@link #stashes}), those cards in our hand, each shown as the mean over
     * their hidden cards as we estimate them. *** WHICH CARDS THEY DISCARD IS NOT OURS TO KNOW. *** Their hand is shown to
     * us by its size and their hidden cards' estimate, so which placeholders leave it changes nothing the judge reads; the
     * cards go into no public zone, where their identity would be read.
     */
    private static CombatOverlay theirDiscard(Valuer valuer, ExternalController ctl, Game g, Player me, Player opp,
                                              CombatOverlay base, List<Card> theirs, int n) {
        final CombatOverlay b = fork(base);
        final List<Card> gone = new ArrayList<>(theirs.subList(theirs.size() - n, theirs.size()));
        final List<Card> left = new ArrayList<>(theirs);
        left.removeAll(gone);
        b.hand.put(opp, left);
        if (stashes(me, base)) {
            final List<Card> mine = new ArrayList<>(handOf(me, b));
            mine.addAll(gone);
            b.hand.put(me, mine);
            if (OppEstimate.ON) {
                for (Card c : gone) {
                    b.meanStashed.add(c.getId());
                }
                b.stashFrom = valuer.oppUnseen(ctl, g, opp);
            }
        }
        return b;
    }

    /**
     * {@code sa}'s sub-abilities as the boards model them, {discard of ours after it (a loot), damage to ourselves}, or
     * null when one is not modelled (counted by kind).
     */
    static int[] subs(Player me, CombatOverlay o, Card x, SpellAbility sa, ApiType api) {
        int discardAfter = 0;
        int selfDamage = 0;
        for (SpellAbility sub = sa.getSubAbility(); sub != null; sub = sub.getSubAbility()) {
            if (sub.getApi() == ApiType.DamageResolve) {
                continue;                        // the engine's own step that deals the damage above, not a second effect
            }
            if (sub.getApi() == ApiType.Discard && "You".equals(sub.getParamOrDefault("Defined", "You"))
                    && "TgtChoose".equals(sub.getParamOrDefault("Mode", "TgtChoose"))) {
                discardAfter += amount(me, o, x, sub, "NumCards", "1");
            } else if (sub.getApi() == ApiType.DealDamage && "You".equals(sub.getParam("Defined"))) {
                selfDamage += amount(me, o, x, sub, "NumDmg", "0");
            } else {
                miss(api + " with sub " + sub.getApi());
                return null;
            }
        }
        return new int[]{discardAfter, selfDamage};
    }

    /**
     * *** WHAT AN EFFECT DOES TO A BOARD, ONE MODEL FOR EVERY CALLER. *** The boards of {@code sa}'s effect played on
     * {@code base} (outcome {@code o} with whatever paid for it already laid on), {@code x} its source: one board per
     * target or discard choice, none when the effect is not modelled (counted by kind). A {T} ability's activation
     * (activated) and a raid trigger's effect (Raid) both read it, so the two never model one effect two ways.
     * {@code tapped} and {@code paid}: the sources already spent, which a target's tax is paid around.
     */
    static List<CombatOverlay> effects(Valuer valuer, ExternalController ctl, Game g, Player me, CombatOverlay o,
                                       CombatOverlay base, Card x, SpellAbility sa, Set<Integer> tapped, List<Card> paid,
                                       int discardCost, int discardAfter) {
        final ApiType api = sa.getApi();
        final Player opp = opponent(g, me);
        final List<CombatOverlay> effects = new ArrayList<>();
        switch (api) {
            case Token -> {
                final String script = sa.getParam("TokenScript");
                if (script == null || script.contains(",")) {
                    miss("Token script " + script);
                    return List.of();
                }
                final int n = Math.min(amount(me, o, x, sa, "TokenAmount", "1"), ZoneEncode.MAX_CARDS);
                final List<Card> protos = tokens(ctl, g, script, sa, me, n);
                if (protos.size() < n) {
                    miss("Token prototype " + script);
                    return List.of();
                }
                final CombatOverlay b = fork(base);
                b.fieldAdds.computeIfAbsent(me, k -> new ArrayList<>()).addAll(protos);
                effects.add(b);
            }
            case DealDamage -> {
                final int n = amount(me, o, x, sa, "NumDmg", "0");
                if (sa.usesTargeting()) {
                    if (opp != null && sa.canTarget(opp)) {
                        final CombatOverlay b = fork(base);
                        b.life.put(opp, lifeOn(opp, o) - n);
                        effects.add(b);
                    }
                    for (Card c : opp == null ? List.<Card>of() : opp.getCardsIn(ZoneType.Battlefield)) {
                        if (c.isCreature() && !o.gone.contains(c.getId()) && sa.canTarget(c)
                                && !c.hasKeyword(forge.game.keyword.Keyword.INDESTRUCTIBLE)
                                && n >= toughnessOn(c, o) - damageOn(c, o)) {
                            final CombatOverlay b = taxedFork(base, c, sa, me, tapped, paid, o);
                            if (b == null) {
                                continue;
                            }
                            b.kill(c);
                            effects.add(b);
                        }
                    }
                } else if ("Opponent".equals(sa.getParam("Defined")) || "Player.Opponent".equals(sa.getParam("Defined"))) {
                    final CombatOverlay b = fork(base);
                    b.life.put(opp, lifeOn(opp, o) - n);
                    effects.add(b);
                } else {
                    miss("DealDamage untargeted " + sa.getParam("Defined"));
                    return List.of();
                }
            }
            case Destroy -> {
                if (!sa.usesTargeting()) {
                    miss("Destroy untargeted");
                    return List.of();
                }
                for (Card c : opp == null ? List.<Card>of() : opp.getCardsIn(ZoneType.Battlefield)) {
                    if (!o.gone.contains(c.getId()) && sa.canTarget(c)
                            && !c.hasKeyword(forge.game.keyword.Keyword.INDESTRUCTIBLE)) {
                        final CombatOverlay b = taxedFork(base, c, sa, me, tapped, paid, o);
                        if (b == null) {
                            continue;
                        }
                        b.kill(c);
                        effects.add(b);
                    }
                }
            }
            case Draw -> {
                if (sa.usesTargeting() || !"You".equals(sa.getParamOrDefault("Defined", "You"))) {
                    miss("Draw for another player");
                    return List.of();
                }
                final int n = amount(me, o, x, sa, "NumCards", "1");
                final List<Card> lib = new ArrayList<>(me.getCardsIn(ZoneType.Library));
                if (lib.size() < n) {
                    return List.of();
                }
                final CombatOverlay b = fork(base);
                final List<Card> hand = new ArrayList<>(handOf(me, o));
                // the discard paid as a cost comes from the hand before the draw
                final List<CombatOverlay> afterCost = discards(b, me, hand, discardCost, Set.of());
                for (CombatOverlay a : afterCost) {
                    final List<Card> h = new ArrayList<>(a.hand.get(me));
                    final Set<Integer> drawn = new HashSet<>();
                    for (int k = 0; k < n; k++) {
                        h.add(lib.get(k));               // a placeholder: the encoder shows it as the mean of our library
                        drawn.add(lib.get(k).getId());
                    }
                    a.hand.put(me, h);
                    a.meanDrawn.addAll(drawn);
                    // a loot's discard is chosen from the real cards in hand; discarding the drawn card itself leaves
                    // the hand as it was, which the outcome's own value already stands for
                    effects.addAll(discards(a, me, h, discardAfter, drawn));
                }
                return effects;
            }
            case PutCounter -> {
                if (!"P1P1".equals(sa.getParam("CounterType"))) {
                    miss("PutCounter " + sa.getParam("CounterType"));
                    return List.of();
                }
                final int n = amount(me, o, x, sa, "CounterNum", "1");
                if (sa.usesTargeting()) {
                    for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
                        if (c.isCreature() && !o.gone.contains(c.getId()) && sa.canTarget(c)) {
                            final CombatOverlay b = fork(base);
                            b.counters.merge(c.getId(), n, Integer::sum);
                            effects.add(b);
                        }
                    }
                } else if ("Self".equals(sa.getParamOrDefault("Defined", "Self"))) {
                    final CombatOverlay b = fork(base);
                    b.counters.merge(x.getId(), n, Integer::sum);
                    effects.add(b);
                } else {
                    miss("PutCounter defined " + sa.getParam("Defined"));
                    return List.of();
                }
            }
            case PutCounterAll -> {
                final String valid = sa.getParam("ValidCards");
                if (!"P1P1".equals(sa.getParam("CounterType")) || valid == null) {
                    miss("PutCounterAll " + sa.getParam("CounterType"));
                    return List.of();
                }
                final int n = amount(me, o, x, sa, "CounterNum", "1");
                final CombatOverlay b = fork(base);
                for (Card c : me.getGame().getCardsIn(ZoneType.Battlefield)) {
                    if (!o.gone.contains(c.getId()) && c.isValid(valid.split(","), me, x, sa)) {
                        b.counters.merge(c.getId(), n, Integer::sum);
                    }
                }
                effects.add(b);
            }
            case Discard -> {
                final String def = sa.getParamOrDefault("Defined", "");
                final boolean atOpp = opp != null && (sa.usesTargeting() ? sa.canTarget(opp)
                        : "Opponent".equals(def) || "Player.Opponent".equals(def));
                final String mode = sa.getParamOrDefault("Mode", "TgtChoose");
                if (!atOpp || !("TgtChoose".equals(mode) || "Random".equals(mode))) {
                    miss("Discard " + def + " " + mode);
                    return List.of();
                }
                final List<Card> theirs = new ArrayList<>(handOf(opp, o));
                if (theirs.isEmpty()) {
                    return List.of();                    // nothing to discard: the board is the outcome's own
                }
                final int n = Math.min(amount(me, o, x, sa, "NumCards", "1"), theirs.size());
                effects.add(theirDiscard(valuer, ctl, g, me, opp, base, theirs, n));
            }
            case ChangeZone -> {
                // a card of ours back from our graveyard (Alesha's end-step return): one board per card it may take,
                // including a creature this outcome's combat killed, which is in our graveyard by then
                final String to = sa.getParam("Destination");
                if (!"Graveyard".equals(sa.getParam("Origin")) || !sa.usesTargeting()
                        || !("Battlefield".equals(to) || "Hand".equals(to))) {
                    miss("ChangeZone " + sa.getParam("Origin") + ">" + to);
                    return List.of();
                }
                final String[] valid = String.valueOf(sa.getParam("ValidTgts")).split(",");
                final List<Card> grave = new ArrayList<>();
                for (Card c : me.getCardsIn(ZoneType.Graveyard)) {
                    if (!base.graveGone.contains(c.getId())) {
                        grave.add(c);
                    }
                }
                final List<Card> died = new ArrayList<>();
                for (Card c : base.goneCards()) {
                    if (c != null && me.equals(c.getOwner()) && !c.isToken() && !base.exileGone) {
                        died.add(c);
                    }
                }
                for (Card c : grave) {
                    if (c.isValid(valid, me, x, sa)) {
                        final CombatOverlay b = fork(base);
                        if ("Battlefield".equals(to)) {
                            b.graveToField(c);
                        } else {
                            b.graveToHand(c);
                        }
                        effects.add(b);
                    }
                }
                for (Card c : died) {
                    if (c.isValid(valid, me, x, sa)) {
                        final CombatOverlay b = fork(base);
                        b.revive(c);                       // back where it was, fresh: off the board it died on
                        if ("Hand".equals(to)) {
                            b.bounce(c);
                        } else {
                            b.damage.remove(c.getId());
                            b.counters.remove(c.getId());
                            b.tapped.put(c.getId(), false);
                        }
                        effects.add(b);
                    }
                }
            }
            case GainLife -> {
                if (sa.usesTargeting() || !"You".equals(sa.getParamOrDefault("Defined", "You"))) {
                    miss("GainLife for another player");
                    return List.of();
                }
                final CombatOverlay b = fork(base);
                b.life.put(me, lifeOn(me, base) + amount(me, o, x, sa, "LifeAmount", "1"));
                effects.add(b);
            }
            case LoseLife -> {
                if (opp == null || !(sa.usesTargeting() ? sa.canTarget(opp)
                        : "Opponent".equals(sa.getParam("Defined")) || "Player.Opponent".equals(sa.getParam("Defined")))) {
                    miss("LoseLife not at the opponent");
                    return List.of();
                }
                final CombatOverlay b = fork(base);
                b.life.put(opp, lifeOn(opp, o) - amount(me, o, x, sa, "LifeAmount", "1"));
                effects.add(b);
            }
            default -> {
                miss(api.toString());
                return List.of();
            }
        }
        if (discardCost > 0 || discardAfter > 0) {
            final List<CombatOverlay> out = new ArrayList<>();
            for (CombatOverlay e : effects) {
                out.addAll(discards(e, me, handOf(me, e), discardCost + discardAfter, Set.of()));
            }
            return out;
        }
        return effects;
    }

    /**
     * {@code b} with {@code n} cards of {@code hand} discarded: one board per distinct card name for one discard (the
     * judge picks among them with the rest), and for more, the cheapest {@code n} cards by mana value (rare: no creature
     * of the pool discards two). {@code keep}: placeholder ids never discarded.
     */
    private static List<CombatOverlay> discards(CombatOverlay b, Player me, List<Card> hand, int n, Set<Integer> keep) {
        if (n <= 0) {
            final CombatOverlay a = fork(b);
            a.hand.put(me, new ArrayList<>(hand));
            return List.of(a);
        }
        final List<Card> real = new ArrayList<>();
        for (Card c : hand) {
            if (!keep.contains(c.getId())) {
                real.add(c);
            }
        }
        if (real.size() < n) {
            return List.of();
        }
        final List<CombatOverlay> out = new ArrayList<>();
        if (n == 1) {
            final Set<String> seen = new HashSet<>();
            for (Card c : real) {
                if (!seen.add(c.getName())) {
                    continue;
                }
                final CombatOverlay a = fork(b);
                final List<Card> h = new ArrayList<>(hand);
                h.remove(c);
                a.hand.put(me, h);
                a.graveExtra.computeIfAbsent(me, k -> new ArrayList<>()).add(c);
                out.add(a);
            }
            return out;
        }
        real.sort(java.util.Comparator.<Card>comparingInt(c -> c.getCMC()).thenComparingInt(c -> c.getId()));
        final CombatOverlay a = fork(b);
        final List<Card> h = new ArrayList<>(hand);
        for (int k = 0; k < n; k++) {
            h.remove(real.get(k));
            a.graveExtra.computeIfAbsent(me, q -> new ArrayList<>()).add(real.get(k));
        }
        a.hand.put(me, h);
        out.add(a);
        return out;
    }

    /** A copy of {@code b}'s board to change, its lists copied so no two boards share one. */
    static final java.util.concurrent.atomic.AtomicLong TAX_UNPAYABLE = new java.util.concurrent.atomic.AtomicLong();

    /**
     * {@link #fork} of {@code base} with the tax {@code me} owes for aiming {@code sa} at their {@code c} paid
     * (CombatTricks.targetTax): its mana by the judge's plan from the sources the activation left ({@code tapped} and
     * {@code paid} excluded), those tapped, its life taken. Null when it cannot be paid or not read: Forge would counter
     * the ability, so that outcome is not one the engine can have.
     */
    private static CombatOverlay taxedFork(CombatOverlay base, Card c, SpellAbility sa, Player me, Set<Integer> tapped,
                                           List<Card> paid, CombatOverlay o) {
        final CombatTricks.Tax tax = CombatTricks.targetTax(c, sa, me);
        if (tax.isFree()) {
            return fork(base);
        }
        if (tax.unreadable() || tax.life() > (base.life.containsKey(me) ? base.life.get(me) : lifeOn(me, o))) {
            TAX_UNPAYABLE.incrementAndGet();
            return null;
        }
        List<Card> more = List.of();
        if (tax.mana() != null && !tax.mana().isNoCost()) {
            final Set<Integer> spent = new java.util.HashSet<>(tapped);
            for (Card p : paid) {
                spent.add(p.getId());
            }
            final SpellAbility fake = new SpellAbility.EmptySa(sa.getHostCard(), me);
            fake.setActivatingPlayer(me);
            more = CombatTricks.paySet(List.of(new CombatTricks.Use(fake, tax.mana(), 1)),
                    CombatTricks.sources(me, spent), null);
            if (more == null) {
                TAX_UNPAYABLE.incrementAndGet();
                return null;
            }
        }
        final CombatOverlay b = fork(base);
        for (Card p : more) {
            b.tapped.put(p.getId(), true);
        }
        if (tax.life() > 0) {
            b.life.put(me, (base.life.containsKey(me) ? base.life.get(me) : lifeOn(me, o)) - tax.life());
        }
        return b;
    }

    private static CombatOverlay fork(CombatOverlay b) {
        final CombatOverlay a = new CombatOverlay();
        a.copyBoardFrom(b);
        a.phase = b.phase;
        a.turn = b.turn;
        a.activeSeat = b.activeSeat;
        a.canBlockMemo = b.canBlockMemo;
        for (Map.Entry<Player, List<Card>> e : b.hand.entrySet()) {
            a.hand.put(e.getKey(), new ArrayList<>(e.getValue()));
        }
        for (Map.Entry<Player, List<Card>> e : b.graveExtra.entrySet()) {
            a.graveExtra.put(e.getKey(), new ArrayList<>(e.getValue()));
        }
        return a;
    }

    /** {@code me}'s hand on the outcome's board. */
    private static List<Card> handOf(Player me, CombatOverlay o) {
        return Bloodthirst.handOf(me, o);
    }

    /**
     * Whether a permanent of ours on the outcome's board stashes the cards an opponent discards for us to play (Tinybones,
     * Bauble Burglar): a Discarded trigger on cards they own that exiles the card, and a static that lets us play cards
     * from exile we do not own. Read from the script, so any card built that way counts.
     */
    static boolean stashes(Player me, CombatOverlay o) {
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (o.gone.contains(c.getId()) || o.bounced.contains(c.getId()) || o.exiledFromPlay.contains(c.getId())) {
                continue;
            }
            boolean exiles = false;
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                if (t.getMode() == forge.game.trigger.TriggerType.Discarded
                        && String.valueOf(t.getParam("ValidCard")).contains("OppOwn") && t.hasParam("Execute")) {
                    final String ex = String.valueOf(c.getSVar(t.getParam("Execute")));
                    exiles |= ex.contains("ChangeZone") && ex.contains("Destination$ Exile");
                }
            }
            if (!exiles) {
                continue;
            }
            for (forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
                if ("Continuous".equals(st.getParam("Mode")) && st.hasParam("MayPlay")
                        && String.valueOf(st.getParam("AffectedZone")).contains("Exile")
                        && String.valueOf(st.getParam("Affected")).contains("YouDontOwn")) {
                    return true;
                }
            }
        }
        return false;
    }

    private static Player opponent(Game g, Player me) {
        for (Player p : g.getPlayers()) {
            if (p != me) {
                return p;
            }
        }
        return null;
    }

    /** {@code p}'s life on the board {@code o} shows (its own life where the board does not change it). */
    private static int lifeOn(Player p, CombatOverlay o) {
        final Integer l = o.life.get(p);
        return l == null ? p.getLife() : l;
    }

    private static int toughnessOn(Card c, CombatOverlay o) {
        return c.getNetToughness() + o.counters.getOrDefault(c.getId(), 0);
    }

    private static int damageOn(Card c, CombatOverlay o) {
        return o.damage.getOrDefault(c.getId(), c.getDamage());
    }

    /**
     * An ability's amount on the outcome's board: a number as written; a count of our permanents
     * ({@code Count$Valid <spec>}, Krenko's goblins) over the outcome's battlefield and the permanents it adds; anything
     * else read off the live board (counted, {@link #LIVE_AMOUNT}).
     */
    static int amount(Player me, CombatOverlay o, Card host, SpellAbility sa, String param, String dflt) {
        final String raw = sa.getParamOrDefault(param, dflt);
        try {
            return Integer.parseInt(raw.trim());
        } catch (NumberFormatException ignored) {
            // an expression
        }
        final String svar = host.getSVar(raw);
        if (svar != null && svar.startsWith("Count$Valid ")) {
            final String[] spec = svar.substring("Count$Valid ".length()).trim().split(",");
            int n = 0;
            for (Card c : me.getGame().getCardsIn(ZoneType.Battlefield)) {
                if (!o.gone.contains(c.getId()) && !o.bounced.contains(c.getId())
                        && !o.exiledFromPlay.contains(c.getId()) && c.isValid(spec, me, host, sa)) {
                    n++;
                }
            }
            for (List<Card> adds : o.fieldAdds.values()) {
                for (Card c : adds) {
                    if (c.isValid(spec, me, host, sa)) {
                        n++;
                    }
                }
            }
            return n;
        }
        LIVE_AMOUNT.incrementAndGet();
        return AbilityUtils.calculateAmount(host, raw, sa);
    }

    /**
     * {@code n} prototype tokens of {@code script} for {@code me}. On the live game they are built once per script and
     * kept on our seat's controller (ExternalController.tapEngineTokens), because each prototype is a card the game
     * numbers and building them per outcome would spend the live game's card numbers; on an engine copy, which is thrown
     * away, they are built fresh.
     */
    static List<Card> tokens(ExternalController ctl, Game g, String script, SpellAbility sa, Player me, int n) {
        // keyed by owner too: the defender's prototypes (DefenderTokens) are theirs, ours are ours
        final List<Card> have = g == ctl.getGame()
                ? ctl.tapEngineTokens.computeIfAbsent(script + "@" + me.getId(), k -> new ArrayList<>())
                : new ArrayList<>();
        synchronized (have) {
            try {
                while (have.size() < n) {
                    // numbered from the search's own counters: building it must not renumber the game (OwnIds)
                    final Card c = OwnIds.mint(g, () -> forge.game.card.token.TokenInfo.getProtoType(script, sa, me));
                    if (c == null) {
                        break;
                    }
                    have.add(c);
                }
            } catch (RuntimeException e) {
                Failures.fail("TapEngine.tokens", e);
            }
            return new ArrayList<>(have.subList(0, Math.min(n, have.size())));
        }
    }
}
