package forge.azbridge;

import forge.ai.ComputerUtilCard;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.card.CardLists;
import forge.game.cost.CostDiscard;
import forge.game.cost.CostExile;
import forge.game.cost.CostReturn;
import forge.game.cost.CostSacrifice;
import forge.game.cost.CostTapType;
import forge.game.cost.CostUntapType;
import forge.game.cost.PaymentDecision;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Which cards pay a COST that chooses cards -- discard, sacrifice, tap or untap a permanent, return permanents to
 * hand, exile from one zone -- chosen by the judge on the boards each choice leaves.
 *
 * <p>A cost is not an action the policy picks: the policy chose the spell, and among the ways to pay for it the
 * one that leaves the best board is a question of value, the way X and combat are. So each candidate set of cards
 * is applied to the live board as an overlay (discarded to the graveyard, sacrificed, tapped) and the solver value
 * net ranks them. Forge's AI answers everything this does not model (sacrificing everything, discarding the hand,
 * random discards, tapping for total power) and is the fallback on any doubt.
 */
public final class CostSolver extends forge.ai.AiCostDecision {

    static final AtomicLong DECIDED = new AtomicLong();
    static final AtomicLong FORGE = new AtomicLong();
    /** Above this many candidate sets the choice stays Forge's rather than an enumeration cut short. */
    private static final int MAX_SETS = 128;

    private final NetAgent agent;
    private final int seat;

    private CostSolver(Player ai, SpellAbility sa, boolean effect, boolean payMana, NetAgent agent, int seat) {
        super(ai, sa, effect, payMana);
        this.agent = agent;
        this.seat = seat;
    }

    /** The cost decider for {@code ai}'s payment: the judge on a net seat, Forge's AI everywhere else. */
    public static forge.ai.AiCostDecision forPayment(Player ai, SpellAbility sa, boolean effect, boolean payMana) {
        if (LoopFinder.pays(ai)) {
            return new LoopCostDecision(ai, sa, effect, payMana);   // a loop finder run: the search chooses
        }
        if (ai != null && ai.getController() instanceof ExternalController ec) {
            final NetAgent a = ec.costSolverAgent();
            if (a != null) {
                return new CostSolver(ai, sa, effect, payMana, a, ec.seatIndex());
            }
        }
        if (ai != null && ai.getController() instanceof RolloutController) {
            return new CopyCostDecision(ai, sa, effect, payMana);   // a lookahead copy pays as the live seat would
        }
        return new forge.ai.AiCostDecision(ai, sa, effect, payMana);
    }

    /**
     * A lookahead copy's cost decisions: Forge's AI, except that a sacrifice it declines is paid as our live seat pays it
     * (CostSolver.visit(CostSacrifice)) with the weakest legal fodder -- a copy has no judge to rank them. Otherwise the
     * probe valued a cast the live game makes (Fling with one creature) as a cast that failed.
     */
    static final class CopyCostDecision extends forge.ai.AiCostDecision {
        private final Player who;
        private final SpellAbility what;

        CopyCostDecision(Player ai, SpellAbility sa, boolean effect, boolean payMana) {
            super(ai, sa, effect, payMana);
            this.who = ai;
            this.what = sa;
        }

        @Override
        public PaymentDecision visit(CostSacrifice cost) {
            // the trick plan's fodder, staged by CombatRollout.playTricks: what the plan valued is paid
            final forge.game.card.CardCollection staged = STAGED.get().remove(stageKey(what, cost));
            if (staged != null && !staged.isEmpty()) {
                return PaymentDecision.card(staged);
            }
            final PaymentDecision forge = super.visit(cost);
            if (forge != null || cost.payCostFromSource() || "OriginalHost".equals(cost.getType())
                    || "All".equals(cost.getAmount())) {
                return forge;
            }
            final int k = cost.getAbilityAmount(what);
            final CardCollectionView valid = CardLists.getValidCards(who.getCardsIn(ZoneType.Battlefield),
                    cost.getType().split(";"), who, what.getHostCard(), what);
            return k <= 0 || valid.size() < k ? null : weakest(valid, k);
        }
    }

    /** The {@code k} weakest creatures of {@code cards} by Forge's evaluation, ties by id (deterministic). */
    static PaymentDecision weakest(Iterable<Card> cards, int k) {
        final List<Card> w = new ArrayList<>();
        cards.forEach(w::add);
        w.sort(java.util.Comparator.comparingInt((Card c) -> ComputerUtilCard.evaluateCreature(c)).thenComparingInt(Card::getId));
        return PaymentDecision.card(new CardCollection(w.subList(0, k)));
    }

    static String readout() {
        return String.format("COST SOLVER: %,d costs chosen by the judge, %,d left to Forge; mana costs priced in "
                + "plans %,d, paid as priced %,d", DECIDED.get(), FORGE.get(), PRICED.get(),
                STAGED_PAID.get()) + (LEFT_TO_FORGE.isEmpty() ? " | no unmodelled cost types paid"
                : " | unmodelled cost types paid by Forge: " + new java.util.TreeMap<>(LEFT_TO_FORGE));
    }

    /**
     * Card-choosing costs the judge does not model yet, still answered by Forge's AI: counted by type, so the readout
     * says exactly which choices on our seat are not ours (and how often), rather than leaving them silent.
     */
    static final java.util.concurrent.ConcurrentHashMap<String, AtomicLong> LEFT_TO_FORGE =
            new java.util.concurrent.ConcurrentHashMap<>();

    private static PaymentDecision leftToForge(String type, PaymentDecision d) {
        if (d != null) {
            LEFT_TO_FORGE.computeIfAbsent(type, k -> new AtomicLong()).incrementAndGet();
        }
        return d;
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostRemoveCounter cost) {
        return leftToForge("RemoveCounter", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostRemoveAnyCounter cost) {
        return leftToForge("RemoveAnyCounter", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostReveal cost) {
        return leftToForge("Reveal", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostRevealChosen cost) {
        return leftToForge("RevealChosen", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostGainControl cost) {
        return leftToForge("GainControl", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostPutCounter cost) {
        return leftToForge("PutCounter", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostPutCardToLib cost) {
        return leftToForge("PutCardToLib", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostExiledMoveToGrave cost) {
        return leftToForge("ExiledMoveToGrave", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostExileFromStack cost) {
        return leftToForge("ExileFromStack", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostChooseColor cost) {
        return leftToForge("ChooseColor", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostChooseCreatureType cost) {
        return leftToForge("ChooseCreatureType", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostCollectEvidence cost) {
        return leftToForge("CollectEvidence", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostForage cost) {
        return leftToForge("Forage", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostEnlist cost) {
        return leftToForge("Enlist", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostBehold cost) {
        return leftToForge("Behold", super.visit(cost));
    }

    @Override
    public PaymentDecision visit(forge.game.cost.CostBeholdExile cost) {
        return leftToForge("BeholdExile", super.visit(cost));
    }

    private enum Kind { DISCARD, SACRIFICE, TAP, UNTAP, RETURN, EXILE_GRAVE, EXILE_HAND, EXILE_PLAY }

    /**
     * *** A MANA ACTIVATION'S COST IS PRICED IN THE PLAN THAT USES IT. *** The judge ranks payment plans on the boards
     * they leave; an activation that also sacrifices a creature, taps another, discards or exiles a card was ranked as
     * if only its source tapped. Here: the cards this cost part would be paid with now (this solver's choice, exactly
     * as at payment), applied to the plan's board {@code o}; null when the part chooses no cards here. The plan the
     * judge picks stages its choices ({@link #STAGED}), so the cards priced are the cards paid.
     */
    static forge.game.card.CardCollection priceInto(Player me, SpellAbility ability, forge.game.cost.CostPart part,
                                                    CombatOverlay o) {
        try {
            final Kind kind = kindOf(part);
            if (kind == null) {
                return null;
            }
            ability.setActivatingPlayer(me);
            final PaymentDecision pd = part.accept(forPayment(me, ability, false, true));
            if (pd == null || pd.cards == null || pd.cards.isEmpty()) {
                return null;
            }
            final List<Card> chosen = new ArrayList<>(pd.cards);
            apply(me, kind, chosen, o);
            PRICED.incrementAndGet();
            return new forge.game.card.CardCollection(chosen);
        } catch (RuntimeException e) {
            Failures.fail("CostSolver.priceInto", e);
            return null;
        }
    }

    /** {@code chosen} paying {@code part}, applied to {@code o} again (another board of the same plan). */
    static void applyChosen(Player me, forge.game.cost.CostPart part, List<Card> chosen, CombatOverlay o) {
        final Kind kind = kindOf(part);
        if (kind != null) {
            apply(me, kind, chosen, o);
        }
    }

    /**
     * The cards {@code me} could pay {@code part} of {@code ability} with when the part takes exactly ONE card by a choice
     * this solver models (sacrifice, tap, untap, return, discard, a one-zone exile), read from the part's own zone and
     * type; null for any other part. The regeneration search (RegenSearch) values one board per card.
     */
    static List<Card> oneCardChoices(Player me, SpellAbility ability, forge.game.cost.CostPart part) {
        final Kind kind = kindOf(part);
        if (kind == null || part.getAbilityAmount(ability) != 1 || part.getType() == null) {
            return null;
        }
        final ZoneType z = switch (kind) {
            case DISCARD, EXILE_HAND -> ZoneType.Hand;
            case EXILE_GRAVE -> ZoneType.Graveyard;
            default -> ZoneType.Battlefield;
        };
        final Card source = ability.getHostCard();
        final List<Card> out = new ArrayList<>();
        for (Card c : CardLists.getValidCards(me.getCardsIn(z), part.getType().split(";"), me, source, ability)) {
            if ((kind == Kind.TAP && (c.isTapped() || (c == source && !((CostTapType) part).canTapSource)))
                    || (kind == Kind.UNTAP && (!c.isTapped() || (c == source && !((CostUntapType) part).canUntapSource)))) {
                continue;
            }
            out.add(c);
        }
        return out;
    }

    /** The kind of card choice a cost part makes, or null when it makes none this models. */
    private static Kind kindOf(forge.game.cost.CostPart part) {
        if (part.payCostFromSource()) {
            return null;
        }
        if (part instanceof CostSacrifice) {
            return Kind.SACRIFICE;
        } else if (part instanceof CostTapType) {
            return Kind.TAP;
        } else if (part instanceof CostUntapType) {
            return Kind.UNTAP;
        } else if (part instanceof CostReturn) {
            return Kind.RETURN;
        } else if (part instanceof CostDiscard) {
            return Kind.DISCARD;
        } else if (part instanceof CostExile ce && ce.getFrom().size() == 1) {
            final ZoneType z = ce.getFrom().get(0);
            return z == ZoneType.Graveyard ? Kind.EXILE_GRAVE : z == ZoneType.Hand ? Kind.EXILE_HAND
                    : z == ZoneType.Battlefield ? Kind.EXILE_PLAY : null;
        }
        return null;
    }

    private static void apply(Player me, Kind kind, List<Card> chosen, CombatOverlay o) {
        {
            switch (kind) {
                case DISCARD -> {
                    final List<Card> h = o.hand.containsKey(me) ? new ArrayList<>(o.hand.get(me)) : new ArrayList<>(me.getCardsIn(ZoneType.Hand));
                    h.removeAll(chosen);
                    o.hand.put(me, h);
                    o.graveExtra.computeIfAbsent(me, q -> new ArrayList<>()).addAll(chosen);
                }
                case SACRIFICE -> chosen.forEach(o::kill);
                case TAP -> chosen.forEach(c -> o.tapped.put(c.getId(), Boolean.TRUE));
                case UNTAP -> chosen.forEach(c -> o.tapped.put(c.getId(), Boolean.FALSE));
                case RETURN -> chosen.forEach(o::bounce);
                case EXILE_GRAVE -> chosen.forEach(c -> {
                    o.graveGone.add(c.getId());
                    o.exileExtra.computeIfAbsent(c.getOwner(), q -> new ArrayList<>()).add(c);
                });
                case EXILE_HAND -> {
                    final List<Card> h = o.hand.containsKey(me) ? new ArrayList<>(o.hand.get(me)) : new ArrayList<>(me.getCardsIn(ZoneType.Hand));
                    h.removeAll(chosen);
                    o.hand.put(me, h);
                    o.exileExtra.computeIfAbsent(me, q -> new ArrayList<>()).addAll(chosen);
                }
                case EXILE_PLAY -> chosen.forEach(c -> {
                    o.exiledFromPlay.add(c.getId());
                    o.exileExtra.computeIfAbsent(c.getOwner(), q -> new ArrayList<>()).add(c);
                });
            }
        }
    }

    /** The judged plan's cost choices, by {@link #stageKey}, consumed when that part is paid (this thread's next
     *  payment). Not by the part object: Forge pays an adjusted copy of the cost (CostAdjustment.adjust). */
    static final ThreadLocal<java.util.HashMap<String, forge.game.card.CardCollection>> STAGED =
            ThreadLocal.withInitial(java.util.HashMap::new);

    /** The activation's source card, the cost part's kind and its description. */
    static String stageKey(SpellAbility ability, forge.game.cost.CostPart part) {
        return (ability == null || ability.getHostCard() == null ? -1 : ability.getHostCard().getId()) + "|"
                + part.getClass().getSimpleName() + "|" + part;
    }
    static final AtomicLong PRICED = new AtomicLong();
    static final AtomicLong STAGED_PAID = new AtomicLong();

    @Override
    public PaymentDecision visit(CostReturn cost) {
        final PaymentDecision forge = super.visit(cost);
        if (forge == null || cost.payCostFromSource()) {
            return forge;
        }
        final CardCollectionView valid = CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield),
                cost.getType().split(";"), player, source, ability);
        return pick(valid, cost.getAbilityAmount(ability), Kind.RETURN, forge, cost);
    }

    @Override
    public PaymentDecision visit(CostUntapType cost) {
        final PaymentDecision forge = super.visit(cost);
        if (forge == null) {
            return forge;
        }
        final List<Card> valid = new ArrayList<>();
        for (Card c : CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield), cost.getType().split(";"),
                player, source, ability)) {
            if (c.isTapped() && (cost.canUntapSource || c != source)) {
                valid.add(c);
            }
        }
        return pick(valid, cost.getAbilityAmount(ability), Kind.UNTAP, forge, cost);
    }

    /** An exile cost from ONE zone (graveyard, hand or battlefield); several zones stay Forge's. */
    @Override
    public PaymentDecision visit(CostExile cost) {
        final PaymentDecision forge = super.visit(cost);
        if (forge == null || cost.payCostFromSource() || cost.getFrom().size() != 1 || "All".equals(cost.getAmount())) {
            return forge;
        }
        final ZoneType z = cost.getFrom().get(0);
        final Kind kind = z == ZoneType.Graveyard ? Kind.EXILE_GRAVE : z == ZoneType.Hand ? Kind.EXILE_HAND
                : z == ZoneType.Battlefield ? Kind.EXILE_PLAY : null;
        if (kind == null) {
            return forge;
        }
        final CardCollectionView valid = CardLists.getValidCards(player.getCardsIn(z), cost.getType().split(";"),
                player, source, ability);
        return pick(valid, cost.getAbilityAmount(ability), kind, forge, cost);
    }

    @Override
    public PaymentDecision visit(CostDiscard cost) {
        final PaymentDecision forge = super.visit(cost);
        final String type = cost.getType();
        if (forge == null || cost.payCostFromSource() || type.equals("Hand") || type.equals("Random")
                || type.equals("LastDrawn") || type.contains("WithSameName") || type.contains("WithDifferentNames")) {
            return forge;
        }
        final CardCollectionView valid = CardLists.getValidCards(player.getCardsIn(ZoneType.Hand), type.split(";"),
                player, source, ability);
        return pick(valid, cost.getAbilityAmount(ability), Kind.DISCARD, forge, cost);
    }

    @Override
    public PaymentDecision visit(CostSacrifice cost) {
        final PaymentDecision forge = super.visit(cost);
        if (cost.payCostFromSource() || "OriginalHost".equals(cost.getType()) || "All".equals(cost.getAmount())) {
            return forge;
        }
        final CardCollectionView valid = CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield),
                cost.getType().split(";"), player, source, ability);
        final int k = cost.getAbilityAmount(ability);
        if (forge == null) {
            // *** FORGE'S AI DECLINING A SACRIFICE DOES NOT CANCEL OUR CAST. *** The policy chose this cast with the
            // sacrifice part of its cost; Forge's AI declines a sacrifice it would not make itself (Fling with nothing it
            // calls fodder), and the null failed the cast the net chose. With enough legal fodder our seat pays: the
            // judge's pick among them, or, with no choice or no ranking, the weakest.
            if (k <= 0 || valid.size() < k) {
                return null;                           // nothing legal to pay with: the cast cannot be paid
            }
            final List<Card> guarded = Lethal.drainLast(ability, valid);
            final List<Card> pool = guarded.size() >= k ? guarded : new ArrayList<>(valid);
            PaymentDecision ours = pick(pool, k, Kind.SACRIFICE, null, cost);
            if (ours == null) {
                ours = weakest(pool, k);
            }
            FORGE_DECLINED_SAC.incrementAndGet();
            if (ExternalController.traceCast()) {
                System.out.println("  [sac-forge-declined] " + source + " sacrifice " + k + " of " + valid + " -> "
                        + ours.cards + LogTag.where(player.getGame()));
            }
            return ours;
        }
        // a lethal line's outlet feeds our drain permanents last (Lethal.DRAIN_GUARD); with no choice left among the
        // rest, those are the payment, never Forge's pick from the whole list
        final List<Card> guarded = Lethal.drainLast(ability, valid);
        if (guarded.size() < valid.size() && guarded.size() <= k && k > 0) {
            return PaymentDecision.card(new forge.game.card.CardCollection(guarded));
        }
        return pick(guarded, k, Kind.SACRIFICE, forge, cost);
    }

    /** Sacrifices Forge's AI declined that our seat paid (the cast the policy chose would otherwise have failed). */
    static final java.util.concurrent.atomic.AtomicLong FORGE_DECLINED_SAC = new java.util.concurrent.atomic.AtomicLong();

    @Override
    public PaymentDecision visit(CostTapType cost) {
        final PaymentDecision forge = super.visit(cost);
        final String type = cost.getType();
        if (forge == null || type.contains("withTotalPowerGE") || type.contains("sharesCreatureTypeWith")) {
            return forge;
        }
        final List<Card> valid = new ArrayList<>();
        for (Card c : CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield), type.split(";"), player,
                source, ability)) {
            if (!c.isTapped() && (cost.canTapSource || c != source)) {
                valid.add(c);
            }
        }
        return pick(valid, cost.getAbilityAmount(ability), Kind.TAP, forge, cost);
    }

    /** The judge's best {@code k} of {@code valid}, or Forge's decision when there is no choice or no ranking. */
    private PaymentDecision pick(Iterable<Card> validIt, int k, Kind kind, PaymentDecision forge,
                                 forge.game.cost.CostPart part) {
        try {
            final List<Card> valid = new ArrayList<>();
            for (Card c : validIt) {
                valid.add(c);
            }
            // the judged payment priced its plan with these cards (ExternalController.judgePlan): they are paid
            final forge.game.card.CardCollection staged = STAGED.get().remove(stageKey(ability, part));
            if (staged != null && staged.size() == k && valid.containsAll(staged)) {
                STAGED_PAID.incrementAndGet();
                return PaymentDecision.card(staged);
            }
            final int n = valid.size();
            if (k <= 0 || n <= k) {
                return forge;                          // no choice to make
            }
            final List<int[]> sets = subsets(n, k);
            if (sets == null) {
                FORGE.incrementAndGet();
                // expected: more card sets than the judge enumerates is outside the solver by design: Forge decides
                Failures.expected("CostSolver.pick.tooManySets", "more card sets than the judge enumerates: Forge decides");
                return forge;
            }
            final int best = rankSets(valid, sets, kind);
            if (best < 0) {
                FORGE.incrementAndGet();
                Failures.fail("CostSolver.pick.unranked", "the judge ranked no set: Forge decides");
                return forge;
            }
            final forge.game.card.CardCollection out = new forge.game.card.CardCollection();
            for (int j : sets.get(best)) {
                out.add(valid.get(j));
            }
            DECIDED.incrementAndGet();
            return PaymentDecision.card(out);
        } catch (RuntimeException e) {
            Failures.fail("CostSolver.pick", e);
            FORGE.incrementAndGet();
            return forge;
        }
    }

    /**
     * The judge's best of {@code sets} (index lists into {@code valid}) as a {@code kind} payment: each set applied to
     * the board as what it leaves, the solver value net ranking the boards; -1 when it cannot rank them.
     */
    private int rankSets(List<Card> valid, List<int[]> sets, Kind kind) {
        {
            final List<Card> hand = new ArrayList<>(player.getCardsIn(ZoneType.Hand));
            final List<CombatOverlay> os = new ArrayList<>(sets.size());
            for (int[] s : sets) {
                final CombatOverlay o = new CombatOverlay();
                o.postCombat = false;                  // valued at the live phase
                o.phase = null;
                final List<Card> chosen = new ArrayList<>();
                for (int j : s) {
                    chosen.add(valid.get(j));
                }
                switch (kind) {
                    case DISCARD -> {
                        final List<Card> h = new ArrayList<>(hand);
                        h.removeAll(chosen);
                        o.hand.put(player, h);
                        o.graveExtra.put(player, chosen);
                    }
                    case SACRIFICE -> chosen.forEach(o::kill);
                    case TAP -> chosen.forEach(c -> o.tapped.put(c.getId(), Boolean.TRUE));
                    case UNTAP -> chosen.forEach(c -> o.tapped.put(c.getId(), Boolean.FALSE));
                    case RETURN -> chosen.forEach(o::bounce);
                    case EXILE_GRAVE -> chosen.forEach(c -> {
                        o.graveGone.add(c.getId());
                        o.exileExtra.computeIfAbsent(c.getOwner(), q -> new ArrayList<>()).add(c);
                    });
                    case EXILE_HAND -> {
                        final List<Card> h = new ArrayList<>(hand);
                        h.removeAll(chosen);
                        o.hand.put(player, h);
                        o.exileExtra.computeIfAbsent(player, q -> new ArrayList<>()).addAll(chosen);
                    }
                    case EXILE_PLAY -> chosen.forEach(c -> {
                        o.exiledFromPlay.add(c.getId());
                        o.exileExtra.computeIfAbsent(c.getOwner(), q -> new ArrayList<>()).add(c);
                    });
                }
                os.add(o);
            }
            final float[] v = agent.valuer().handValues(player.getGame(), seat, os, "spell");
            if (v == null) {
                return -1;
            }
            int best = 0;
            for (int i = 1; i < v.length; i++) {
                if (v[i] > v[best]) {
                    best = i;
                }
            }
            return best;
        }
    }

    private static Kind kindOf(forge.game.cost.CostPartWithList part) {
        if (part instanceof CostDiscard) {
            return Kind.DISCARD;
        }
        if (part instanceof CostSacrifice) {
            return Kind.SACRIFICE;
        }
        if (part instanceof CostReturn) {
            return Kind.RETURN;
        }
        if (part instanceof CostTapType) {
            return Kind.TAP;
        }
        if (part instanceof CostUntapType) {
            return Kind.UNTAP;
        }
        if (part instanceof CostExile ce && ce.getFrom().size() == 1) {
            final ZoneType z = ce.getFrom().get(0);
            return z == ZoneType.Graveyard ? Kind.EXILE_GRAVE : z == ZoneType.Hand ? Kind.EXILE_HAND
                    : z == ZoneType.Battlefield ? Kind.EXILE_PLAY : null;
        }
        return null;
    }

    /**
     * The judge's choice of {@code k} of {@code valid} to pay {@code part} with, for {@code payer}'s net seat
     * (ExternalController.chooseCardsForCost); null when it is not the judge's to make -- a part kind it does not model, no
     * judge on this seat, too many sets, no ranking -- and the caller leaves it to Forge.
     */
    static forge.game.card.CardCollection judgeForCost(Player payer, SpellAbility sa, CardCollectionView valid, int k,
                                                        forge.game.cost.CostPartWithList part) {
        final Kind kind = kindOf(part);
        if (kind == null || !(forPayment(payer, sa, true, false) instanceof CostSolver cs)) {
            return null;
        }
        final List<Card> v = new ArrayList<>();
        valid.forEach(v::add);
        if (k <= 0 || v.size() < k) {
            return null;
        }
        if (v.size() == k) {
            return new forge.game.card.CardCollection(v);
        }
        final List<int[]> sets = subsets(v.size(), k);
        return judgedSet(cs, v, sets, kind);
    }

    /**
     * "Discard N cards unless you discard a [type]" (ExternalController.chooseCardsToDiscardUnlessType): the judge ranks
     * every single card of the type against every N-card set (all of a smaller hand); null when not the judge's.
     */
    static forge.game.card.CardCollection judgeDiscardUnlessType(Player payer, SpellAbility sa, CardCollectionView hand,
                                                                  int num, String[] types) {
        if (!(forPayment(payer, sa, true, false) instanceof CostSolver cs)) {
            return null;
        }
        final List<Card> v = new ArrayList<>();
        hand.forEach(v::add);
        final List<int[]> sets = new ArrayList<>();
        final CardCollectionView typed = CardLists.getValidCards(hand, types, payer,
                sa == null ? null : sa.getHostCard(), sa);
        for (int i = 0; i < v.size(); i++) {
            if (typed.contains(v.get(i))) {
                sets.add(new int[]{i});
            }
        }
        if (v.size() <= num) {
            final int[] all = new int[v.size()];
            for (int i = 0; i < all.length; i++) {
                all[i] = i;
            }
            sets.add(all);
        } else {
            final List<int[]> s = subsets(v.size(), num);
            if (s == null) {
                FORGE.incrementAndGet();
                // expected: more card sets than the judge enumerates is outside the solver by design: Forge decides
                Failures.expected("CostSolver.discard.tooManySets", "more card sets than the judge enumerates: Forge decides");
                return null;
            }
            sets.addAll(s);
        }
        if (sets.size() > MAX_SETS) {
            FORGE.incrementAndGet();
            // expected: more card sets than the judge enumerates is outside the solver by design: Forge decides
            Failures.expected("CostSolver.discard.tooManySets", "more card sets than the judge enumerates: Forge decides");
            return null;
        }
        return judgedSet(cs, v, sets, Kind.DISCARD);
    }

    private static forge.game.card.CardCollection judgedSet(CostSolver cs, List<Card> v, List<int[]> sets, Kind kind) {
        if (sets == null || sets.isEmpty()) {
            FORGE.incrementAndGet();
            Failures.fail("CostSolver.judgedSet.noSets", "no card set to judge: Forge decides");
            return null;
        }
        final int best;
        try {
            best = sets.size() == 1 ? 0 : cs.rankSets(v, sets, kind);
        } catch (RuntimeException e) {
            Failures.fail("CostSolver.judgedSet", e);
            FORGE.incrementAndGet();
            return null;
        }
        if (best < 0) {
            FORGE.incrementAndGet();
            Failures.fail("CostSolver.judgedSet.unranked", "the judge ranked no set: Forge decides");
            return null;
        }
        final forge.game.card.CardCollection out = new forge.game.card.CardCollection();
        for (int j : sets.get(best)) {
            out.add(v.get(j));
        }
        DECIDED.incrementAndGet();
        return out;
    }

    /** All k-subsets of n in lexicographic order, or null past MAX_SETS. */
    private static List<int[]> subsets(int n, int k) {
        final List<int[]> out = new ArrayList<>();
        final int[] idx = new int[k];
        for (int i = 0; i < k; i++) {
            idx[i] = i;
        }
        while (true) {
            out.add(idx.clone());
            if (out.size() > MAX_SETS) {
                return null;
            }
            int i = k - 1;
            while (i >= 0 && idx[i] == n - k + i) {
                i--;
            }
            if (i < 0) {
                return out;
            }
            idx[i]++;
            for (int j = i + 1; j < k; j++) {
                idx[j] = idx[j - 1] + 1;
            }
        }
    }
}
