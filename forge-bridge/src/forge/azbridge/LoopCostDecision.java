package forge.azbridge;

import forge.game.card.Card;
import forge.game.card.CardCollection;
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

/**
 * The loop finder's payment of card-choosing costs: which permanent is sacrificed, tapped, untapped or returned, which
 * card is discarded or exiled, is a choice on the finder's tape, so the search branches over it instead of taking
 * Forge's AI's pick. Forge's AI also REFUSES costs it judges bad (sacrificing a creature it values); here a cost is
 * refused only when there are not enough legal cards to pay it. The legal sets are CostSolver's, which the pilot uses.
 * Cost shapes CostSolver leaves to Forge (paying with the source itself, "All", random or whole-hand discards, total
 * power) stay Forge's here too.
 */
final class LoopCostDecision extends forge.ai.AiCostDecision {

    LoopCostDecision(Player ai, SpellAbility sa, boolean effect, boolean payMana) {
        super(ai, sa, effect, payMana);
    }

    @Override
    public PaymentDecision visit(CostReturn cost) {
        if (cost.payCostFromSource()) {
            return super.visit(cost);
        }
        return pick("return", CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield), cost.getType().split(";"),
                player, source, ability), cost.getAbilityAmount(ability));
    }

    @Override
    public PaymentDecision visit(CostUntapType cost) {
        final List<Card> valid = new ArrayList<>();
        for (Card c : CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield), cost.getType().split(";"),
                player, source, ability)) {
            if (c.isTapped() && (cost.canUntapSource || c != source)) {
                valid.add(c);
            }
        }
        return pick("untap", valid, cost.getAbilityAmount(ability));
    }

    @Override
    public PaymentDecision visit(CostExile cost) {
        if (cost.payCostFromSource() || cost.getFrom().size() != 1 || "All".equals(cost.getAmount())) {
            return super.visit(cost);
        }
        final ZoneType z = cost.getFrom().get(0);
        return pick("exile", CardLists.getValidCards(player.getCardsIn(z), cost.getType().split(";"), player, source,
                ability), cost.getAbilityAmount(ability));
    }

    @Override
    public PaymentDecision visit(CostDiscard cost) {
        final String type = cost.getType();
        if (cost.payCostFromSource() || type.equals("Hand") || type.equals("Random") || type.equals("LastDrawn")
                || type.contains("WithSameName") || type.contains("WithDifferentNames")) {
            return super.visit(cost);
        }
        return pick("discard", CardLists.getValidCards(player.getCardsIn(ZoneType.Hand), type.split(";"), player, source,
                ability), cost.getAbilityAmount(ability));
    }

    @Override
    public PaymentDecision visit(CostSacrifice cost) {
        if (cost.payCostFromSource() || "OriginalHost".equals(cost.getType()) || "All".equals(cost.getAmount())) {
            return super.visit(cost);
        }
        return pick("sacrifice", CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield),
                cost.getType().split(";"), player, source, ability), cost.getAbilityAmount(ability));
    }

    @Override
    public PaymentDecision visit(CostTapType cost) {
        final String type = cost.getType();
        if (type.contains("withTotalPowerGE") || type.contains("sharesCreatureTypeWith")) {
            return super.visit(cost);
        }
        final List<Card> valid = new ArrayList<>();
        for (Card c : CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield), type.split(";"), player, source,
                ability)) {
            if (!c.isTapped() && (cost.canTapSource || c != source)) {
                valid.add(c);
            }
        }
        return pick("tap", valid, cost.getAbilityAmount(ability));
    }

    private PaymentDecision pick(String kind, Iterable<Card> valid, int k) {
        final List<Card> list = new ArrayList<>();
        valid.forEach(list::add);
        final List<Card> chosen = LoopFinder.chooseSubset("cost " + kind, list, k, player);
        return chosen == null ? null : PaymentDecision.card(new CardCollection(chosen));
    }
}
