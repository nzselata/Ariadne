package forge.azbridge;

import forge.game.card.Card;
import forge.game.card.CardCollection;

import org.apache.commons.lang3.tuple.ImmutablePair;

import java.util.ArrayList;
import java.util.List;

/**
 * Shared scry/surveil loop: asks top-or-bottom for each revealed card via
 * {@link ExternalChoiceWaiter} (one decision per card), then asks the ORDER of the kept pile.
 * {@code arrangeForTopBottom} is called from ExternalController for both scry and surveil, which
 * differ in where the rejected cards go (bottom of library vs graveyard).
 *
 * <p><b>Return convention (do not "tidy" this):</b> Forge expects
 * {@code ImmutablePair.of(toTop, toRejected)} -- LEFT is the pile that goes on TOP. GameAction
 * (scry) and Player.surveil both read {@code getLeft()} as toTop and {@code getRight()} as
 * toBottom/toGraveyard, and Forge's own PlayerControllerAi returns {@code of(toTop, toBottom)}.
 * This helper previously returned {@code of(bottom, top)}, so every scry/surveil decision the agent
 * made was applied BACKWARDS -- cards chosen for the top went to the bottom and vice versa.
 *
 * <p><b>Order convention:</b> the toTop collection is TOP-FIRST. Both callers do
 * {@code Collections.reverse(toTop)} and then move each card to the top in turn, so element 0 ends
 * up as the topmost card. Scry and surveil both let the player put the kept cards back "in any
 * order" (see the Crystal Ball oracle text), so for 2+ kept cards that order is a real decision;
 * this helper used to {@code CardLists.shuffle} it away.
 */
final class ExternalScryHelper {
    private ExternalScryHelper() {}

    /**
     * @param beforeAsk notified with each card just before its decision is raised, so the caller
     *     can tell a Forge-AI seat WHICH card is being asked about. Without it the seat cannot
     *     answer and falls through to autoPickMoveId, which takes option 1 -- "top" -- every time
     *     (a corpus in which scry never bottoms anything).
     */
    static ImmutablePair<CardCollection, CardCollection> arrangeForTopBottom(
            ExternalChoiceWaiter waiter,
            CardCollection cards,
            String decisionType,
            java.util.function.Consumer<Card> beforeAsk
    ) {
        CardCollection rejected = new CardCollection();
        CardCollection top = new CardCollection();
        if (cards == null || cards.isEmpty()) {
            return ImmutablePair.of(top, rejected);
        }
        boolean surveil = "surveil".equals(decisionType);
        String rejectLabel = surveil ? "graveyard" : "bottom of library";
        String rejectType = surveil ? "surveil_grave" : "scry_bottom";

        for (Card card : cards) {
            List<ExternalDecisionOption> moveOptions = List.of(
                    new ExternalDecisionOption(1, "top of library", "scry_top", card.getId(), card.getName(), false),
                    new ExternalDecisionOption(2, rejectLabel, rejectType, card.getId(), card.getName(), false)
            );
            String prompt = "Put " + ExternalDecisionSupport.describeCard(card) + " on top or "
                    + rejectLabel + "?";
            if (beforeAsk != null) {
                beforeAsk.accept(card);
            }
            int moveId = waiter.wait(decisionType, prompt, moveOptions);
            if (moveId == 1) {
                top.add(card);
            } else {
                rejected.add(card);
            }
        }
        orderTopPile(waiter, top, decisionType);
        return ImmutablePair.of(top, rejected);
    }

    /**
     * Ask which kept card goes topmost, then next, ... Rewrites {@code top} in place, top-first.
     * No decision is raised for 0 or 1 kept cards (nothing to order), and the final card is implied
     * by the ones already picked, so N cards cost N-1 decisions.
     */
    private static void orderTopPile(ExternalChoiceWaiter waiter, CardCollection top, String decisionType) {
        if (top.size() < 2) {
            return;
        }
        String orderType = decisionType + "_order";
        List<Card> remaining = new ArrayList<>(top);
        List<Card> ordered = new ArrayList<>(remaining.size());
        while (remaining.size() > 1) {
            List<ExternalDecisionOption> moveOptions = new ArrayList<>(remaining.size());
            for (int i = 0; i < remaining.size(); i++) {
                Card c = remaining.get(i);
                moveOptions.add(new ExternalDecisionOption(
                        i + 1, ExternalDecisionSupport.describeCard(c), "scry_order",
                        c.getId(), c.getName(), false));
            }
            String prompt = "Which card goes on top? (" + (ordered.size() + 1) + " of " + top.size() + ")";
            int moveId = waiter.wait(orderType, prompt, moveOptions);
            int idx = moveId - 1;
            if (idx < 0 || idx >= remaining.size()) {
                break;   // aborted/out-of-range: keep whatever order the rest already have
            }
            ordered.add(remaining.remove(idx));
        }
        ordered.addAll(remaining);
        top.clear();
        top.addAll(ordered);
    }
}
