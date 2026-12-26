package forge.azbridge;

import forge.game.Game;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.cost.Cost;
import forge.game.zone.ZoneType;
import forge.card.mana.ManaCost;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Shared helpers for producing human-readable card/spell/entity descriptions and filtering a
 * spell's legal target candidates, used to build {@link ExternalDecisionOption}s. Factored out of
 * ExternalController because targeting, mode choice, discard, and other generic entity choices
 * all need the same describe-plus-filter-plus-build-option logic.
 */
final class ExternalDecisionSupport {
    private ExternalDecisionSupport() {}

    static ExternalDecisionOption cardOption(int moveId, Card card, String optionType) {
        return new ExternalDecisionOption(moveId, describeCard(card), optionType, card.getId(), card.getName(), false);
    }

    static ExternalDecisionOption cardOption(int moveId, Card card, String optionType, Player decider) {
        boolean owned = decider != null && decider.equals(card.getController());
        return new ExternalDecisionOption(moveId, describeCard(card), optionType, card.getId(), -1,
                card.getName(), false, false, owned, false, true);
    }

    static ExternalDecisionOption entityOption(int moveId, GameEntity ge, String optionType) {
        String cardName = ge instanceof Card card ? card.getName() : "";
        return new ExternalDecisionOption(moveId, describeEntity(ge), optionType, ge.getId(), cardName, false);
    }

    static ExternalDecisionOption entityOption(int moveId, GameEntity ge, String optionType, Player decider) {
        String cardName = ge instanceof Card card ? card.getName() : "";
        boolean isPlayer = ge instanceof Player;
        boolean owned;
        if (ge instanceof Player p) {
            owned = p.equals(decider);
        } else if (ge instanceof Card c) {
            owned = decider != null && decider.equals(c.getController());
        } else {
            owned = true;
        }
        return new ExternalDecisionOption(moveId, describeEntity(ge), optionType, ge.getId(), -1,
                cardName, false, isPlayer, owned, false, true);
    }





    static String describeCard(Card card) {
        StringBuilder sb = new StringBuilder(card.getName());
        if (card.isCreature()) {
            sb.append(' ').append(card.getNetPower()).append('/').append(card.getNetToughness());
        }
        if (card.isTapped()) {
            sb.append(" (tapped)");
        }
        return sb.toString();
    }

    static String describeEntity(GameEntity ge) {
        if (ge instanceof Card card) {
            return describeCard(card);
        }
        if (ge instanceof Player player) {
            return "Player " + player.getName() + " (" + player.getLife() + " life)";
        }
        return ge.getName();
    }

    static String describeSpell(SpellAbility sa) {
        StringBuilder sb = new StringBuilder();
        if (sa.getHostCard() != null) {
            sb.append(sa.getHostCard().getName());
        } else {
            sb.append(sa);
        }
        if (sa.isLandAbility()) {
            sb.append(" (play land)");
        } else {
            String manaLabel = formatManaCost(sa);
            if (!manaLabel.isEmpty()) {
                sb.append(" [").append(manaLabel).append(']');
            }
        }
        return sb.toString();
    }

    static String formatManaCost(SpellAbility sa) {
        Cost cost = sa.getPayCosts();
        if (cost != null) {
            ManaCost mana = cost.getTotalMana();
            if (mana != null && !mana.isZero()) {
                return String.valueOf(mana);
            }
        }
        if (sa.getHostCard() != null) {
            ManaCost cardMana = sa.getHostCard().getManaCost();
            if (cardMana != null && !cardMana.isZero()) {
                return String.valueOf(cardMana);
            }
        }
        return "";
    }

    /**
     * The target candidates as they stood BEFORE any target was chosen.
     *
     * {@link #filterTargetCandidates} drops entities already in {@code sa.getTargets()} when the
     * restriction demands unique targets -- correct while a pick loop is running, wrong for
     * reconstructing that loop afterwards. Forge's AI commits every target inside
     * chooseSpellAbilityToPlay, so the only moment we can read what it declared is after the fact,
     * and computing the legal set then would omit exactly the targets it picked: a training row
     * whose option list does not contain the chosen option. That is the mirror image of the combat
     * `attacking` leak -- there the answer sat inside the input, here it would be missing from it.
     */
    static List<GameEntity> targetCandidatesBeforeChoosing(SpellAbility sa, TargetRestrictions tr) {
        List<GameEntity> filtered = new ArrayList<>();
        for (GameEntity ge : tr.getAllCandidates(sa, false)) {
            if (ge != null && sa.canTarget(ge)) {
                filtered.add(ge);
            }
        }
        addStackSpells(sa, tr, filtered, null);
        return filtered;
    }

    /**
     * *** A PERMANENT SPELL ON THE STACK IS A TARGET OF "COUNTER TARGET SPELL". *** Forge lists a stack-targeting
     * spell's candidates as the CARDS in the stack zone and tests each with canTarget(card), whose TargetType$ Spell
     * check is Card.isValid("Spell") -- true only for an instant or sorcery card. So a creature, planeswalker,
     * enchantment or artifact spell never appeared as a candidate, and a counterspell could only ever be aimed at
     * instants and sorceries. Forge's own AI tests the SPELL (canTargetSpellAbility, which still applies ValidTgts to
     * its card: Negate's nonCreature, Disdainful Stroke's cmcGE4), and so does this: every spell on the stack it accepts
     * is offered by its card, which azOnStack turns back into the spell when the target is applied.
     */
    static void addStackSpells(SpellAbility sa, TargetRestrictions tr, List<GameEntity> out, Set<Integer> exclude) {
        if (tr.getZone() == null || !tr.getZone().contains(ZoneType.Stack)
                || sa.getHostCard() == null || sa.getHostCard().getGame() == null) {
            return;
        }
        for (forge.game.spellability.SpellAbilityStackInstance si : sa.getHostCard().getGame().getStack()) {
            final SpellAbility t = si.getSpellAbility();
            final Card host = t == null ? null : t.getHostCard();
            if (host == null || t == sa || host.equals(sa.getHostCard()) || out.contains(host)
                    || (exclude != null && exclude.contains(host.getId())) || !host.isInZone(ZoneType.Stack)) {
                continue;
            }
            if (sa.canTargetSpellAbility(t)) {
                out.add(host);
                STACK_SPELLS_ADDED.incrementAndGet();
            }
        }
    }

    static final java.util.concurrent.atomic.AtomicLong STACK_SPELLS_ADDED = new java.util.concurrent.atomic.AtomicLong();

    static List<GameEntity> filterTargetCandidates(SpellAbility sa, TargetRestrictions tr) {
        List<GameEntity> all = tr.getAllCandidates(sa, false);
        List<GameEntity> filtered = new ArrayList<>();
        Set<Integer> already = new HashSet<>();
        for (GameObject go : sa.getTargets()) {
            if (go instanceof GameEntity ge) {
                already.add(ge.getId());
            }
        }
        for (GameEntity ge : all) {
            if (ge == null || !sa.canTarget(ge)) {
                continue;
            }
            if (tr.isUniqueTargets() && already.contains(ge.getId())) {
                continue;
            }
            filtered.add(ge);
        }
        addStackSpells(sa, tr, filtered, tr.isUniqueTargets() ? already : null);
        return filtered;
    }

    static GameEntity pickBestTarget(List<GameEntity> candidates, Player chooser, SpellAbility sa) {
        if (candidates == null || candidates.isEmpty()) {
            return null;
        }
        GameEntity bestCreature = null;
        int bestToughness = Integer.MAX_VALUE;
        GameEntity opponentPlayer = null;
        GameEntity fallback = null;
        for (GameEntity ge : candidates) {
            if (ge == null) {
                continue;
            }
            if (sa != null && !sa.canTarget(ge)) {
                continue;
            }
            fallback = ge;
            if (ge instanceof Player player) {
                if (chooser != null && player.isOpponentOf(chooser)) {
                    opponentPlayer = player;
                }
                continue;
            }
            if (ge instanceof Card card && card.isCreature()) {
                Player controller = card.getController();
                if (chooser != null && controller != null && controller.isOpponentOf(chooser)) {
                    int toughness = card.getNetToughness();
                    if (toughness < bestToughness) {
                        bestToughness = toughness;
                        bestCreature = card;
                    }
                }
            }
        }
        if (bestCreature != null) {
            return bestCreature;
        }
        if (opponentPlayer != null) {
            return opponentPlayer;
        }
        return fallback;
    }
}
