package forge.game.staticability;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

public class StaticAbilityCastWithFlash {

    public static boolean anyWithFlashNeedsInfo(final SpellAbility sa, final Card card, final Player activator) {
        final Game game = activator.getGame();
        // AZ BRIDGE PATCH: EnumScope. If no card in either DECK can ever produce a
        // CastWithFlash static, no board state can either -- skip the cards x statics walk.
        if (!forge.azbridge.EnumScope.anyStaticMode(game, StaticAbilityMode.CastWithFlash)) {
            return false;
        }
        // AZ BRIDGE PATCH: EnumScope. If no card in play has a CastWithFlash static at all,
        // no amount of scanning can find one -- skip the whole cards x statics walk.
        if (!forge.azbridge.EnumScope.anyStaticMode(game, StaticAbilityMode.CastWithFlash)) {
            return false;
        }
        final CardCollection allp = new CardCollection(forge.azbridge.EnumScope.staticSources(game)); // AZ BRIDGE PATCH: EnumScope
        allp.add(card);
        for (final Card ca : allp) {
            for (final StaticAbility stAb : forge.azbridge.EnumScope.statics(ca)) {
                if (!stAb.checkConditions(StaticAbilityMode.CastWithFlash)) {
                    continue;
                }
                if (applyWithFlashNeedsInfo(stAb, sa, card, activator)) {
                    return true;
                }
            }
        }
        return false;
    }

    public static boolean anyWithFlash(final SpellAbility sa, final Card card, final Player activator) {
        final Game game = activator.getGame();
        // AZ BRIDGE PATCH: EnumScope. If no card in either DECK can ever produce a
        // CastWithFlash static, no board state can either -- skip the cards x statics walk.
        if (!forge.azbridge.EnumScope.anyStaticMode(game, StaticAbilityMode.CastWithFlash)) {
            return false;
        }
        // AZ BRIDGE PATCH: EnumScope. If no card in play has a CastWithFlash static at all,
        // no amount of scanning can find one -- skip the whole cards x statics walk.
        if (!forge.azbridge.EnumScope.anyStaticMode(game, StaticAbilityMode.CastWithFlash)) {
            return false;
        }
        final CardCollection allp = new CardCollection(forge.azbridge.EnumScope.staticSources(game)); // AZ BRIDGE PATCH: EnumScope
        allp.add(card);
        for (final Card ca : allp) {
            for (final StaticAbility stAb : forge.azbridge.EnumScope.statics(ca)) {
                if (!stAb.checkConditions(StaticAbilityMode.CastWithFlash)) {
                    continue;
                }
                if (applyWithFlashAbility(stAb, sa, card, activator)) {
                    return true;
                }
            }
        }
        return false;
    }

    private static boolean commonParts(final StaticAbility stAb, final SpellAbility sa, final Card card, final Player activator, final boolean skipValidSA) {
        if (!stAb.matchesValidParam("ValidCard", card)) {
            return false;
        }

        if (!skipValidSA) {
            if (!stAb.matchesValidParam("ValidSA", sa)) {
                return false;
            }
        }

        if (!stAb.matchesValidParam("Caster", activator)) {
            return false;
        }
        return true;
    }

    public static boolean applyWithFlashNeedsInfo(final StaticAbility stAb, final SpellAbility sa, final Card card, final Player activator) {
        boolean info = false;
        String validSA = stAb.getParamOrDefault("ValidSA", "");
        if (validSA.contains("IsTargeting") || validSA.contains("XCost")) {
            info = true;
        }
        if (!commonParts(stAb, sa, card, activator, info)) {
            return false;
        }

        return info;
    }

    public static boolean applyWithFlashAbility(final StaticAbility stAb, final SpellAbility sa, final Card card, final Player activator) {
        if (!commonParts(stAb, sa, card, activator, false)) {
            return false;
        }

        return true;
    }
}
