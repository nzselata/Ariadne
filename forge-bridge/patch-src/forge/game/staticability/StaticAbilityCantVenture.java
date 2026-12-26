package forge.game.staticability;

// AZ BRIDGE PATCH: static-source scans visit only the cards that carry
// statics (Game.azStaticSourceCarriers); a card with none contributes nothing to a loop over its statics.

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

public class StaticAbilityCantVenture {

    static public boolean cantVenture(Player player) {
        final Game game = player.getGame();
        for (final Card ca : game.azStaticSourceCarriers(StaticAbilityMode.CantVenture)) {
            for (final StaticAbility stAb : ca.getStaticAbilities()) {
                if (!stAb.checkConditions(StaticAbilityMode.CantVenture)) {
                    continue;
                }
                if (applyCantVentureAbility(stAb, player)) {
                    return true;
                }
            }
        }
        return false;
    }

    static public boolean applyCantVentureAbility(StaticAbility stAb, Player player) {
        if (!stAb.matchesValidParam("ValidPlayer", player)) {
            return false;
        }
        return true;
    }
}
