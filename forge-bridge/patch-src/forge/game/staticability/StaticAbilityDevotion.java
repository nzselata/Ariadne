package forge.game.staticability;

// AZ BRIDGE PATCH: static-source scans visit only the cards that carry
// statics (Game.azStaticSourceCarriers); a card with none contributes nothing to a loop over its statics.

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

public class StaticAbilityDevotion {

    public static int getDevotionMod(final Player player) {
        int i = 0;
        final Game game = player.getGame();
        // EnumScope: if no card that has ever existed in this game carries this static
        // mode, no static ability can match it, so the sweep over every card in every
        // STATIC_ABILITIES_SOURCE_ZONE cannot change the answer. EnumScope.anyStaticMode
        // returns true unless the scan has DECIDED otherwise -- a scan that examined
        // nothing must not be read as a negative.
        if (!forge.azbridge.EnumScope.anyStaticMode(game, StaticAbilityMode.Devotion)) {
            return i;
        }

        for (final Card ca : game.azStaticSourceCarriers(StaticAbilityMode.Devotion)) {
            for (final StaticAbility stAb : ca.getStaticAbilities()) {
                if (!stAb.checkConditions(StaticAbilityMode.Devotion)) {
                    continue;
                }
                if (!stAb.matchesValidParam("ValidPlayer", player)) {
                    continue;
                }
                int t = Integer.parseInt(stAb.getParamOrDefault("Value", "1"));
                i += t;
            }
        }
        return i;
    }
}
