package forge.game.staticability;

// AZ BRIDGE PATCH: static-source scans visit only the cards that carry
// statics (Game.azStaticSourceCarriers); a card with none contributes nothing to a loop over its statics.

import java.util.Collection;
import java.util.Set;

import com.google.common.collect.Sets;

import forge.card.MagicColor;
import forge.card.mana.ManaAtom;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

public class StaticAbilityUnspentMana {

    public static Collection<Byte> getManaToKeep(final Player player) {
        final Game game = player.getGame();
        // EnumScope: if no card that has ever existed in this game carries this static
        // mode, no static ability can match it, so the sweep over every card in every
        // STATIC_ABILITIES_SOURCE_ZONE cannot change the answer. EnumScope.anyStaticMode
        // returns true unless the scan has DECIDED otherwise -- a scan that examined
        // nothing must not be read as a negative.
        if (!forge.azbridge.EnumScope.anyStaticMode(game, StaticAbilityMode.UnspentMana)) {
            return Sets.newHashSet();
        }

        Set<Byte> result = Sets.newHashSet();
        for (final Card ca : game.azStaticSourceCarriers(StaticAbilityMode.UnspentMana)) {
            for (final StaticAbility stAb : ca.getStaticAbilities()) {
                if (!stAb.checkConditions(StaticAbilityMode.UnspentMana)) {
                    continue;
                }
                applyUnspentManaAbility(stAb, player, result);
            }
        }
        return result;
    }

    public static boolean hasManaBurn(final Player player) {
        final Game game = player.getGame();
        // EnumScope: if no card that has ever existed in this game carries this static
        // mode, no static ability can match it, so the sweep over every card in every
        // STATIC_ABILITIES_SOURCE_ZONE cannot change the answer. EnumScope.anyStaticMode
        // returns true unless the scan has DECIDED otherwise -- a scan that examined
        // nothing must not be read as a negative.
        if (!forge.azbridge.EnumScope.anyStaticMode(game, StaticAbilityMode.ManaBurn)) {
            return false;
        }

        for (final Card ca : game.azStaticSourceCarriers(StaticAbilityMode.ManaBurn)) {
            for (final StaticAbility stAb : ca.getStaticAbilities()) {
                if (!stAb.checkConditions(StaticAbilityMode.ManaBurn)) {
                    continue;
                }
                if (!stAb.matchesValidParam("ValidPlayer", player)) {
                    return false;
                }
                return true;
            }
        }
        return false;
    }

    private static void applyUnspentManaAbility(final StaticAbility stAb, final Player player, Set<Byte> result) {
        if (!stAb.matchesValidParam("ValidPlayer", player)) {
            return;
        }
        if (!stAb.hasParam("ManaType")) {
            for (byte b : ManaAtom.MANATYPES) {
                result.add(b);
            }
        } else {
            result.add(MagicColor.fromName(stAb.getParam("ManaType")));
        }
    }
}
