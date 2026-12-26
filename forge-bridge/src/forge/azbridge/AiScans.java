package forge.azbridge;

import forge.game.Game;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.List;

/**
 * Forge AI's combat predictions walk every card of the battlefield (and command zone) for its triggers, its
 * continuous statics or its activated pump abilities. Only the cards carrying those can contribute (ZoneCarriers
 * TRIGGERS / STATICS / PUMPS), so the walks read those, player by player, phased-out battlefield cards left out as
 * Player.getCardsIn leaves them. The callers sum bonuses or stop at a first match, and their one side effect (an
 * ability's activating player set to its own controller) ends the same in any order, so the carriers' order serves.
 */
public final class AiScans {
    private AiScans() {
    }

    /** A card with an activated Pump ability in any state (what canGainKeyword looks for). */
    static boolean pumpCarrier(Card c) {
        for (SpellAbility sa : c.getAllSpellAbilities()) {
            if (sa.isActivatedAbility() && sa.getApi() == ApiType.Pump) {
                return true;
            }
        }
        return false;
    }

    /** {@code p}'s cards in {@code zt} carrying {@code kind} (phased-out battlefield cards left out, as p.getCardsIn does). */
    public static List<Card> carriers(Player p, ZoneType zt, int kind) {
        final Zone z = p.getZone(zt);
        if (z == null) {
            return List.of();
        }
        final List<Card> cs = Game.azCarriersIn(z, kind);
        if (zt != ZoneType.Battlefield || cs.isEmpty()) {
            return cs;
        }
        List<Card> out = null;
        for (int i = 0; i < cs.size(); i++) {
            if (cs.get(i).isPhasedOut()) {
                if (out == null) {
                    out = new ArrayList<>(cs.subList(0, i));
                }
            } else if (out != null) {
                out.add(cs.get(i));
            }
        }
        return out == null ? cs : out;
    }

    /** game.getCardsIn(zt)'s cards carrying {@code kind}, in its order (player by player). */
    public static List<Card> carriers(Game g, ZoneType zt, int kind) {
        final List<Card> out = new ArrayList<>();
        for (final Player p : g.getPlayers()) {
            out.addAll(carriers(p, zt, kind));
        }
        return out;
    }
}
