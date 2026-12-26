/*
 * Forge: Play Magic: the Gathering.
 * Copyright (C) 2011  Forge Team
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 * 
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package forge.game.zone;

import com.google.common.collect.Iterables;
import forge.game.card.Card;
import forge.game.card.CardLists;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.util.Lang;

import java.util.function.Predicate;

/**
 * <p>
 * DefaultPlayerZone class.
 * </p>
 * 
 * @author Forge
 * @version $Id$
 */
public class PlayerZone extends Zone {
    private static final long serialVersionUID = -5687652485777639176L;

    // the this is not the owner of the card
    private static Predicate<Card> alienCardsActivationFilter(final Player who) {
        return c -> !c.mayPlay(who).isEmpty() || c.mayPlayerLook(who);
    }

    private final class OwnCardsActivationFilter implements Predicate<Card> {
        @Override
        public boolean test(final Card c) {
            if (c.mayPlayerLook(c.getController())) {
                return true;
            }

            if (!c.mayPlay(c.getController()).isEmpty()) {
                return true;
            }

            // Keywords like Flashback/Escape create alternative SAs at play time,
            // not stored on the card or in the mayPlay map. Check directly.
            if (PlayerZone.this.is(ZoneType.Graveyard) && (c.hasKeyword(Keyword.FLASHBACK)
                    || c.hasKeyword(Keyword.RETRACE) || c.hasKeyword(Keyword.JUMP_START)
                    || c.hasKeyword(Keyword.ESCAPE) || c.hasKeyword(Keyword.DISTURB))) {
                return true;
            }
            if (PlayerZone.this.is(ZoneType.Exile) && (c.isForetold() || c.isOnAdventure())) {
                return true;
            }

            for (final SpellAbility sa : c.getSpellAbilities()) {
                if (PlayerZone.this.is(sa.getRestrictions().getZone())) {
                    return true;
                }
            }
            return false;
        }
    }

    private final Player player;

    public static final boolean AZ_CAST_INDEX_AUDIT = forge.azbridge.AzFlags.on("castindexaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_CI_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_CI_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    private void azCastAudit(final java.util.List<Card> indexed, final java.util.List<Card> stock) {
        AZ_CI_AUDITED.incrementAndGet();
        boolean same = indexed.size() == stock.size();
        for (int i = 0; same && i < indexed.size(); i++) {
            same = indexed.get(i) == stock.get(i);
        }
        if (!same && AZ_CI_MISMATCH.incrementAndGet() <= 10) {
            System.out.println("[castindex] MISMATCH " + this + " indexed " + indexed + " stock " + stock);
            for (final Card c : stock) {
                System.out.println("[castindex]   " + forge.azbridge.ZoneCarriers.explain(c));
            }
            System.out.flush();
        }
    }

    public static String azCastIndexStats() {
        return String.format("castindex%s", AZ_CAST_INDEX_AUDIT
                ? String.format(" | CAST INDEX AUDIT: %,d compared, %,d mismatches", AZ_CI_AUDITED.get(), AZ_CI_MISMATCH.get()) : "");
    }

    public PlayerZone(final ZoneType zone, final Player inPlayer) {
        super(zone, inPlayer.getGame());
        player = inPlayer;
    }

    @Override
    protected void onChanged() {
        if (getZoneType() == ZoneType.Hand && player.getController().isOrderedZone()) {
            sort();
        }
        // ---- AZ BRIDGE PATCH ----
        // While a copy is being assembled the view update is held: it rebuilds the whole zone's view per card added,
        // quadratic in the zone. The game updates each changed zone once when the hold ends; nothing reads a view
        // mid-copy. The sort above is not a view update (it reorders the hand) and always runs.
        if (game.azHoldView(this)) {
            return;
        }
        // LazyLibrary: a library slot being built is not a change anyone watches (the eager copy's adds happened
        // under the copy's view hold); updating the view here would read the half-built zone back.
        if (azBuildingOne()) {
            return;
        }
        // headless: the view has no reader
        if (forge.azbridge.HeadlessView.NO_ZONE_VIEW) {
            return;
        }
        // ---- END AZ BRIDGE PATCH ----
        player.updateZoneForView(this);
    }

    public final Player getPlayer() {
        return player;
    }

    @Override
    public final String toString() {
        return Lang.getInstance().getPossessedObject(player.toString(), zoneType.toString());
    }

    public Iterable<Card> getCardsPlayerCanActivate(Player who) {
        // ---- AZ BRIDGE PATCH: LazyLibrary ----
        // Only a library's top card is looked at below; an unbuilt library builds just that card.
        Iterable<Card> cl;
        if (is(ZoneType.Library) && azPending()) {
            final Card azTop = azTopCard();
            cl = azTop == null ? java.util.List.of() : java.util.List.of(azTop);
        } else {
            cl = getCards(false);
        }
        // ---- END AZ BRIDGE PATCH ----
        boolean checkingForOwner = who == player;

        if (checkingForOwner && (is(ZoneType.Battlefield) || is(ZoneType.Hand))) {
            return cl;
        }

        // ---- AZ BRIDGE PATCH ----
        // The filter ran over every card of the zone on every call. Only the zone's CASTABLE carriers can pass it
        // (forge.azbridge.ZoneCarriers.castable), so it runs over those, and the result keeps the zone's order: zero or
        // one carrier needs no order, two or more are put back in zone order by one pass over the zone.
        if (is(ZoneType.Graveyard) || is(ZoneType.Exile) || is(ZoneType.Command) || is(ZoneType.Sideboard)) {
            final java.util.List<Card> cs = forge.game.Game.azCarriersIn(this, forge.azbridge.ZoneCarriers.CASTABLE);
            final Predicate<Card> pred = checkingForOwner ? new OwnCardsActivationFilter() : alienCardsActivationFilter(who);
            final forge.game.card.CardCollection out = new forge.game.card.CardCollection();
            if (cs.size() == 1) {
                if (pred.test(cs.get(0))) {
                    out.add(cs.get(0));
                }
            } else if (cs.size() > 1) {
                final java.util.Set<Card> in = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                in.addAll(cs);
                for (final Card c : cl) {
                    if (in.contains(c) && pred.test(c)) {
                        out.add(c);
                    }
                }
            }
            if (AZ_CAST_INDEX_AUDIT) {
                azCastAudit(out, CardLists.filter(cl, checkingForOwner ? new OwnCardsActivationFilter() : alienCardsActivationFilter(who)));
            }
            return out;
        }
        // ---- END AZ BRIDGE PATCH ----

        // Only check the top card of the library
        if (is(ZoneType.Library)) {
            cl = Iterables.limit(cl, 1);
        }

        final Predicate<Card> filterPredicate = checkingForOwner ? new OwnCardsActivationFilter() : alienCardsActivationFilter(who);
        return CardLists.filter(cl, filterPredicate);
    }
}
