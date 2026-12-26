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

import java.util.*;
import java.util.function.Predicate;

import com.google.common.collect.ListMultimap;
import com.google.common.collect.Lists;
import com.google.common.collect.Maps;
import com.google.common.collect.MultimapBuilder;

import forge.card.CardStateName;
import forge.game.Game;
import forge.game.GameType;
import forge.game.card.*;
import forge.game.event.EventValueChangeType;
import forge.game.event.GameEventZone;
import forge.game.player.Player;
import forge.game.player.PlayerView;
import forge.util.MyRandom;

/**
 * <p>
 * DefaultPlayerZone class.
 * </p>
 *
 * @author Forge
 * @version $Id: PlayerZone.java 17582 2012-10-19 22:39:09Z Max mtg $
 */
public class Zone implements java.io.Serializable, Iterable<Card> {
    // AZ BRIDGE PATCH: which cards here carry a trigger, replacement effect or static, maintained at
    // each mutation below (forge.azbridge.ZoneCarriers)
    public Object azCarr;
    private static final long serialVersionUID = -5687652485777639176L;

    private final CardCollection cardList = new CardCollection();
    /**
     * The zone views' change counter: bumped by every change to this zone's cards or their order (each site also tells RepIndex), and by a
     * card here phasing in or out. A view of the zone memoised against it is current exactly while it is unchanged.
     */
    public int azMod;
    /**
     * HiddenZoneGate's: the highest card id ever put into this zone (added, set, or a deferred slot). Ids only grow, and a
     * card enters a zone only through these paths, so no card here has a higher id; one that left keeps the bound high,
     * which only sends a reader to its stock scan.
     */
    public int azMaxId = Integer.MIN_VALUE;

    /** The game this zone belongs to (forge.azbridge.ZoneCarriers marks its replacement-type mask dirty). */
    public final Game azGame() {
        return game;
    }
    protected final ZoneType zoneType;
    protected final Game game;

    protected final transient ListMultimap<ZoneType, Card> cardsAddedThisTurn = MultimapBuilder.enumKeys(ZoneType.class).arrayListValues().build();
    protected final transient ListMultimap<ZoneType, Card> cardsAddedLastTurn = MultimapBuilder.enumKeys(ZoneType.class).arrayListValues().build();
    protected final transient Map<Card, ZoneType> enteredFromThisTurn = Maps.newHashMap();

    // might support different order via preference later
    private static final Comparator<Card> COMPARATOR = Comparator.comparingInt((Card c) -> c.getCMC())
            .thenComparing(c -> c.getColor().getOrderWeight())
            .thenComparing(Comparator.comparing(Card::getName))
            .thenComparing(Card::hasPerpetual);

    protected void sort() {
        azRealize();
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);   // walk order
        azMod++;   // the zone views' change counter
        forge.azbridge.BfLog.reordered(this, cardList);
        cardList.sort(COMPARATOR);
        if (zoneType != ZoneType.Battlefield && azKeepsPos()) {
            azRenumber();   // a reordered hand's keys follow its new order
        }
    }

    public Zone(final ZoneType zone0, Game game0) {
        zoneType = zone0;
        game = game0;
    }

    protected void onChanged() {
    }

    // ---- AZ BRIDGE PATCH: a deferred card list (LazyLibrary) ------------------------------------
    // A game copy may leave a library unbuilt. Its cards are then SLOTS in zone order, each either a
    // built copy (a card of this game) or the SOURCE card it will be built from (a card of the game
    // the copy was made from, with the same id and name). cardList stays empty until every slot is
    // built, then holds them all in slot order.
    //
    //   size(), isEmpty()  answer from the slots;
    //   shuffle()          permutes the slots with the draws a built list would take (Collections.shuffle
    //                      draws depend only on the size), whatever is built;
    //   azBuildSlot(i)     builds one slot in place (for callers that need one card: the top, or a card
    //                      whose traits a sweep must read);
    //   everything else    builds every remaining slot first, in slot order.
    //
    // A copy's cards come out in the order and state the eager copy would have given them: the builder
    // stamps each with the copy's turn at copy time, and cards consume no game counters when built. No
    // caller can see a missing card: the only readers of an unbuilt slot are the ones above, which want
    // ids and names, which a source card carries.
    //
    // onChanged() must not run while slots are unbuilt: PlayerZone's reads the cards for the player view.
    private List<Card> azSlots;
    /** The source cards of the unbuilt slots (identity), kept as slots build: "is this card unbuilt here" is a lookup. */
    private java.util.Set<Card> azUnbuiltSrc;
    /** The same sources by id, with how many unbuilt slots hold that id. */
    private java.util.HashMap<Integer, Integer> azUnbuiltIds;
    private java.util.function.Consumer<List<Card>> azBuild;
    private int azUnbuilt;
    // true while the builder adds one card: that add() must not build the rest
    private boolean azBuildingOne;

    /** Leaves this (empty) zone unbuilt: {@code build} is given one source card at a time and must add its copy here. */
    public final void azDefer(final List<Card> sources, final java.util.function.Consumer<List<Card>> build) {
        if (!cardList.isEmpty() || azBuild != null) {
            throw new IllegalStateException("azDefer: " + zoneType + " already holds cards");
        }
        azSlots = new ArrayList<>(sources);
        azUnbuiltSrc = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        azUnbuiltIds = new java.util.HashMap<>();
        for (final Card c : sources) {
            azMaxId = Math.max(azMaxId, c.getId());   // HiddenZoneGate's highest id
            if (azIsSource(c)) {
                azUnbuiltSrc.add(c);
                azUnbuiltIds.merge(c.getId(), 1, Integer::sum);
            }
        }
        azUnbuilt = azSlots.size();
        azMod++;   // the zone views' change counter
        azBuild = build;
        if (azUnbuilt == 0) {
            azFinish();
        }
    }

    /**
     * the copy's library slots read its original's library directly, nothing copied. One game runs at a
     * time, so the original does not change while its copy is in use; *** EVERY READ OF AN UNBUILT SLOT CHECKS IT ***
     * (the original's change counter at copy time) and a change fails the run, so a violation can never yield a wrong
     * card. A built slot is kept in an overlay (slot -> card); a shuffle or rewrite writes the overlay whole.
     */
    private Zone azShareZone;
    private java.util.Set<Integer> azShareBuilt;
    public static final java.util.concurrent.atomic.AtomicLong AZ_SHARED_LIBS = new java.util.concurrent.atomic.AtomicLong();

    private static final class SharedSlots extends java.util.AbstractList<Card> implements java.util.RandomAccess {
        private final Zone src;
        private final long mod;
        private final int n;
        private final java.util.HashMap<Integer, Card> overlay = new java.util.HashMap<>();

        SharedSlots(final Zone src) {
            this.src = src;
            this.mod = src.azMod;
            this.n = src.cardList.size();
        }

        @Override
        public Card get(final int i) {
            final Card o = overlay.get(i);
            if (o != null) {
                return o;
            }
            if (src.azMod != mod) {
                throw new IllegalStateException("-Daz.libshare: " + src + " changed while a copy reads it (slot " + i + ")");
            }
            return src.cardList.get(i);
        }

        @Override
        public Card set(final int i, final Card c) {
            final Card was = get(i);
            overlay.put(i, c);
            return was;
        }

        @Override
        public int size() {
            return n;
        }
    }

    /** As azDefer, the slots read from {@code src} (a built library of the game this one copies) without copying it. */
    public final void azDeferShared(final Zone src, final java.util.function.Consumer<List<Card>> build) {
        if (!cardList.isEmpty() || azBuild != null || src.azBuild != null) {
            throw new IllegalStateException("azDeferShared: " + zoneType + " already holds cards, or its source is unbuilt");
        }
        azSlots = new SharedSlots(src);
        azShareZone = src;
        azShareBuilt = new java.util.HashSet<>();
        azUnbuiltSrc = null;
        azUnbuiltIds = null;
        azMaxId = Math.max(azMaxId, src.azMaxId);   // HiddenZoneGate's highest id
        azUnbuilt = azSlots.size();
        azMod++;   // the zone views' change counter
        azBuild = build;
        AZ_SHARED_LIBS.incrementAndGet();
        if (azUnbuilt == 0) {
            azFinish();
        }
    }

    public final boolean azPending() {
        return azBuild != null;
    }

    /** Whether {@code c} (a card of the game this one was copied from) still sits unbuilt in a slot here. */
    public final boolean azUnbuiltSource(final Card c) {
        if (azBuild != null && azShareZone != null) {
            // a source card of the shared original, in its library, whose id no slot here has built
            return c != null && c.getZone() == azShareZone && !azShareBuilt.contains(c.getId());
        }
        return azBuild != null && azUnbuiltSrc.contains(c);
    }

    private boolean azIsSource(final Card c) {
        return c.getGame() != game;
    }

    /** Whether an unbuilt slot will hold the copy of the card with this id (copies keep their ids). */
    public final boolean azHasSourceId(final int id) {
        if (azBuild == null) {
            return false;
        }
        if (azShareZone != null) {
            // the original's library's id table, less the ids built here
            return !azShareBuilt.contains(id) && forge.azbridge.ZoneCarriers.byId(azShareZone, id,
                    () -> azShareZone.cardList) != null;
        }
        if (azUnbuiltIds != null) {
            return azUnbuiltIds.containsKey(id);   // kept as slots build: no walk of the slots
        }
        for (final Card c : azSlots) {
            if (c.getId() == id && azIsSource(c)) {
                return true;
            }
        }
        return false;
    }

    /** For readers of ids and names only: the slots in zone order (top first). Null once built. */
    public final List<Card> azIdsAndNames() {
        return azBuild == null ? null : new ArrayList<>(azSlots);
    }

    /** The source card in slot i, or null if the slot is built (or the zone is). */
    public final Card azSourceAt(final int i) {
        if (azBuild == null) {
            return null;
        }
        final Card c = azSlots.get(i);
        return azIsSource(c) ? c : null;
    }

    /** The built cards, in zone order, without building more. */
    public final CardCollectionView azBuiltCards() {
        if (azBuild == null) {
            return cardList;
        }
        final CardCollection out = new CardCollection();
        for (final Card c : azSlots) {
            if (!azIsSource(c)) {
                out.add(c);
            }
        }
        return out;
    }

    /** Builds slot i in place, if it is unbuilt. */
    public final void azBuildSlot(final int i) {
        // not re-entrant: whatever the builder's own work asks of this zone meanwhile sees the slots as they are
        if (azBuild == null || azBuildingOne) {
            return;
        }
        final Card src = azSlots.get(i);
        if (!azIsSource(src)) {
            return;
        }
        azBuildingOne = true;
        final int[] azB = forge.azbridge.Deltas.BUILDING.get();   // a slot built is the copy's assembly
        azB[0]++;
        try {
            azBuild.accept(List.of(src));
        } finally {
            azB[0]--;
            azBuildingOne = false;
        }
        // the builder added the copy here, the only card cardList holds while slots are unbuilt
        if (cardList.size() != 1) {
            throw new IllegalStateException("azBuildSlot: the builder left " + cardList.size() + " cards");
        }
        final Card built = cardList.get(0);
        cardList.clear();
        azSlots.set(i, built);
        forge.azbridge.Deltas.arrival(built);   // a built slot is its card's arrival
        if (azShareZone != null) {
            azShareBuilt.add(src.getId());
        } else {
            azUnbuiltSrc.remove(src);
            azUnbuiltIds.merge(src.getId(), -1, (a, b) -> a + b == 0 ? null : a + b);
        }
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);   // a built slot joins the walk
        azMod++;   // the zone views' change counter
        forge.azbridge.ZoneCarriers.built(this, built);
        forge.azbridge.LazyLibrary.builtOne();
        if (--azUnbuilt == 0) {
            azFinish();
        }
    }

    /** The top card, building only it. Null for an empty zone. */
    /** True while one slot's card is being built and added. */
    protected final boolean azBuildingOne() {
        return azBuildingOne;
    }

    /** The top card's id, building nothing (an unbuilt slot holds its source, which has the same id). Null if empty. */
    public final Integer azTopId() {
        if (azBuild == null) {
            return cardList.isEmpty() ? null : cardList.get(0).getId();
        }
        return azSlots.isEmpty() ? null : azSlots.get(0).getId();
    }

    /** the card at position {@code i}, building only that slot of a lazy library; null past the end. */
    public final Card azCardAt(final int i) {
        if (azBuild == null) {
            return i < cardList.size() ? cardList.get(i) : null;
        }
        if (i >= azSlots.size()) {
            return null;
        }
        azBuildSlot(i);
        return azBuild == null ? cardList.get(i) : azSlots.get(i);
    }

    public final Card azTopCard() {
        if (azBuild == null) {
            return cardList.isEmpty() ? null : cardList.get(0);
        }
        if (azSlots.isEmpty()) {
            return null;
        }
        azBuildSlot(0);
        return azBuild == null ? cardList.get(0) : azSlots.get(0);
    }

    private void azFinish() {
        final List<Card> slots = azSlots;
        azBuild = null;
        azSlots = null;
        azUnbuiltSrc = null;
        azUnbuiltIds = null;
        azShareZone = null;
        azShareBuilt = null;
        cardList.addAll(slots);
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);
        azMod++;   // the zone views' change counter
    }

    /** Builds every unbuilt slot, in zone order. Idempotent. */
    public final void azRealize() {
        if (azBuild == null || azBuildingOne) {
            return;
        }
        forge.azbridge.LazyLibrary.realized(this);
        final int n = azSlots.size();
        for (int i = 0; i < n && azBuild != null; i++) {
            azBuildSlot(i);
        }
    }
    // ---- END AZ BRIDGE PATCH ----

    public Player getPlayer() { // generic zones like stack have no player associated
        return null;
    }

    public ZoneView getView() {
        return new ZoneView(PlayerView.get(getPlayer()), zoneType);
    }

    /** A card leaving a battlefield or graveyard is copied first if the last state holds it. */
    private void azViewGuard(final Card c) {
        if (game != null && game.azViewAnchored()
                && (zoneType == ZoneType.Battlefield || zoneType == ZoneType.Graveyard)
                && forge.azbridge.IncStatics.LKI_COPYING.get()[0] == 0 && cardList.contains(c)) {
            game.azViewDeparting(zoneType, c);
        }
    }

    public final void reorder(final Card c, final int index) {
        azLibDelta();
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);   // fires no event, and the replacement sweep walks in zone order
        azMod++;   // the zone views' change counter
        azRealize();
        // one move, logged as the card leaving its place and arriving at the new one
        final boolean azLog = forge.azbridge.BfLog.logs(this);
        final int azFrom = azLog ? cardList.indexOf(c) : -1;
        if (azFrom >= 0) {
            forge.azbridge.BfLog.removed(this, cardList.get(azFrom), azFrom);
            cardList.remove(azFrom);
        } else {
            cardList.remove(c);
        }
        cardList.add(index, c);
        if (azKeepsPos()) {
            azPosAt(index);
        }
        if (azLog) {
            forge.azbridge.BfLog.added(this, c, index);
        }
    }

    // ---- AZ BRIDGE PATCH: each battlefield card's order key, between its neighbours' ----
    // Read by the incremental SBA check to act on several cards in the zone's order without asking the list for each
    // card's index. A key squeezed out of room renumbers the zone (counted; proportional to the zone, rare).
    public static final java.util.concurrent.atomic.AtomicLong AZ_POS_RENUMBERED = new java.util.concurrent.atomic.AtomicLong();

    private void azPosAt(final int i) {
        final Card c = cardList.get(i);
        final boolean hasLo = i > 0, hasHi = i < cardList.size() - 1;
        final double lo = hasLo ? cardList.get(i - 1).azZonePos : 0, hi = hasHi ? cardList.get(i + 1).azZonePos : 0;
        final double p = !hasLo && !hasHi ? 0 : !hasHi ? lo + 1 : !hasLo ? hi - 1 : (lo + hi) / 2;
        if (Double.isNaN(p) || hasLo && hasHi && !(p > lo && p < hi)) {
            azRenumber();
            return;
        }
        c.azZonePos = p;
        if (AZ_POS_DEBUG && c.getName().contains("Soldier")) {
            System.out.println("[zonepos] " + c + " at " + i + " of " + cardList.size() + " key " + p + " zone " + this
                    + " ident " + System.identityHashCode(c) + forge.azbridge.LogTag.where(game));
        }
    }
    private static final boolean AZ_POS_DEBUG = forge.azbridge.AzFlags.on("zoneposdebug");

    /** The order key of a battlefield card, renumbering its zone first when a card reached the list without one. */
    public static double azPosOf(final Card c) {
        if (Double.isNaN(c.azZonePos)) {
            AZ_POS_UNSET.incrementAndGet();
            // the battlefield list that holds it (its zone pointer may name another object): one membership test per player
            Zone z = c.getZone();
            if (z == null || !z.cardList.contains(c)) {
                z = null;
                for (final forge.game.player.Player p : c.getGame().getPlayers()) {
                    final Zone b = p.getZone(ZoneType.Battlefield);
                    if (b != null && b.cardList.contains(c)) {
                        z = b;
                        break;
                    }
                }
            }
            if (z != null) {
                z.azRenumber();
            }
        }
        return c.azZonePos;
    }
    public static final java.util.concurrent.atomic.AtomicLong AZ_POS_UNSET = new java.util.concurrent.atomic.AtomicLong();

    private void azRenumber() {
        AZ_POS_RENUMBERED.incrementAndGet();
        if (zoneType == ZoneType.Battlefield) {
            forge.azbridge.BfLog.renumbered(this);   // keys read before this are not comparable with after
        }
        for (int k = 0; k < cardList.size(); k++) {
            cardList.get(k).azZonePos = k;
        }
        // every card's stored key is stale; the kept layout re-places each from its delta
        for (final Card c : cardList) {
            forge.azbridge.Deltas.emit(c, forge.azbridge.Deltas.POSITION);
        }
    }

    /** Cards the kept layout found with no order key, by zone (MUST be none: every way in sets one). */
    public static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> AZ_POS_MISSING =
            new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * Hand, graveyard and exile keep the battlefield's order key too: the kept encoder layout breaks sort ties by it, as
     * the full walk's stable sort breaks them by list order.
     */
    private boolean azKeepsPos() {
        return zoneType == ZoneType.Battlefield || zoneType == ZoneType.Hand || zoneType == ZoneType.Graveyard
                || zoneType == ZoneType.Exile;
    }

    /** A card's order key in its zone; one never given one (counted, MUST be 0) renumbers its zone first. */
    public static double azPosIn(final Card c) {
        if (Double.isNaN(c.azZonePos)) {
            final Zone z = c.getZone();
            AZ_POS_MISSING.computeIfAbsent(z == null ? "no zone" : z.getZoneType().name(),
                    k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
            if (z != null && z.cardList.contains(c)) {
                z.azRenumber();
            }
        }
        return c.azZonePos;
    }

    public final void add(final Card c) {
        add(c, null);
    }
    public final void add(final Card c, final Integer index) {
        add(c, index, null);
    }
    public void add(final Card c, Integer index, final Card latestState) {
        add(c, index, latestState, false);
    }
    /** Typed deltas: a library's content or order changed (its top may have; a reader compares the tops). */
    private void azLibDelta() {
        if (zoneType == ZoneType.Library && game != null) {
            forge.azbridge.Deltas.emit(game, forge.azbridge.Deltas.LIBRARY_TOP);
        }
    }

    public void add(final Card c, Integer index, final Card latestState, final boolean rollback) {
        forge.azbridge.Deltas.emit(c, forge.azbridge.Deltas.ZONE);
        azLibDelta();
        // only a battlefield change, or a token anywhere (704.5d), is something an SBA check acts on
        if (zoneType == ZoneType.Battlefield || c.isRealToken()) {
            forge.azbridge.Deltas.noteSba(c);
        }
        azRealize();
        if (index != null && cardList.isEmpty() && index > 0) {
            // something went wrong, most likely the method fired when the game was in an unexpected state
            // (e.g. conceding during the mana payment prompt)
            System.out.println("Warning: tried to add a card to zone with a specific non-zero index, but the zone was empty! Canceling Zone#add to avoid a crash.");
            return;
        }

        //ensure commander returns to being first card in command zone
        if (index == null && zoneType == ZoneType.Command && c.isCommander()) {
            index = 0;
            if (game.getRules().hasAppliedVariant(GameType.Oathbreaker) && c.getRules().canBeSignatureSpell()
                    && !cardList.isEmpty() && cardList.get(0).isCommander()) {
                index = 1; //signature spell should return to being second card in command zone if oathbreaker is there too
            }
        }

        if (!rollback) {
            // Immutable cards are usually emblems and effects
            if (!c.isImmutable()) {
                final Zone oldZone = game.getZoneOf(c);
                final ZoneType zt = oldZone == null ? ZoneType.Stack : oldZone.getZoneType();

                // don't go in there if its a control change
                if (zt != zoneType) {
                    c.setTurnInController(getPlayer());
                    c.setTurnInZone(game.getPhaseHandler().getTurn());
                    if (latestState != null) {
                        cardsAddedThisTurn.put(zt, latestState);
                        enteredFromThisTurn.put(latestState, zt);
                    }
                }
            }

            if (zoneType != ZoneType.Battlefield) {
                c.setTapped(false);
            }

            if (zoneType == ZoneType.Graveyard && c.isPermanent() && !c.isToken()) {
                c.getOwner().descend();
            }
        }

        c.setZone(this);
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);
        azMod++;   // the zone views' change counter

        if ((zoneType == ZoneType.Battlefield || !c.isToken() || c.getCurrentStateName() == CardStateName.PreparedSpell) || (zoneType == ZoneType.Stack && c.getCopiedPermanent() != null)) {
            if (index == null) {
                cardList.add(c);
                if (azKeepsPos()) {
                    azPosAt(cardList.size() - 1);
                }
                forge.azbridge.BfLog.added(this, c, cardList.size() - 1);
            } else {
                cardList.add(index, c);
                if (azKeepsPos()) {
                    azPosAt(index);
                }
                forge.azbridge.BfLog.added(this, c, index);
            }
            azMaxId = Math.max(azMaxId, c.getId());   // HiddenZoneGate's highest id
            if (zoneType == ZoneType.Battlefield && game != null && getPlayer() != null
                    && !c.getController().equals(getPlayer())) {
                game.azNoteControl(c);   // the static sweep's candidate sets: put onto a battlefield its controller does not own
            }
            forge.azbridge.ZoneCarriers.added(this, c);
        }
        onChanged();

        game.fireEvent(new GameEventZone(zoneType, getPlayer(), EventValueChangeType.Added, c));
   }

    public final boolean contains(final Card c) {
        azRealize();
        return cardList.contains(c);
    }

    public final boolean contains(final Predicate<Card> condition) {
        azRealize();
        return cardList.anyMatch(condition);
    }

    public void remove(final Card c) {
        forge.azbridge.Deltas.emit(c, forge.azbridge.Deltas.ZONE);
        azLibDelta();
        azViewGuard(c);
        // only a battlefield change, or a token anywhere (704.5d), is something an SBA check acts on
        if (zoneType == ZoneType.Battlefield || c.isRealToken()) {
            forge.azbridge.Deltas.noteSba(c);
        }
        forge.azbridge.LiveGuard.check(game, c);
        azRealize();
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);
        azMod++;   // the zone views' change counter
        // the object removed (the list's own, equal by id) and its index, for the last state's log
        final boolean azLog = forge.azbridge.BfLog.logs(this);
        final int azIdx = azLog ? cardList.indexOf(c) : -1;
        final Card azGone = azIdx >= 0 ? cardList.get(azIdx) : null;
        if (azLog ? azIdx >= 0 && cardList.remove(azIdx) != null : cardList.remove(c)) {
            if (azGone != null) {
                forge.azbridge.BfLog.removed(this, azGone, azIdx);
            }
            forge.azbridge.ZoneCarriers.removed(this, c);
            onChanged();
            game.fireEvent(new GameEventZone(zoneType, getPlayer(), EventValueChangeType.Removed, c));
        }
    }

    public final void setCards(final Iterable<Card> cards) {
        azLibDelta();
        if (game != null && game.azViewAnchored()
                && (zoneType == ZoneType.Battlefield || zoneType == ZoneType.Graveyard)
                && forge.azbridge.IncStatics.LKI_COPYING.get()[0] == 0) {
            forge.azbridge.LkiView.WHOLESALE.incrementAndGet();
            for (final Card c : new java.util.ArrayList<>(cardList)) {
                game.azViewDeparting(zoneType, c);
            }
        }
        azRealize();
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);
        azMod++;   // the zone views' change counter
        forge.azbridge.ZoneCarriers.reset(this);
        final java.util.List<Card> azBefore = new java.util.ArrayList<>(cardList);
        forge.azbridge.BfLog.whole(this, cardList);
        cardList.clear();
        for (Card c : cards) {
            c.setZone(this);
            cardList.add(c);
            azMaxId = Math.max(azMaxId, c.getId());   // HiddenZoneGate's highest id
        }
        forge.azbridge.BfLog.wholeAdded(this, cardList);
        if (forge.azbridge.IncStatics.LKI_COPYING.get()[0] == 0) {
            forge.azbridge.MStatics.zoneSet(game, azBefore, cardList);
        }
        if (azKeepsPos()) {
            azRenumber();   // a wholesale rewrite numbers its cards (the rewrite's own size)
        }
        onChanged();
        game.fireEvent(new GameEventZone(zoneType, getPlayer(), EventValueChangeType.ComplexUpdate, null));
    }

    public final void removeAllCards(boolean forcedWithoutEvents) {
        azLibDelta();
        if (game != null && game.azViewAnchored()
                && (zoneType == ZoneType.Battlefield || zoneType == ZoneType.Graveyard)
                && forge.azbridge.IncStatics.LKI_COPYING.get()[0] == 0) {
            forge.azbridge.LkiView.WHOLESALE.incrementAndGet();
            for (final Card c : new java.util.ArrayList<>(cardList)) {
                game.azViewDeparting(zoneType, c);
            }
        }
        azRealize();
        if (forcedWithoutEvents) {
            forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);   // fires no event
            azMod++;   // the zone views' change counter
            forge.azbridge.ZoneCarriers.reset(this);
            forge.azbridge.BfLog.whole(this, cardList);
            cardList.clear();
        } else {
            for (Card c : cardList) {
                remove(c);
            }
        }
    }

    public final boolean is(final ZoneType zone) {
        return zone == zoneType;
    }

    public final boolean is(final ZoneType zone, final Player player) {
        return zoneType == zone && player == getPlayer();
    }

    public final ZoneType getZoneType() {
        return zoneType;
    }

    public final int size() {
        if (azBuild != null) {
            return azSlots.size();
        }
        return cardList.size();
    }

    public final Card get(final int index) {
        if (azBuild != null && !azBuildingOne) {
            // one slot, not the zone: a reader of the top card (a reveal static, a draw) builds only that card
            azBuildSlot(index);
            return azBuild != null ? azSlots.get(index) : cardList.get(index);
        }
        azRealize();
        return cardList.get(index);
    }

    /*
     * An unbuilt zone answers index reads by building that slot only, and is reordered (shuffled, known cards pinned) as
     * slots. The same cards in the same order as building it whole first; what differs is only which cards are built
     * yet, and an unbuilt card is the lazy library's rule (it takes part in no sweep).
     */

    /** Unbuilt only: shuffle the slots with {@code rng}, the same draws as shuffling the built list. False if built. */
    public final boolean azShuffleSlots(final Random rng) {
        azLibDelta();
        if (azBuild == null || azBuildingOne) {
            return false;
        }
        Collections.shuffle(azSlots, rng);
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);   // the built slots' walk order
        azMod++;   // the zone views' change counter
        forge.azbridge.LazyLibrary.shuffledUnbuilt();
        return true;
    }

    /**
     * Unbuilt only: {@code top} (in order) on top, {@code bottom} (in order) at the bottom, the rest in their order
     * between. The pinned cards must be built slots of this zone. False if built.
     */
    public final boolean azPinSlots(final List<Card> top, final List<Card> bottom) {
        azLibDelta();
        if (azBuild == null || azBuildingOne) {
            return false;
        }
        final List<Card> rest = new ArrayList<>(azSlots);
        rest.removeAll(top);
        rest.removeAll(bottom);
        if (rest.size() + top.size() + bottom.size() != azSlots.size()) {
            throw new IllegalStateException("azPinSlots: pinned cards are not slots of this zone");
        }
        final List<Card> out = new ArrayList<>(azSlots.size());
        out.addAll(top);
        out.addAll(rest);
        out.addAll(bottom);
        azSlots = out;
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);   // the built slots' walk order
        azMod++;   // the zone views' change counter
        return true;
    }

    public final CardCollectionView getCards() {
        return getCards(true);
    }

    public CardCollectionView getCards(final boolean filter) {
        azRealize();
        forge.azbridge.WalkCensus.walked(zoneType.name(), cardList.size());   // -Daz.walkcensus (diagnostic)
        return cardList; // Non-Battlefield PlayerZones don't care about the filter
    }

    public final boolean isEmpty() {
        if (azBuild != null) {
            return azSlots.isEmpty();
        }
        return cardList.isEmpty();
    }

    public final List<Card> getCardsAddedThisTurn(final ZoneType origin) {
        return getCardsAdded(cardsAddedThisTurn, origin);
    }

    public final List<Card> getCardsAddedLastTurn(final ZoneType origin) {
        return getCardsAdded(cardsAddedLastTurn, origin);
    }

    public final boolean isCardAddedThisTurn(final Card card, final ZoneType origin) {
        if (cardsAddedThisTurn.containsEntry(origin, card)) {
            return origin.equals(enteredFromThisTurn.get(card));
        }
        return false;
    }

    private static List<Card> getCardsAdded(final ListMultimap<ZoneType, Card> cardsAdded, final ZoneType origin) {
        if (origin != null) {
            return Lists.newArrayList(cardsAdded.get(origin));
        }

        if (cardsAdded.isEmpty()) {
            return List.of();
        }

        // all cards if key == null
        return Lists.newArrayList(cardsAdded.values());
    }

    public final void resetCardsAddedThisTurn() {
        cardsAddedLastTurn.clear();
        cardsAddedLastTurn.putAll(cardsAddedThisTurn);
        cardsAddedThisTurn.clear();
        enteredFromThisTurn.clear();
    }

    @Override
    public Iterator<Card> iterator() {
        azRealize();
        forge.azbridge.WalkCensus.walked(zoneType.name(), cardList.size());   // -Daz.walkcensus (diagnostic)
        return cardList.iterator();
    }

    public void shuffle() {
        azLibDelta();
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_WALK);   // walk order
        azMod++;   // the zone views' change counter
        if (azBuild != null) {
            Collections.shuffle(azSlots, MyRandom.getRandom());
            forge.azbridge.LazyLibrary.shuffledUnbuilt();
            return;
        }
        Collections.shuffle(cardList, MyRandom.getRandom());
        onChanged();
    }

    @Override
    public String toString() {
        return zoneType.toString();
    }

    public Zone getLKICopy(Map<Integer, Card> cachedMap) {
        final int[] azLki = forge.azbridge.IncStatics.LKI_COPYING.get();
        azLki[0]++;
        try {
            return azGetLKICopy(cachedMap);
        } finally {
            azLki[0]--;
        }
    }

    private Zone azGetLKICopy(Map<Integer, Card> cachedMap) {
        azRealize();
        Zone result = new Zone(zoneType, game);

        result.setCards(CardCopyService.getLKICopyList(getCards(), cachedMap));

        return result;
    }

    public void saveLKI(Card c, Card old) {
        final Zone oldZone = game.getZoneOf(old);
        final ZoneType zt = oldZone == null ? ZoneType.Stack : oldZone.getZoneType();
        if (zt == zoneType) {
            return;
        }
        Card lki = CardCopyService.getLKICopy(c);
        cardsAddedThisTurn.put(zt, lki);
        enteredFromThisTurn.put(lki, zt);
    }
}
