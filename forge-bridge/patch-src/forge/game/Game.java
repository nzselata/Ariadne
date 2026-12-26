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
package forge.game;

import com.google.common.collect.ArrayListMultimap;
import com.google.common.collect.HashBasedTable;
import com.google.common.collect.Lists;
import com.google.common.collect.Maps;
import com.google.common.collect.Multimap;
import com.google.common.collect.Sets;
import com.google.common.collect.Table;
import com.google.common.eventbus.EventBus;
import forge.GameCommand;
import forge.card.CardRarity;
import forge.card.CardStateName;
import forge.game.ability.AbilityKey;
import forge.game.card.*;
import forge.game.combat.Combat;
import forge.game.event.Event;
import forge.game.event.GameEventDayTimeChanged;
import forge.game.event.GameEventAddLog;
import forge.game.event.GameEventGameOutcome;
import forge.game.phase.Phase;
import forge.game.phase.PhaseHandler;
import forge.game.phase.PhaseType;
import forge.game.phase.Untap;
import forge.game.player.*;
import forge.game.replacement.ReplacementHandler;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.staticability.StaticAbilityCantChangeDayTime;
import forge.game.trigger.TriggerHandler;
import forge.game.trigger.TriggerType;
import forge.game.zone.*;
import forge.trackable.Tracker;
import forge.util.*;
import forge.util.collect.FCollection;
import org.apache.commons.lang3.tuple.Pair;
import org.tinylog.Logger;
import org.tinylog.TaggedLogger;

import java.util.*;
import java.util.function.Predicate;

/**
 * Represents the state of a <i>single game</i>, a new instance is created for each game.
 */
public class Game {

    private static final TaggedLogger netLog = Logger.tag("NETWORK");

    // *** AZ BRIDGE PATCH: ATOMIC IDS. *** Stock is `private static int maxId` + `++maxId`, and equals()/hashCode()
    // compare the id ALONE. With N games on N threads in one JVM a lost update rolls the counter back, two objects
    // IN THE SAME GAME get the same id, Forge treats them as one, and a trigger / static / replacement silently
    // disappears (same-seed replays diverge under many threads and never on one, each divergence a dropped
    // ETB/dies trigger). An AtomicInteger is the whole fix; ids stay unique per JVM.
    private static final java.util.concurrent.atomic.AtomicInteger AZ_MAX_ID = new java.util.concurrent.atomic.AtomicInteger();
    private static int nextId() { return AZ_MAX_ID.incrementAndGet(); }

    /** The ID. */
    private int id;
    private final GameRules rules;
    private final PlayerCollection allPlayers = new PlayerCollection();
    private final PlayerCollection ingamePlayers = new PlayerCollection();
    private final PlayerCollection lostPlayers = new PlayerCollection();
    private GameEntityViewMap<Player, PlayerView> playerCache = new GameEntityViewMap<Player, PlayerView>();

    private List<Card> activePlanes = null;

    public final Untap untap;
    public final Phase upkeep;
    public final Phase beginOfCombat;
    public final Phase endOfCombat;
    public final Phase endOfTurn;
    public final Phase cleanup;

    // to execute commands for "current" phase each time state based action is checked
    public final List<GameCommand> sbaCheckedCommandList;
    public final MagicStack stack;
    public final CostPaymentStack costPaymentStack = new CostPaymentStack();
    private final PhaseHandler phaseHandler;
    private final StaticEffects staticEffects = new StaticEffects();
    private final TriggerHandler triggerHandler = new TriggerHandler(this);
    private final ReplacementHandler replacementHandler = new ReplacementHandler(this);
    private final EventBus events = new EventBus("game events");
    private final GameLog gameLog = new GameLog();

    // ---- AZ BRIDGE PATCH ----
    // Held player-zone view updates (PlayerZone.onChanged): depth of nested holds, and the zones changed meanwhile.
    private int azViewHolds;
    private final java.util.List<forge.game.zone.PlayerZone> azViewDirty = new java.util.ArrayList<>();

    /** Starts holding view updates (nestable); each hold ends with azReleaseViews. */
    public void azHoldViews() {
        azViewHolds++;
    }

    /** True if the zone's view update is held (and the zone is remembered for the release). */
    public boolean azHoldView(forge.game.zone.PlayerZone z) {
        if (azViewHolds == 0) {
            return false;
        }
        if (!azViewDirty.contains(z)) {
            azViewDirty.add(z);
        }
        return true;
    }

    /** Ends a hold; the outermost release updates every zone that changed during it, once. */
    /**
     * Headless, a held zone's release does not rebuild its view either -- the view's only reader is the UI,
     * and the rebuild (Player.updateZoneForView) fires no event; for the libraries and graveyards of every game copy it
     * also ran the flashback scan and built library slots.
     */
    public void azReleaseViews() {
        if (--azViewHolds > 0) {
            return;
        }
        if (forge.azbridge.HeadlessView.NO_ZONE_VIEW) {
            azViewDirty.clear();
            return;
        }
        for (int i = 0; i < azViewDirty.size(); i++) {
            final forge.game.zone.PlayerZone z = azViewDirty.get(i);
            z.getPlayer().updateZoneForView(z);
        }
        azViewDirty.clear();
    }
    // ---- END AZ BRIDGE PATCH ----

    private final Zone stackZone = new Zone(ZoneType.Stack, this);
    public int AI_TIMEOUT = 5;
    public boolean AI_CAN_USE_TIMEOUT = true;

    public boolean EXPERIMENTAL_RESTORE_SNAPSHOT = false;
    // While this is false here, its really set by the Match/Preferences

    // If this merges with LKI In the future, it will need to change forms
    private GameSnapshot previousGameState = null;
    private CardCollection lastStateBattlefield = new CardCollection();
    private CardCollection lastStateGraveyard = new CardCollection();

    private CardZoneTable untilHostLeavesPlayTriggerList = new CardZoneTable();

    private Table<CounterType, Player, List<Pair<Card, Integer>>> countersAddedThisTurn = HashBasedTable.create();
    private Multimap<CounterType, Pair<GameEntity, Integer>> countersRemovedThisTurn = ArrayListMultimap.create();

    private List<Card> leftBattlefieldThisTurn = Lists.newArrayList();
    private List<Card> leftGraveyardThisTurn = Lists.newArrayList();

    private FCollection<CardDamageHistory> globalDamageHistory = new FCollection<>();
    private IdentityHashMap<Pair<Integer, Boolean>, Pair<Card, GameEntity>> damageThisTurnLKI = new IdentityHashMap<>();

    private Map<Player, Card> topLibsCast = Maps.newHashMap();
    private Map<Card, Integer> facedownWhileCasting = Maps.newHashMap();

    private Player initiative;
    private Player monarch;
    private Player monarchBeginTurn;
    private Player startingPlayer;

    private Direction turnOrder = Direction.getDefaultDirection();

    private Boolean daytime = null;

    private int numPiledGuessedSA;

    private long timestamp = 0;
    public final GameAction action;
    private final Match match;
    private GameStage age = GameStage.BeforeMulligan;
    private GameOutcome outcome;
    private DrawOffer drawOffer;

    private final Game maingame;
    private final GameView view;
    private final Tracker tracker = new Tracker();

    /**
     * Gets the id.
     *
     * @return the id
     */
    public int getId() {
        return this.id;
    }

    public Player getStartingPlayer() {
        return startingPlayer;
    }
    public void setStartingPlayer(final Player p) {
        startingPlayer = p;
    }

    public DrawOffer getDrawOffer() {
        return drawOffer;
    }
    public void setDrawOffer(final DrawOffer drawOffer) {
        this.drawOffer = drawOffer;
    }

    public Player getMonarch() {
        return monarch;
    }
    public void setMonarch(final Player p) {
        monarch = p;
    }

    public Player getMonarchBeginTurn() {
        return monarchBeginTurn;
    }
    public void setMonarchBeginTurn(Player monarchBeginTurn) {
        this.monarchBeginTurn = monarchBeginTurn;
    }

    public Player getHasInitiative() {
        return initiative;
    }
    public void setHasInitiative(final Player p) {
        initiative = p;
    }

    public CardZoneTable getUntilHostLeavesPlayTriggerList() {
        return untilHostLeavesPlayTriggerList;
    }

    public CardCollectionView getLastStateBattlefield() {
        if (!AZ_LKI_VIEW_AUDIT) {
            return azLastState(ZoneType.Battlefield);   // the battlefield log (BfLog)
        }
        if (forge.azbridge.LkiAudit.ON) {
            forge.azbridge.LkiAudit.event(this, "R snapshot battlefield (getLastStateBattlefield)");
        }
        return lastStateBattlefield;
    }
    public CardCollectionView getLastStateGraveyard() {
        if (!AZ_LKI_VIEW_AUDIT) {
            return azLastState(ZoneType.Graveyard);   // the graveyard log (BfLog)
        }
        AZ_LS_GY_READS.incrementAndGet();       // AZ BRIDGE PATCH: measurement for a lazy graveyard snapshot
        if (forge.azbridge.LkiAudit.ON) {
            forge.azbridge.LkiAudit.event(this, "R snapshot graveyard (getLastStateGraveyard)");
        }
        return lastStateGraveyard;
    }

    // AZ BRIDGE PATCH (-Daz.lkiaudit): was the current last-state snapshot read before the next one replaced it?
    // Bumped (RepIndex.touch) at every mutation that can change a card's replacement list or the
    // replacement sweep's walk, event or not; the replacement index is rebuilt when it moves
    public long azRepGen;
    // AZ BRIDGE PATCH (forge.azbridge.MutationEpoch): this game's event counter, and whether it is maintained
    public volatile long azEpoch;
    public volatile boolean azEpochTracked;
    // The replacement types present, swept at azRepGen (forge.azbridge.EnumScope.repTypeAbsentNow)
    public Object azRepTypes;
    // AZ BRIDGE PATCH: continuous-effect sweeps that did work on this game. A sweep rewrites types,
    // keywords and abilities without firing an event of its own, so a value keyed on the mutation epoch alone would
    // survive one; ComputerUtilMana's mana-grouping cache keys on this too.
    public long azSweepGen;
    // AZ BRIDGE PATCH (the loop draw on copies, forge.azbridge.LoopGuard): stack items resolved in turn azLoopTurn
    public int azLoopTurn = -1;
    // AZ BRIDGE PATCH (forge.azbridge.EnumScope): mutations that fire no event, and the ambient scope
    public long azSilentGen;
    // AZ BRIDGE PATCH (forge.azbridge.ManaTable): each player's maintained mana sources
    public Object azManaTable;
    /** each player's maintained candidate hosts for legal-move enumeration (ExternalController). */
    public Object azEnumHosts;
    /** the change log targeted abilities re-test from (Targets). */
    public Object azTargetsLog;
    /** the maintained legal set (LegalMoves.LegalSet). */
    public Object azLegalSet;
    /** LoopBreak's maintained board hash (per-card contributions and their sum). */
    public Object azBoardHash;
    /** AltAnswers' maintained threat sums (Threats). */
    public Object azThreats;
    /** FightSearch's maintained fight table, one per game (both seats read it). */
    public Object azFights;
    /** the lands that entered each battlefield this turn (LandsThisTurn). */
    public Object azLandsIn;
    /** each player's hand and public zones as maintained counts (VisibleCounts). */
    public Object azVisible;
    /** the encoder's kept part-A feature rows (EncodeRows). */
    public Object azEncodeRows;
    // AZ BRIDGE PATCH (forge.azbridge.MStatics): the maintained continuous statics
    public Object azMStatics;
    /** the live statics whose effects the copier carried onto this copy's cards (read by the seed). */
    public java.util.Set<forge.game.staticability.StaticAbility> azMStaticsCarried;
    /** The game the carried effects came from: a later seed of this copy from that same game reuses the carried set. */
    public Game azMStaticsCarriedFrom;
    /** this game's delta sinks, one per consumer (Deltas.Hub). */
    public Object azDeltas;
    /** static-source cards holding a static of each mode, and source zones read with nothing queued. */
    public int[] azModeCount;
    public int azZcCertain;
    /** above 0 while a static sweep runs; a sweep is never part of a copier's quiet assembly. */
    public int azDeltaLoud;
    /** this game's maintained IsPresent sets (forge.azbridge.Presence). */
    public Object azPresence;
    /** AZ BRIDGE: forge.azbridge.CardStats' table for this game's current state. */
    public Object azCardStats;
    /** AZ BRIDGE: forge.azbridge.BlockLegal's tables and answers for this game. */
    public Object azBlockLegal;
    /**
     * the replacement modes some card of the game holds, as the OR of each zone's mask (ZoneCarriers
     * keeps per-zone counts as cards come, go and are re-tested); azRepDirty is set by any of those and the next query
     * ORs the zones again -- never visiting a card. Cards in no zone (inbound tokens) are read at every query.
     */
    public boolean azRepDirty = true;
    private long azRepPresent;
    public static final java.util.concurrent.atomic.AtomicLong AZ_REP_ORS = new java.util.concurrent.atomic.AtomicLong();

    public long azRepTypesPresent() {
        if (azRepDirty) {
            azRepDirty = false;
            long m = 0L;
            for (final Player player : getPlayers()) {
                m |= azRepOf(player.getZone(ZoneType.Graveyard), AZ_ALL);
                m |= azRepOf(player.getZone(ZoneType.Hand), AZ_ALL);
                m |= azRepOf(player.getZone(ZoneType.Library), AZ_LIBRARY);
                m |= azRepOf(player.getZone(ZoneType.Battlefield), AZ_BATTLEFIELD);
                m |= azRepOf(player.getZone(ZoneType.Exile), AZ_ALL);
                for (final ZoneType zt : ZoneType.PART_OF_COMMAND_ZONE) {
                    m |= azRepOf(player.getZone(zt), AZ_ALL);
                }
                m |= azRepOf(player.getZone(ZoneType.Sideboard), AZ_ALL);
            }
            m |= azRepOf(getStackZone(), AZ_ALL);
            azRepPresent = m;
            AZ_REP_ORS.incrementAndGet();
        }
        long m = azRepPresent;
        for (final Player player : getPlayers()) {
            for (final Card c : player.getInboundTokens()) {
                for (final forge.game.replacement.ReplacementEffect re : c.getReplacementEffects()) {
                    m |= 1L << re.getMode().ordinal();
                }
            }
        }
        return m;
    }

    private static long azRepOf(final forge.game.zone.Zone z, final int how) {
        if (z == null) {
            return 0L;
        }
        return forge.azbridge.ZoneCarriers.repPresent(z, () -> how == AZ_BATTLEFIELD
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : how == AZ_LIBRARY && z.azPending() ? z.azBuiltCards() : z.getCards());
    }
    public Object azAmbientScope;
    public int azLoopRes;
    // the mana-state cache: this game's cached mana groupings (ComputerUtilMana.ManaStateCache). Held on the Game, not in a
    // static map keyed by game objects, so it dies with the game.
    public Object azManaState;
    // cards whose SBA-relevant state changed since the last check, and whether the next must run in full
    public final java.util.Set<forge.game.card.Card> azSbaCards = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    public boolean azSbaAll = true;
    /** What last set azSbaAll (an event's class, or how the game began): the readout's cause of a full SBA check. */
    public String azSbaAllWhy = "new game";

    // ---- AZ BRIDGE PATCH: how much of copyLastState is graveyard, and how often is that half read? ----
    public static final java.util.concurrent.atomic.AtomicLong AZ_LS_CALLS = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LS_BF_CARDS = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LS_GY_CARDS = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LS_GY_READS = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LS_BF_NS = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LS_GY_NS = new java.util.concurrent.atomic.AtomicLong();

    public void stashGameState() {
        // Take a snapshot of the current state to restore to previous state
        if (EXPERIMENTAL_RESTORE_SNAPSHOT) {
            previousGameState = new GameSnapshot(this);
            previousGameState.makeCopy();
        }
    }

    public boolean restoreGameState() {
        // Restore game state snapshot
        if (previousGameState == null || !EXPERIMENTAL_RESTORE_SNAPSHOT) {
            return false;
        }

        previousGameState.restoreGameState(this);
        return true;
    }

    // ---- AZ BRIDGE PATCH: no last-state snapshot ----
    // The rules read last known information only for an object that has left its zone; while it is there, its current
    // state is what counts. Forge's zone change copies every card that leaves the battlefield (the zone-change LKI table,
    // addChangeZoneLKIInfo), so "last state" is the live zone (which cards were there, for membership) and a departed
    // card's LKI is that copy (azLkiFor). Forge's readers that looked a departed card up in a held last-state collection
    // ask azLkiFor instead (GameAction.changeZone, CardZoneTable, the destroy/sacrifice/exile effects).

    /** this game's BfLog (the battlefields' and graveyards' changes). */
    public Object azBfLog;
    /** set while a copy places its cards (no move happens, nothing is logged). */
    public boolean azBfQuiet;

    /** the zone type's last state now, as a position in the log (the audit keeps Forge's list beside it). */
    private CardCollectionView azLastState(final ZoneType zt) {
        return new forge.azbridge.BfSnapshot(this, zt, forge.azbridge.BfLog.AUDIT ? new java.util.ArrayList<>(azLive(zt)) : null);
    }

    public boolean azViewAnchored() {
        return azViewAnchored;
    }

    /** The live cards of a zone, all players, in player order: references, no copies. */
    private CardCollection azLive(final ZoneType zt) {
        final CardCollection out = new CardCollection();
        for (final Player p : getPlayers()) {
            out.addAll(p.getZone(zt).getCards());
        }
        return out;
    }

    /**
     * The last known information of a card that may have left the battlefield: the copy its zone change made (the card
     * itself if it never left). -Daz.lkiviewaudit plays Forge's snapshot entry instead and counts where they differ.
     */
    public Card azLkiFor(final Card c) {
        final Card lki = getChangeZoneLKIInfo(c);
        if (!AZ_LKI_VIEW_AUDIT) {
            return lki;
        }
        final int i = lastStateBattlefield.indexOf(c);
        final Card snap = i >= 0 ? lastStateBattlefield.get(i) : null;
        forge.azbridge.LkiView.compareLki(this, c, lki, snap);
        return snap != null ? snap : lki;
    }
    // ---- END AZ BRIDGE PATCH ----

    // ---- AZ BRIDGE PATCH ----
    // The last-state snapshot is read for the cards that LEAVE a battlefield or graveyard after it is taken (their last
    // known characteristics) and for which cards were there. Neither needs a copy of the board: a request records the
    // order of the ids on each battlefield and graveyard; a card leaving is copied just before it leaves (Zone.remove);
    // "last state" is assembled in the recorded order from the live card for an id still there and the departure copy
    // for one that left. Cards that entered since the request are not in it, as in the snapshot. The hazard, named: a
    // card still there is read live, so an in-place change since the request (damage, counters, a pump) shows in the view
    // and not in the snapshot. -Daz.lkiviewaudit takes the snapshot too, returns it, and counts every difference.
    public static final boolean AZ_LKI_VIEW_AUDIT = forge.azbridge.AzFlags.on("lkiviewaudit");
    private boolean azViewAnchored;
    private int[] azViewBfIds = new int[0];
    private int[] azViewGyIds = new int[0];
    private final java.util.Set<Integer> azViewIdSet = new java.util.HashSet<>();
    private final java.util.Set<Integer> azViewBfSet = new java.util.HashSet<>();
    private final Map<Integer, Card> azViewDepartedBf = Maps.newHashMap();
    private final Map<Integer, Card> azViewDepartedGy = Maps.newHashMap();
    private final java.util.Set<Integer> azViewMoved = new java.util.HashSet<>();   // ids updateLastStateForCard moved to the tail
    private final CardCollection azViewTailBf = new CardCollection();
    private final CardCollection azViewTailGy = new CardCollection();

    private static int[] azIds(Iterable<Card> cards, java.util.Set<Integer> into) {
        final java.util.List<Integer> l = new java.util.ArrayList<>();
        for (final Card c : cards) {
            l.add(c.getId());
            into.add(c.getId());
        }
        final int[] a = new int[l.size()];
        for (int i = 0; i < a.length; i++) {
            a[i] = l.get(i);
        }
        return a;
    }

    private void azViewAnchor() {
        azViewIdSet.clear();
        azViewBfSet.clear();
        azViewDepartedBf.clear();
        azViewDepartedGy.clear();
        azViewMoved.clear();
        azViewTailBf.clear();
        azViewTailGy.clear();
        final CardCollection bf = new CardCollection();
        final CardCollection gy = new CardCollection();
        for (final Player p : getPlayers()) {
            for (final Card c : p.getZone(ZoneType.Battlefield).getCards()) {
                bf.add(c);
            }
            for (final Card c : p.getZone(ZoneType.Graveyard).getCards()) {
                gy.add(c);
            }
        }
        azViewBfIds = azIds(bf, azViewIdSet);
        azViewGyIds = azIds(gy, azViewIdSet);
        for (final int id : azViewBfIds) {
            azViewBfSet.add(id);
        }
        azViewAnchored = true;
        forge.azbridge.LkiView.ANCHORS.incrementAndGet();
    }

    /**
     * Zone.remove: a card the last state holds is leaving its battlefield or graveyard. Its last known characteristics
     * are the copy Forge's zone change already made of it (the zone-change LKI table), else one taken now. A card that
     * stays is read live: the rules want an object's current state while it is still there.
     */
    public void azViewPreserve(final Card c) {
        if (!azViewAnchored || !azViewIdSet.contains(c.getId())) {
            return;
        }
        final Map<Integer, Card> dep = azViewBfSet.contains(c.getId()) ? azViewDepartedBf : azViewDepartedGy;
        if (!dep.containsKey(c.getId()) && !azViewMoved.contains(c.getId())) {
            final Card azForge = changeZoneLKIInfo.get(c.getId(), c.getGameTimestamp());
            if (azForge != null) {
                forge.azbridge.LkiView.REUSED.incrementAndGet();
            } else {
                forge.azbridge.LkiView.DEPARTURES.incrementAndGet();
            }
            dep.put(c.getId(), azForge != null ? azForge : CardCopyService.getLKICopy(c));
        }
    }

    public boolean azViewHasDeparted(final int id) {
        return azViewDepartedBf.containsKey(id) || azViewDepartedGy.containsKey(id);
    }

    public void azViewDeparting(final ZoneType zt, final Card c) {
        azViewPreserve(c);
    }

    private CardCollection azViewBuild(final ZoneType zt) {
        final int[] ids = zt == ZoneType.Battlefield ? azViewBfIds : azViewGyIds;
        final Map<Integer, Card> dep = zt == ZoneType.Battlefield ? azViewDepartedBf : azViewDepartedGy;
        final Map<Integer, Card> live = Maps.newHashMap();
        for (final Player p : getPlayers()) {
            for (final Card c : p.getZone(zt).getCards()) {
                live.put(c.getId(), c);
            }
        }
        final CardCollection out = new CardCollection();
        for (final int id : ids) {
            if (azViewMoved.contains(id)) {
                continue;
            }
            Card c = dep.get(id);
            if (c == null) {
                c = live.get(id);
            }
            if (c == null) {
                forge.azbridge.LkiView.LOST.incrementAndGet();   // left without passing Zone.remove: not reconstructible
                continue;
            }
            out.add(c);
        }
        out.addAll(zt == ZoneType.Battlefield ? azViewTailBf : azViewTailGy);
        return out;
    }

    private CardCollectionView azViewRead(final ZoneType zt, final CardCollection real) {
        final CardCollection v = azViewBuild(zt);
        if (AZ_LKI_VIEW_AUDIT) {
            forge.azbridge.LkiView.compare(this, zt, v, real);
            return real;
        }
        return v;
    }
    // ---- END AZ BRIDGE PATCH ----

    public void copyLastState() {
        if (!AZ_LKI_VIEW_AUDIT) {
            return;   // AZ BRIDGE PATCH: no snapshot, see azLkiFor
        }
        azCopyLastState();   // the audit keeps Forge's snapshot, plays it, and compares at every LKI read
    }

    private void azCopyLastState() {
        lastStateBattlefield.clear();
        lastStateGraveyard.clear();
        Map<Integer, Card> cachedMap = Maps.newHashMap();
        AZ_LS_CALLS.incrementAndGet();
        for (final Player p : getPlayers()) {
            final long t0 = System.nanoTime();
            final forge.game.zone.Zone bf = p.getZone(ZoneType.Battlefield).getLKICopy(cachedMap);
            final long t1 = System.nanoTime();
            final forge.game.zone.Zone gy = p.getZone(ZoneType.Graveyard).getLKICopy(cachedMap);
            AZ_LS_GY_NS.addAndGet(System.nanoTime() - t1);
            AZ_LS_BF_NS.addAndGet(t1 - t0);
            AZ_LS_BF_CARDS.addAndGet(bf.size());
            AZ_LS_GY_CARDS.addAndGet(gy.size());
            lastStateBattlefield.addAll(bf);
            lastStateGraveyard.addAll(gy);
        }
    }

    public CardCollectionView copyLastState(ZoneType type) {
        if (!AZ_LKI_VIEW_AUDIT && (type == ZoneType.Battlefield || type == ZoneType.Graveyard)) {
            return azLastState(type);   // the zones' log (BfLog)
        }
        if (forge.azbridge.LkiAudit.ON) {
            forge.azbridge.LkiAudit.event(this, "W one-zone LKI copy (copyLastState(" + type + "))");
        }
        CardCollection result = new CardCollection();
        Map<Integer, Card> cachedMap = Maps.newHashMap();
        for (final Player p : getPlayers()) {
            result.addAll(p.getZone(type).getLKICopy(cachedMap));
        }
        return result;
    }

    public CardCollectionView copyLastStateBattlefield() {
        return copyLastState(ZoneType.Battlefield);
    }

    public CardCollectionView copyLastStateGraveyard() {
        return copyLastState(ZoneType.Graveyard);
    }

    public void updateLastStateForCard(Card c) {
        if (c == null || c.getZone() == null) {
            return;
        }
        if (!AZ_LKI_VIEW_AUDIT) {
            return;   // no snapshot to refresh
        }
        if (azViewAnchored) {
            // Forge moves the card's entry to the end of its current zone's list, as a fresh copy
            final ZoneType azZ = c.getZone().getZoneType();
            if (azZ == ZoneType.Battlefield || azZ == ZoneType.Graveyard) {
                azViewMoved.add(c.getId());
                azViewDepartedBf.remove(c.getId());
                azViewDepartedGy.remove(c.getId());
                azViewTailBf.remove(c);
                azViewTailGy.remove(c);
                (azZ == ZoneType.Battlefield ? azViewTailBf : azViewTailGy).add(c);   // live: it is still there
            }
        }

        ZoneType zone = c.getZone().getZoneType();
        CardCollection lookup = zone.equals(ZoneType.Battlefield) ? lastStateBattlefield
                : zone.equals(ZoneType.Graveyard) ? lastStateGraveyard
                : null;

        if (lookup != null) {
            if (forge.azbridge.LkiAudit.ON) {
                forge.azbridge.LkiAudit.event(this, "W snapshot single-card update (updateLastStateForCard)");
            }
            lastStateBattlefield.remove(c);
            lastStateGraveyard.remove(c);
            lookup.add(CardCopyService.getLKICopy(c));
        }
    }

    public Player getPlayer(PlayerView playerView) {
        return playerCache.get(playerView);
    }

    public Player getPlayer(int id) {
        for(Player p : allPlayers) {
            if (p.getId() == id) {
                return p;
            }
        }
        return null;
    }

    // methods that deal with saving, retrieving and clearing LKI information about cards on zone change
    private final Table<Integer, Long, Card> changeZoneLKIInfo = HashBasedTable.create();
    public final void addChangeZoneLKIInfo(Card lki) {
        if (lki == null) {
            return;
        }
        if (forge.azbridge.LkiAudit.ON) {
            forge.azbridge.LkiAudit.event(this, "W zone-change LKI (addChangeZoneLKIInfo)");
        }
        changeZoneLKIInfo.put(lki.getId(), lki.getGameTimestamp(), lki);
    }
    public final Card getChangeZoneLKIInfo(Card c) {
        if (c == null) {
            return null;
        }
        // AZ BRIDGE PATCH. The table holds only cards that changed zone in the current resolution and is
        // nearly always empty, while every card-property test asks it: an empty table answers the card itself.
        if (changeZoneLKIInfo.isEmpty()) {
            if (forge.azbridge.LkiAudit.ON) {
                forge.azbridge.LkiAudit.event(this, "R zone-change LKI, empty table");
            }
            return c;
        }
        final Card azLki = changeZoneLKIInfo.get(c.getId(), c.getGameTimestamp());
        if (forge.azbridge.LkiAudit.ON) {
            forge.azbridge.LkiAudit.event(this, azLki != null ? "R zone-change LKI, HIT (getChangeZoneLKIInfo)" : "R zone-change LKI, miss: the card itself");
        }
        return Objects.requireNonNullElse(azLki, c);
    }
    /** AZ BRIDGE: the ids of the cards that changed zone in the current resolution. */
    public final java.util.Set<Integer> azLkiIds() {
        return changeZoneLKIInfo.rowKeySet();
    }

    public final void clearChangeZoneLKIInfo() {
        changeZoneLKIInfo.clear();
    }

    public void addLeftBattlefieldThisTurn(Card lki) {
        leftBattlefieldThisTurn.add(lki);
    }
    public void addLeftGraveyardThisTurn(Card lki) {
        leftGraveyardThisTurn.add(lki);
    }

    public List<Card> getLeftBattlefieldThisTurn() {
        return leftBattlefieldThisTurn;
    }
    public List<Card> getLeftGraveyardThisTurn() {
        return leftGraveyardThisTurn;
    }

    public void clearLeftBattlefieldThisTurn() {
        leftBattlefieldThisTurn.clear();
    }
    public void clearLeftGraveyardThisTurn() {
        leftGraveyardThisTurn.clear();
    }

    public Game(Iterable<RegisteredPlayer> players0, GameRules rules0, Match match0) {
        this(players0, rules0, match0, null, -1);
    }

    public Game(Iterable<RegisteredPlayer> players0, GameRules rules0, Match match0, Game maingame0, int startingLife) { /* no more zones to map here */
        rules = rules0;
        match = match0;
        maingame = maingame0;
        this.id = nextId();

        int highestTeam = -1;
        for (RegisteredPlayer psc : players0) {
            // Track highest team number for auto assigning unassigned teams
            int teamNum = psc.getTeamNumber();
            if (teamNum > highestTeam) {
                highestTeam = teamNum;
            }
        }

        // View needs to be done before PlayerController
        view = new GameView(this);

        int plId = 0;
        for (RegisteredPlayer psc : players0) {
            IGameEntitiesFactory factory = (IGameEntitiesFactory)psc.getPlayer();
            // If the Registered Player already has a pre-assigned ID, use that. Otherwise, assign a new one.
            Integer id = psc.getId();
            Player pl = factory.createIngamePlayer(this, id == null ? plId++ : id);
            allPlayers.add(pl);
            ingamePlayers.add(pl);
            playerCache.put(pl);
            if (startingLife != -1) {
                pl.setStartingLife(startingLife);
            } else {
                pl.setStartingLife(psc.getStartingLife());
            }
            pl.setMaxHandSize(psc.getStartingHand());
            pl.setStartingHandSize(psc.getStartingHand());

            if (psc.getManaShards() > 0) {
                pl.setNumManaShards(psc.getManaShards());
            }
            int teamNum = psc.getTeamNumber();
            if (teamNum == -1) {
                // RegisteredPlayer doesn't have an assigned team, set it to 1 higher than the highest found team number
                teamNum = ++highestTeam;
                psc.setTeamNumber(teamNum);
            }

            pl.setTeam(teamNum);
        }

        action = new GameAction(this);
        stack = new MagicStack(this);
        phaseHandler = new PhaseHandler(this);

        untap = new Untap(this);
        upkeep = new Phase(PhaseType.UPKEEP);
        beginOfCombat = new Phase(PhaseType.COMBAT_BEGIN);
        endOfCombat = new Phase(PhaseType.COMBAT_END);
        endOfTurn = new Phase(PhaseType.END_OF_TURN);
        cleanup = new Phase(PhaseType.CLEANUP);

        sbaCheckedCommandList = new ArrayList<>();

        view.updatePlayers(this);

        subscribeToEvents(gameLog.getEventVisitor());
    }

    public GameView getView() {
        return view;
    }

    public Tracker getTracker() {
        return tracker;
    }

    /**
     * Gets the players who are still fighting to win.
     */
    public final PlayerCollection getPlayers() {
        return ingamePlayers;
    }

    public final PlayerCollection getLostPlayers() {
        return lostPlayers;
    }

    /**
     * Gets the players who are still fighting to win, in turn order.
     */
    public final PlayerCollection getPlayersInTurnOrder() {
        if (getTurnOrder().isDefaultDirection()) {
            return ingamePlayers;
        }
        final PlayerCollection players = new PlayerCollection(ingamePlayers);
        Collections.reverse(players);
        return players;
    }

    public final PlayerCollection getPlayersInTurnOrder(Player p) {
        final PlayerCollection players = new PlayerCollection(getPlayersInTurnOrder());

        int i = players.indexOf(p);
        Collections.rotate(players, -i);
        return players;
    }

    /**
     * Gets the players who participated in match (regardless of outcome).
     * <i>Use this in UI and after match calculations</i>
     */
    public final PlayerCollection getRegisteredPlayers() {
        return allPlayers;
    }

    public final Untap getUntap() {
        return untap;
    }
    public final Phase getUpkeep() {
        return upkeep;
    }
    public final Phase getBeginOfCombat() {
        return beginOfCombat;
    }
    public final Phase getEndOfCombat() {
        return endOfCombat;
    }
    public final Phase getEndOfTurn() {
        return endOfTurn;
    }
    public final Phase getCleanup() {
        return cleanup;
    }

    public void addSBACheckedCommand(final GameCommand c) {
        sbaCheckedCommandList.add(c);
    }
    public final void runSBACheckedCommands() {
        for (final GameCommand c : sbaCheckedCommandList) {
            c.run();
        }
        sbaCheckedCommandList.clear();
    }

    public final StaticEffects getStaticEffects() {
        return staticEffects;
    }
    public final ReplacementHandler getReplacementHandler() {
        return replacementHandler;
    }
    public final TriggerHandler getTriggerHandler() {
        return triggerHandler;
    }
    public final PhaseHandler getPhaseHandler() {
        return phaseHandler;
    }

    public final void updateTurnForView() {
        view.updateTurn(phaseHandler);
    }
    public final void updatePhaseForView() {
        view.updatePhase(phaseHandler);
    }
    public final void updatePlayerTurnForView() {
        view.updatePlayerTurn(phaseHandler);
    }

    public final MagicStack getStack() {
        return stack;
    }
    public final void updateStackForView() {
        view.updateStack(stack);
    }

    public final Combat getCombat() {
        return getPhaseHandler().getCombat();
    }
    /**
     * AZ: > 0 while the combat solver mutates the live Combat HYPOTHETICALLY (CombatSolver.suppressView). Every
     * add/remove used to rebuild the GUI's CombatView -- GameView.updateCombat walks every attacker, each through
     * Combat.getDefenderByAttacker's multimap scan -- so one attack declaration over N attackers cost ~N^3. On a
     * stalled Ant Queen board (30+ Insect tokens) that was ~45 s per turn and games hit the 300 s cap (Phase 4,
     * 2026-09-15). The view is output-only (no GUI here), and the solver restores the combat and then updates it
     * once, so suppressing the intermediate updates changes nothing observable.
     */
    public int azSuppressCombatView;

    /**
     * Headless (AzFlags.headless): no CombatView at all. Every class in
     * Forge 2.0.14 that references forge/game/combat/CombatView is GUI or network (CMatchUI, TargetingOverlay,
     * CCombat, PlayArea, YieldController, NetworkGuiGame, DeltaSyncManager, NetworkChecksumUtil, FControlGameEvent-
     * Handler) or GameView itself; nothing in forge/game rules or forge/ai reads it, and in azbridge only LeakProbe
     * does. Forge's OWN AI makes the same hypothetical combat mutations as our solver, so it paid the same ~N^3.
     */
    public static final boolean AZ_NO_COMBAT_VIEW = forge.azbridge.AzFlags.headless();

    public final void updateCombatForView() {
        if (AZ_NO_COMBAT_VIEW || azSuppressCombatView > 0) {
            return;
        }
        view.updateCombat(getCombat());
    }

    public final GameLog getGameLog() {
        return gameLog;
    }

    public final Zone getStackZone() {
        return stackZone;
    }

    public CardCollectionView getCardsPlayerCanActivateInStack() {
        return CardLists.filter(stackZone.getCards(), c -> {
            for (final SpellAbility sa : c.getSpellAbilities()) {
                final ZoneType restrictZone = sa.getRestrictions().getZone();
                if (ZoneType.Stack == restrictZone) {
                    return true;
                }
            }
            return false;
        });
    }

    /**
     * The Direction in which the turn order of this Game currently proceeds.
     */
    public final Direction getTurnOrder() {
        if (phaseHandler.getPlayerTurn() != null && phaseHandler.getPlayerTurn().isTurnOrderReversed()) {
            return turnOrder.getOtherDirection();
        }
    	return turnOrder;
    }
    public final void reverseTurnOrder() {
    	turnOrder = turnOrder.getOtherDirection();
    }
    public final void resetTurnOrder() {
    	turnOrder = Direction.getDefaultDirection();
    }

    /**
     * Create and return the next timestamp.
     */
    public final long getNextTimestamp() {
        timestamp = getTimestamp() + 1;
        return getTimestamp();
    }
    public final long getTimestamp() {
        return timestamp;
    }

    public void dangerouslySetTimestamp(long timestamp) {
        this.timestamp = timestamp;
    }

    /**
     * Snapshot support: aligns this game's fresh-card-id counters with the
     * source game's, so a copy that preserves original card ids can never
     * collide with ids handed out for cards created after the copy.
     */
    public void dangerouslySyncCardIdCounters(Game from) {
        this.cardIdCounter = from.cardIdCounter;
        this.hiddenCardIdCounter = from.hiddenCardIdCounter;
    }

    public final GameOutcome getOutcome() {
        return outcome;
    }

    public final Game getMaingame() {
        return maingame;
    }

    public synchronized boolean isGameOver() {
        return age == GameStage.GameOver;
    }

    public synchronized void setGameOver(GameEndReason reason) {
        // early exit in case many events causing a game over have fired
        if (isGameOver()) {
            return;
        }

        for (Player p : allPlayers) {
            p.clearController();
        }
        age = GameStage.GameOver;

        for (Player p : getPlayers()) {
            p.onGameOver();
        }

        final GameOutcome result = new GameOutcome(reason, getRegisteredPlayers());
        result.setTurnsPlayed(getPhaseHandler().getTurn());

        outcome = result;
        if (maingame == null) {
            match.addGamePlayed(this);
        }

        view.updateGameOver(this);

        // The log shall listen to events and generate text internally
        if (maingame == null) {
            fireEvent(new GameEventGameOutcome(result, match.getOutcomes()));
        }
    }

    public Zone getZoneOf(final Card card) {
        return card == null ? null : card.getLastKnownZone();
    }

    public synchronized CardCollectionView getCardsIn(final ZoneType zone) {
        if (zone == ZoneType.Stack) {
            return getStackZone().getCards();
        }
        // Flashback is computed, not a zone; Sideboard's result is cast and edited by RemoveFromMatchEffect
        if (zone != ZoneType.Flashback && zone != ZoneType.Sideboard) {
            return azZoneView(zone);
        }
        return getPlayers().getCardsIn(zone);
    }

    /**
     * AZ BRIDGE PATCH: getCardsIn(zone) built a new collection of every player's cards in the zone on every call. Here
     * the result is a snapshot per zone type, kept while each player's zone object and its change counter (Zone.azMod)
     * are the ones it was built from, and rebuilt (a new object, the old one left as it was) otherwise -- so a caller
     * holding an earlier result still holds the stock snapshot. A snapshot is never edited after it is handed out; a
     * caller that cast one and edited it would break the next caller, which -Daz.zoneviewsaudit (every hit compared
     * against a fresh stock build, in order) would show.
     */
    public static final boolean AZ_ZONE_VIEWS_AUDIT = forge.azbridge.AzFlags.on("zoneviewsaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_ZV_HITS = new java.util.concurrent.atomic.AtomicLong(),
            AZ_ZV_BUILDS = new java.util.concurrent.atomic.AtomicLong(), AZ_ZV_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_ZV_MISMATCH = new java.util.concurrent.atomic.AtomicLong();
    private final CardCollectionView[] azZv = new CardCollectionView[ZoneType.values().length];
    private final forge.game.zone.Zone[][] azZvZones = new forge.game.zone.Zone[ZoneType.values().length][];
    private final int[][] azZvMods = new int[ZoneType.values().length][];

    private CardCollectionView azZoneView(final ZoneType zone) {
        final int t = zone.ordinal();
        final PlayerCollection ps = getPlayers();
        final forge.game.zone.Zone[] zs = azZvZones[t];
        if (azZv[t] != null && zs.length == ps.size()) {
            final int[] mods = azZvMods[t];
            boolean same = true;
            for (int i = 0; i < zs.length; i++) {
                final forge.game.zone.Zone z = ps.get(i).getZone(zone);
                if (z != zs[i] || (z != null && z.azMod != mods[i])) {
                    same = false;
                    break;
                }
            }
            if (same) {
                AZ_ZV_HITS.incrementAndGet();
                forge.azbridge.WalkCensus.walked(zone.name() + " (game view)", azZv[t].size());   // -Daz.walkcensus
                if (AZ_ZONE_VIEWS_AUDIT) {
                    azZoneViewAudit(azZv[t], ps.getCardsIn(zone), zone.name());
                }
                return azZv[t];
            }
        }
        final forge.game.zone.Zone[] nz = new forge.game.zone.Zone[ps.size()];
        final int[] nm = new int[ps.size()];
        for (int i = 0; i < nz.length; i++) {
            nz[i] = ps.get(i).getZone(zone);
            nm[i] = nz[i] == null ? 0 : nz[i].azMod;
        }
        // read the counters before building: a lazy library realised by the build bumps its counter, and the next call
        // then rebuilds once more rather than trusting a counter read after the fact
        final CardCollectionView v = ps.getCardsIn(zone);
        azZv[t] = v;
        azZvZones[t] = nz;
        azZvMods[t] = nm;
        AZ_ZV_BUILDS.incrementAndGet();
        return v;
    }

    /** -Daz.zoneviewsaudit: a memoised view against a fresh stock build, same cards in the same order. */
    public static void azZoneViewAudit(final CardCollectionView kept, final CardCollectionView stock, final String what) {
        AZ_ZV_AUDITED.incrementAndGet();
        boolean same = kept.size() == stock.size();
        for (int i = 0; same && i < kept.size(); i++) {
            same = kept.get(i) == stock.get(i);
        }
        if (!same && AZ_ZV_MISMATCH.incrementAndGet() <= 10) {
            System.out.println("[zoneviews] MISMATCH " + what + " kept " + kept + " stock " + stock);
            System.out.flush();
        }
    }

    public static String azZoneViewStats() {
        return String.format("zoneviews: %,d snapshot hits, %,d builds%s", AZ_ZV_HITS.get(),
                AZ_ZV_BUILDS.get(), AZ_ZONE_VIEWS_AUDIT ? String.format(" | ZONE VIEWS AUDIT: %,d compared, %,d mismatches",
                        AZ_ZV_AUDITED.get(), AZ_ZV_MISMATCH.get()) : "");
    }

    public CardCollectionView getCardsIncludePhasingIn(final ZoneType zone) {
        if (zone == ZoneType.Stack) {
            return getStackZone().getCards();
        }

        CardCollection cards = new CardCollection();
        for (final Player p : getPlayers()) {
            cards.addAll(p.getCardsIn(zone, false));
        }
        return cards;
    }

    /**
     * AZ BRIDGE PATCH. The static-ability checks call this with a fixed zone set on every query, and
     * the stock version built a whole collection per zone (every player's cards, hashed) and then copied it again into
     * the result (hashed again). The result here is the same cards in the same order -- zone by zone, player by player,
     * each zone's own order -- appended once without the hash set: cards in different real zones are distinct objects,
     * so the de-duplication had nothing to remove. A pseudo-zone (Flashback lists graveyard cards again) takes the stock
     * path, where de-duplication matters.
     */
    public CardCollectionView getCardsIn(final Iterable<ZoneType> zones) {
        boolean real = true;
        int n = 0;
        for (final ZoneType z : zones) {
            if (z == ZoneType.Flashback) {
                real = false;
                break;
            }
            if (z == ZoneType.Stack) {
                n += getStackZone().getCards().size();
            } else {
                for (final Player p : getPlayers()) {
                    n += p.getCardsIn(z).size();
                }
            }
        }
        if (real) {
            final CardCollection cards = new CardCollection();
            cards.azReserve(n);
            for (final ZoneType z : zones) {
                if (z == ZoneType.Stack) {
                    cards.azAppendDistinct(getStackZone().getCards());
                } else {
                    for (final Player p : getPlayers()) {
                        cards.azAppendDistinct(p.getCardsIn(z));
                    }
                }
            }
            return cards;
        }
        CardCollection cards = new CardCollection();
        for (final ZoneType z : zones) {
            cards.addAll(getCardsIn(z));
        }
        return cards;
    }

    public CardCollectionView getCardsInOwnedBy(final Iterable<ZoneType> zones, Player p) {
        CardCollection cards = new CardCollection();
        for (final ZoneType z : zones) {
            cards.addAll(getCardsIncludePhasingIn(z));
        }
        return CardLists.filter(cards, CardPredicates.isOwner(p));
    }

    public boolean isCardExiled(final Card c) {
        return getCardsIn(ZoneType.Exile).contains(c);
    }

    public boolean isCardInPlay(final String cardName) {
        return getCardsIn(ZoneType.Battlefield).anyMatch(CardPredicates.nameEquals(cardName));
    }

    public boolean isCardInCommand(final String cardName) {
        return getCardsIn(ZoneType.Command).anyMatch(CardPredicates.nameEquals(cardName));
    }

    public CardCollectionView getColoredCardsInPlay(final byte color) {
        final CardCollection cards = new CardCollection();
        for (Player p : getPlayers()) {
            cards.addAll(p.getColoredCardsInPlay(color));
        }
        return cards;
    }

    private static class CardStateVisitor implements Visitor<Card> {
        Card found = null;
        Card old = null;

        private CardStateVisitor(final Card card) {
            this.old = card;
        }

        @Override
        public boolean visit(Card object) {
            if (object.equals(old)) {
                found = object;
            }
            return found == null;
        }

        public Card getFound(final Card notFound) {
            return found == null ? notFound : found;
        }
    }

    public Card getCardState(final Card card) {
        return getCardState(card, card);
    }
    public Card getCardState(final Card card, final Card notFound) {
        CardStateVisitor visit = new CardStateVisitor(card);
        // ---- AZ BRIDGE PATCH: an unbuilt library is built only when it holds the card asked for (cards are equal by id;
        // see findById) ----
        for (final Player p : getPlayers()) {
            final forge.game.zone.PlayerZone lib = p.getZone(ZoneType.Library);
            if (lib.azHasSourceId(card.getId())) {
                lib.azRealize();
            }
        }
        // cards are equal by id, so the card's current object is the one each zone's maintained id table holds
        // (Zone add/remove keep it), as findById reads it -- not a visit of every card in the game
        final Card azC = azFindByIdIndexed(card.getId());
        if (AZ_CARD_STATE_AUDIT) {
            this.azForEachCardInGame(visit, false, true);
            AZ_CS_AUDITED.incrementAndGet();
            if (visit.getFound(notFound) != (azC == null ? notFound : azC) && AZ_CS_MISMATCH.incrementAndGet() <= 10) {
                System.out.println("[cardstate] MISMATCH " + card + " indexed " + azC + " stock " + visit.getFound(notFound));
            }
            return visit.getFound(notFound);
        }
        return azC == null ? notFound : azC;
        // ---- END AZ BRIDGE PATCH ----
    }

    /** -Daz.cardstateaudit: getCardState and findByView run the stock visit beside each id-table lookup. */
    public static final boolean AZ_CARD_STATE_AUDIT = forge.azbridge.AzFlags.on("cardstateaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_CS_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_CS_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    private static class CardIdVisitor implements Visitor<Card> {
        Card found = null;
        int id;

        private CardIdVisitor(final int id) {
            this.id = id;
        }

        @Override
        public boolean visit(Card object) {
            if (this.id == object.getId()) {
                found = object;
            }
            return found == null;
        }

        public Card getFound() {
            return found;
        }
    }

    public Card findByView(CardView view) {
        if (view == null) {
            return null;
        }
        // the named zone's maintained id table, then every zone's (as findById), not a visit of the
        // zone's cards per view -- a revealed library was a visit of the whole library per revealed card
        // a lazy library is built where the stock path reads it whole: the library the view names, and the fallback
        Card azC = null;
        if (ZoneType.Stack.equals(view.getZone())) {
            azC = azById(getStackZone(), view.getId(), AZ_ALL);
        } else if (view.getController() != null && view.getZone() != null) {
            final Player p = getPlayer(view.getController());
            if (p != null) {
                final ZoneType zt = view.getZone();
                if (zt == ZoneType.Library && p.getZone(zt).azHasSourceId(view.getId())) {
                    p.getZone(zt).azRealize();
                }
                azC = azById(p.getZone(zt), view.getId(), zt == ZoneType.Battlefield ? AZ_BATTLEFIELD
                        : zt == ZoneType.Library ? AZ_LIBRARY : AZ_ALL);
            }
        }
        if (azC == null) {
            for (final Player p : getPlayers()) {
                final forge.game.zone.PlayerZone lib = p.getZone(ZoneType.Library);
                if (lib.azHasSourceId(view.getId())) {
                    lib.azRealize();
                }
            }
            azC = azFindByIdIndexed(view.getId());
        }
        if (AZ_CARD_STATE_AUDIT) {
            final Card stock = azFindByViewStock(view);
            AZ_CS_AUDITED.incrementAndGet();
            if (stock != azC && AZ_CS_MISMATCH.incrementAndGet() <= 10) {
                System.out.println("[cardstate] findByView MISMATCH id " + view.getId() + " indexed " + azC + " stock " + stock);
            }
            return stock;
        }
        if (azC == null) {
            netLog.error("findByView: id={} (zone={}, controller={}) not found in any zone — returning null",
                    view.getId(), view.getZone(), view.getController());
        }
        return azC;
    }

    private Card azFindByViewStock(CardView view) {
        CardIdVisitor visit = new CardIdVisitor(view.getId());
        if (ZoneType.Stack.equals(view.getZone())) {
            visit.visitAll(getStackZone());
        } else if (view.getController() != null && view.getZone() != null) {
            Player p = getPlayer(view.getController());
            if (p != null) {
                visit.visitAll(p.getZone(view.getZone()));
            }
        }
        // Zone-specific search may miss if the view has stale zone info
        // (e.g. IdRef resolved from a tracker that wasn't updated after a
        // zone change). Fall back to global search.
        if (visit.getFound() == null) {
            forEachCardInGame(visit);
        }
        Card found = visit.getFound();
        if (found == null) {
            netLog.error("findByView: id={} (zone={}, controller={}) not found in any zone — returning null",
                    view.getId(), view.getZone(), view.getController());
        }
        return found;
    }

    /** -Daz.findbyidaudit: every indexed findById compared with the stock walk. */
    public static final boolean AZ_FIND_BY_ID_AUDIT = forge.azbridge.AzFlags.on("findbyidaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_FBI_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_FBI_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    /** azForEachCardInGame(v, false, true)'s first card with {@code id}, from each zone's id table (ZoneCarriers.byId). */
    /** The built card with this id (an unbuilt library slot is not built), or null. */
    public Card azFindBuilt(final int id) {
        return azFindByIdIndexed(id);
    }

    private Card azFindByIdIndexed(final int id) {
        for (final Player player : getPlayers()) {
            Card c;
            if ((c = azById(player.getZone(ZoneType.Graveyard), id, AZ_ALL)) != null
                    || (c = azById(player.getZone(ZoneType.Hand), id, AZ_ALL)) != null
                    || (c = azById(player.getZone(ZoneType.Library), id, AZ_LIBRARY)) != null
                    || (c = azById(player.getZone(ZoneType.Battlefield), id, AZ_BATTLEFIELD)) != null
                    || (c = azById(player.getZone(ZoneType.Exile), id, AZ_ALL)) != null) {
                return c;
            }
            for (final ZoneType zt : ZoneType.PART_OF_COMMAND_ZONE) {
                if ((c = azById(player.getZone(zt), id, AZ_ALL)) != null) {
                    return c;
                }
            }
            for (final Card t : player.getInboundTokens()) {
                if (t.getId() == id) {
                    return t;
                }
            }
        }
        return azById(getStackZone(), id, AZ_ALL);
    }

    private static Card azById(final forge.game.zone.Zone z, final int id, final int how) {
        if (z == null) {
            return null;
        }
        return forge.azbridge.ZoneCarriers.byId(z, id, () -> how == AZ_BATTLEFIELD
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : how == AZ_LIBRARY && z.azPending() ? z.azBuiltCards() : z.getCards());
    }

    public Card findById(int id) {
        CardIdVisitor visit = new CardIdVisitor(id);
        // ---- AZ BRIDGE PATCH ----
        // An unbuilt library is built only when it holds the card asked for: copies keep their source's ids.
        for (final Player p : getPlayers()) {
            final forge.game.zone.PlayerZone lib = p.getZone(ZoneType.Library);
            if (lib.azHasSourceId(id)) {
                lib.azRealize();
            }
        }
        // each zone's id table, not a walk of every card
        final Card azC = azFindByIdIndexed(id);
        if (AZ_FIND_BY_ID_AUDIT) {
            this.azForEachCardInGame(visit, false, true);
            AZ_FBI_AUDITED.incrementAndGet();
            if (visit.getFound() != azC && AZ_FBI_MISMATCH.incrementAndGet() <= 10) {
                System.out.println("[findbyid] MISMATCH id " + id + " indexed " + azC + " stock " + visit.getFound());
                System.out.flush();
            }
            return visit.getFound();
        }
        return azC;
        // ---- END AZ BRIDGE PATCH ----
    }

    /** Every card in the game except those of an unbuilt (deferred) zone, which stays unbuilt. */
    public CardCollectionView azCardsInGameBuilt() {
        final CardCollection all = new CardCollection();
        azForEachCardInGame(card -> {
            all.add(card);
            return true;
        }, false, true);
        return all;
    }

    public void forEachCardInGame(Visitor<Card> visitor) {
        forEachCardInGame(visitor, false);
    }
    // Allows visiting cards in game without allocating a temporary list.
    public void forEachCardInGame(Visitor<Card> visitor, boolean withSideboard) {
        azForEachCardInGame(visitor, withSideboard, false);
    }
    /** forEachCardInGame; with skipUnbuilt, a deferred library is passed over instead of built. */
    // ---- AZ BRIDGE PATCH: carriers ----
    // Forge answers "which triggers / replacement effects exist" by asking every card in every zone, the lands and
    // vanilla spells of both libraries included. Each Zone instead keeps, per kind, the cards in it that carry one, in
    // zone order, maintained at each mutation (forge.azbridge.ZoneCarriers). azVisitCarriers visits them zone by zone in
    // azForEachCardInGame's order, with unbuilt library slots passed over as LazyLibrary's rule does.
    public static final int AZ_CARRY_TRIGGERS = forge.azbridge.ZoneCarriers.TRIGGERS,
            AZ_CARRY_REPLACEMENTS = forge.azbridge.ZoneCarriers.REPLACEMENTS, AZ_CARRY_STATICS = forge.azbridge.ZoneCarriers.STATICS,
            AZ_CARRY_TOKENS = forge.azbridge.ZoneCarriers.TOKENS, AZ_CARRY_SWEEP = forge.azbridge.ZoneCarriers.SWEEP;
    /** -Daz.staticsourcesaudit: every azStaticSourceCarriers list compared with the stock walk's carriers, as multisets. */
    public static final boolean AZ_STATIC_SOURCES_AUDIT = forge.azbridge.AzFlags.on("staticsourcesaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_SS_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_SS_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    /**
     * getCardsIn(STATIC_ABILITIES_SOURCE_ZONES) less every card without a static ability: zone types in the set's order,
     * each player's zone (the battlefield without phased-out cards), the stack zone whole, each zone's carriers in
     * membership order. For the many scans that walk those cards only to read each one's statics, a card with none
     * contributes nothing.
     */
    /**
     * getCardsIn(z) narrowed to the cards holding a static of one of {@code modes} (the battlefield without phased-out
     * cards), read from the zones' per-mode lists (each player's zone in turn, the STATICS list's order within it).
     */
    public java.util.List<Card> azStatModeCarriersIn(final ZoneType z, final forge.game.staticability.StaticAbilityMode... modes) {
        final int[] ord = new int[modes.length];
        for (int i = 0; i < modes.length; i++) {
            ord[i] = modes[i].ordinal();
        }
        final java.util.ArrayList<Card> out = new java.util.ArrayList<>();
        if (z == ZoneType.Stack) {
            out.addAll(azStatModeOf(getStackZone(), ord, AZ_ALL));
            return out;
        }
        for (final Player p : getPlayers()) {
            final java.util.List<Card> l = azStatModeOf(p.getZone(z), ord, z == ZoneType.Battlefield ? AZ_BATTLEFIELD : AZ_ALL);
            for (int i = 0; i < l.size(); i++) {
                final Card c = l.get(i);
                if (z != ZoneType.Battlefield || !c.isPhasedOut()) {
                    out.add(c);
                }
            }
        }
        return out;
    }

    /** getCardsIn(STATIC_ABILITIES_SOURCE_ZONES) less every card without a replacement effect (see azStaticSourceCarriers). */
    public Iterable<Card> azReplacementSourceCarriers() {
        return azSourceCarriers(AZ_CARRY_REPLACEMENTS);
    }

    /** getCardsIn(STATIC_ABILITIES_SOURCE_ZONES)'s cards that carry {@code kind}, phased-out ones left out as there. */
    public java.util.ArrayList<Card> azSourceCarriers(final int kind) {
        final java.util.ArrayList<Card> out = new java.util.ArrayList<>();
        for (final ZoneType z : ZoneType.STATIC_ABILITIES_SOURCE_ZONES) {
            if (z == ZoneType.Stack) {
                out.addAll(azCarriersOf(getStackZone(), kind, AZ_ALL));
                continue;
            }
            for (final Player p : getPlayers()) {
                final java.util.List<Card> l = azCarriersOf(p.getZone(z), kind,
                        z == ZoneType.Battlefield ? AZ_BATTLEFIELD : AZ_ALL);
                for (int i = 0; i < l.size(); i++) {
                    final Card c = l.get(i);
                    if (z != ZoneType.Battlefield || !c.isPhasedOut()) {
                        out.add(c);
                    }
                }
            }
        }
        return out;
    }

    /**
     * The static sources holding a static of {@code mode}, in azStaticSourceCarriers' order: the zones'
     * maintained per-mode lists (ZoneCarriers), not every static source filtered by each caller. A query for a mode reads
     * the cards that can answer it. -Daz.statmodesaudit compares with the full list filtered by mode.
     */
    public static final boolean AZ_STAT_MODES_AUDIT = forge.azbridge.AzFlags.on("statmodesaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_SM_READS = new java.util.concurrent.atomic.AtomicLong(),
            AZ_SM_CARDS = new java.util.concurrent.atomic.AtomicLong(), AZ_SM_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_SM_WRONG = new java.util.concurrent.atomic.AtomicLong(), AZ_SM_NONE = new java.util.concurrent.atomic.AtomicLong(),
            AZ_SM_NONE_WRONG = new java.util.concurrent.atomic.AtomicLong();

    public Iterable<Card> azStaticSourceCarriers(final forge.game.staticability.StaticAbilityMode mode,
                                                 final forge.game.staticability.StaticAbilityMode... more) {
        AZ_SM_READS.incrementAndGet();
        final int[] ord = new int[1 + more.length];
        ord[0] = mode.ordinal();
        for (int i = 0; i < more.length; i++) {
            ord[i + 1] = more[i].ordinal();
        }
        // no carrier of these modes in any source zone (maintained counts): answered without reading a zone
        final boolean azNone = forge.azbridge.ZoneCarriers.noneOfModes(this, ord);
        if (azNone) {
            AZ_SM_NONE.incrementAndGet();
            if (!AZ_STAT_MODES_AUDIT) {
                return java.util.List.of();
            }
        }
        final java.util.ArrayList<Card> out = new java.util.ArrayList<>();
        for (final ZoneType z : ZoneType.STATIC_ABILITIES_SOURCE_ZONES) {
            if (z == ZoneType.Stack) {
                out.addAll(azStatModeOf(getStackZone(), ord, AZ_ALL));
                continue;
            }
            for (final Player p : getPlayers()) {
                final java.util.List<Card> l = azStatModeOf(p.getZone(z), ord, z == ZoneType.Battlefield ? AZ_BATTLEFIELD : AZ_ALL);
                for (int i = 0; i < l.size(); i++) {
                    final Card c = l.get(i);
                    if (z != ZoneType.Battlefield || !c.isPhasedOut()) {
                        out.add(c);
                    }
                }
            }
        }
        AZ_SM_CARDS.addAndGet(out.size());
        if (azNone && !out.isEmpty()) {
            AZ_SM_NONE_WRONG.incrementAndGet();   // -Daz.statmodesaudit: the counts said none
        }
        if (AZ_STAT_MODES_AUDIT) {
            final java.util.ArrayList<Card> stock = new java.util.ArrayList<>();
            outer:
            for (final Card c : azStaticSourceCarriers()) {
                for (final forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
                    if (st.checkMode(mode)) {
                        stock.add(c);
                        continue outer;
                    }
                    for (final forge.game.staticability.StaticAbilityMode m : more) {
                        if (st.checkMode(m)) {
                            stock.add(c);
                            continue outer;
                        }
                    }
                }
            }
            AZ_SM_AUDITED.incrementAndGet();
            // in order, unless -Daz.staticsourcesaudit is on: it makes azStaticSourceCarriers() the zone walk, whose order
            // is the zones' card order rather than the carriers'
            boolean same = stock.size() == out.size();
            if (AZ_STATIC_SOURCES_AUDIT) {
                same = same && forge.azbridge.SameItems.of(stock, out);
            } else {
                for (int i = 0; same && i < out.size(); i++) {
                    same = stock.get(i) == out.get(i);
                }
            }
            if (!same && AZ_SM_WRONG.incrementAndGet() <= 10) {
                System.out.println("[statmodes] WRONG " + mode + " maintained " + out + " stock " + stock);
                for (final Card c : stock) {
                    System.out.println("    " + forge.azbridge.ZoneCarriers.debugStatics(c));
                }
            }
            return stock;
        }
        return out;
    }

    private static java.util.List<Card> azStatModeOf(final forge.game.zone.Zone z, final int[] ord, final int how) {
        if (z == null) {
            return java.util.Collections.emptyList();
        }
        return forge.azbridge.ZoneCarriers.getStatModes(z, ord, () -> how == AZ_BATTLEFIELD
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : how == AZ_LIBRARY && z.azPending() ? z.azBuiltCards() : z.getCards());
    }

    public Iterable<Card> azStaticSourceCarriers() {
        final java.util.ArrayList<Card> out = new java.util.ArrayList<>();
        for (final ZoneType z : ZoneType.STATIC_ABILITIES_SOURCE_ZONES) {
            if (z == ZoneType.Stack) {
                out.addAll(azCarriersOf(getStackZone(), AZ_CARRY_STATICS, AZ_ALL));
                continue;
            }
            for (final Player p : getPlayers()) {
                final java.util.List<Card> l = azCarriersOf(p.getZone(z), AZ_CARRY_STATICS,
                        z == ZoneType.Battlefield ? AZ_BATTLEFIELD : AZ_ALL);
                for (int i = 0; i < l.size(); i++) {
                    final Card c = l.get(i);
                    if (z != ZoneType.Battlefield || !c.isPhasedOut()) {
                        out.add(c);
                    }
                }
            }
        }
        if (AZ_STATIC_SOURCES_AUDIT) {
            final java.util.ArrayList<Card> stock = new java.util.ArrayList<>();
            for (final Card c : getCardsIn(ZoneType.STATIC_ABILITIES_SOURCE_ZONES)) {
                if (!c.getStaticAbilities().isEmpty()) {
                    stock.add(c);
                }
            }
            AZ_SS_AUDITED.incrementAndGet();
            if (!forge.azbridge.SameItems.of(stock, out) && AZ_SS_MISMATCH.incrementAndGet() <= 10) {
                System.out.println("[staticsources] MISMATCH carriers " + out + " stock " + stock);
                for (final Card c : stock) {
                    if (!out.contains(c)) {
                        System.out.println("    missing: " + forge.azbridge.ZoneCarriers.explain(c));
                    }
                }
                System.out.flush();
            }
            return stock;
        }
        return out;
    }
    private static final java.util.concurrent.atomic.LongAdder AZ_CARRY_VISITED = new java.util.concurrent.atomic.LongAdder();
    private static final int AZ_ALL = 0, AZ_BATTLEFIELD = 1, AZ_LIBRARY = 2;

    public static String azCarrierStats() {
        return String.format("%,d full zone reads, %,d zones inherited by copies, %,d carriers visited%s%s",
                forge.azbridge.ZoneCarriers.READS.sum(), forge.azbridge.ZoneCarriers.INHERITED.sum(), AZ_CARRY_VISITED.sum(),
                (AZ_CLEANUP_AUDIT ? String.format(" | CLEANUP AUDIT: %,d cleanups checked, %,d cards missed",
                        AZ_CLEANUP_AUDITED.get(), AZ_CLEANUP_MISSED.get()) : "")
                + (GameAction.AZ_SBA_TOKEN_AUDIT ? String.format(" | SBA TOKEN AUDIT: %,d full checks compared, %,d missed",
                        GameAction.AZ_SBA_TOKEN_AUDITED.get(), GameAction.AZ_SBA_TOKEN_MISSED.get()) : "")
                + (AZ_FIND_BY_ID_AUDIT ? String.format(" | FINDBYID AUDIT: %,d compared, %,d mismatches", AZ_FBI_AUDITED.get(),
                        AZ_FBI_MISMATCH.get()) : "") + (GameAction.AZ_SWEEP_CARRIERS_AUDIT ? String.format(
                        " | SWEEP CARRIERS AUDIT: %,d compared, %,d mismatches", GameAction.AZ_SWEEP_AUDITED.get(),
                        GameAction.AZ_SWEEP_MISMATCH.get()) : ""), AZ_STATIC_SOURCES_AUDIT ? String.format(" | STATIC SOURCES AUDIT: %,d compared, %,d "
                        + "mismatches", AZ_SS_AUDITED.get(), AZ_SS_MISMATCH.get()) : "");
    }

    /** The card of zone {@code z} with this id (its first by zone order), from the zone's id table, or null. */
    public static Card azZoneCardById(final forge.game.zone.Zone z, final int id) {
        if (z == null) {
            return null;
        }
        final ZoneType zt = z.getZoneType();
        final int how = zt == ZoneType.Battlefield ? AZ_BATTLEFIELD : zt == ZoneType.Library ? AZ_LIBRARY : AZ_ALL;
        return forge.azbridge.ZoneCarriers.byId(z, id, () -> how == AZ_BATTLEFIELD
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : how == AZ_LIBRARY && z.azPending() ? z.azBuiltCards() : z.getCards());
    }

    /**
     * The static sweep's battlefield pass acts only on a card controlled by someone other than the
     * battlefield's player, or on a paired creature. Those are kept here as they arise -- a control change (every write of
     * Card's controller fields), a card put onto a battlefield, a pair formed -- instead of found by reading every
     * battlefield on every sweep. A set may hold cards that need nothing (the sweep re-checks each); a card whose control
     * is consistent again leaves it after the sweep. A copy takes its source's sets; writes while it is assembled are its
     * source's. -Daz.sweepcandaudit compares each sweep with the stock reading.
     */
    public final java.util.Set<Card> azCtlDirty = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    public final java.util.Set<Card> azPairedSet = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    public boolean azAssembling;

    public void azNoteControl(final Card c) {
        if (!azAssembling) {
            azCtlDirty.add(c);
        }
    }

    public void azNotePaired(final Card c, final boolean paired) {
        if (!azAssembling) {
            if (paired) {
                azPairedSet.add(c);
            } else {
                azPairedSet.remove(c);
            }
        }
    }

    public static java.util.List<Card> azCarriersIn(final forge.game.zone.Zone z, final int kind) {
        if (z == null) {
            return java.util.Collections.emptyList();
        }
        final ZoneType zt = z.getZoneType();
        return azCarriersOf(z, kind, zt == ZoneType.Battlefield ? AZ_BATTLEFIELD : zt == ZoneType.Library ? AZ_LIBRARY : AZ_ALL);
    }

    private static java.util.List<Card> azCarriersOf(final forge.game.zone.Zone z, final int kind, final int how) {
        if (z == null) {
            return java.util.Collections.emptyList();
        }
        return forge.azbridge.ZoneCarriers.get(z, kind, () -> how == AZ_BATTLEFIELD
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : how == AZ_LIBRARY && z.azPending() ? z.azBuiltCards() : z.getCards());
    }

    private static void azVisitAll(final Visitor<Card> v, final java.util.List<Card> cs) {
        for (int i = 0; i < cs.size(); i++) {
            v.visit(cs.get(i));
        }
        AZ_CARRY_VISITED.add(cs.size());
    }

    /**
     * azForEachCardInGame(v, withSideboard, true)'s order over the carriers of {@code kind} only. Requires LazyLibrary on
     * (unbuilt slots passed over); a caller that must see unbuilt slots walks every card instead. The visitor's return
     * value is ignored: every caller visits all.
     */
    /**
     * azVisitCarriers(REPLACEMENTS)'s order over the carriers holding a replacement effect of mode
     * {@code bit} only, read from the zones' maintained per-mode lists (no sideboard).
     */
    public void azVisitRepMode(final Visitor<Card> v, final int bit) {
        for (final Player player : getPlayers()) {
            azVisitAll(v, azModeOf(player.getZone(ZoneType.Graveyard), bit, AZ_ALL));
            azVisitAll(v, azModeOf(player.getZone(ZoneType.Hand), bit, AZ_ALL));
            azVisitAll(v, azModeOf(player.getZone(ZoneType.Library), bit, AZ_LIBRARY));
            azVisitAll(v, azModeOf(player.getZone(ZoneType.Battlefield), bit, AZ_BATTLEFIELD));
            azVisitAll(v, azModeOf(player.getZone(ZoneType.Exile), bit, AZ_ALL));
            for (final ZoneType zt : ZoneType.PART_OF_COMMAND_ZONE) {
                azVisitAll(v, azModeOf(player.getZone(zt), bit, AZ_ALL));
            }
            for (final Card c : player.getInboundTokens()) {   // in no zone: read as the stock walk reads them
                if ((forge.azbridge.ZoneCarriers.modesOf(c) & (1L << bit)) != 0) {
                    v.visit(c);
                }
            }
        }
        azVisitAll(v, azModeOf(getStackZone(), bit, AZ_ALL));
    }

    private static java.util.List<Card> azModeOf(final forge.game.zone.Zone z, final int bit, final int how) {
        if (z == null) {
            return java.util.Collections.emptyList();
        }
        return forge.azbridge.ZoneCarriers.getMode(z, bit, () -> how == AZ_BATTLEFIELD
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : how == AZ_LIBRARY && z.azPending() ? z.azBuiltCards() : z.getCards());
    }

    /**
     * azVisitCarriers(REPLACEMENTS)'s order over only the carriers a Moved sweep for card {@code affId}'s
     * move can act on (ZoneCarriers.movedVisit); inbound tokens (in no zone) are visited as the full walk visits them.
     */
    public void azVisitMovedCarriers(final Visitor<Card> v, final int affId, final java.util.Set<Integer> extra) {
        for (final Player player : getPlayers()) {
            azVisitAll(v, azMovedOf(player.getZone(ZoneType.Graveyard), affId, extra, AZ_ALL));
            azVisitAll(v, azMovedOf(player.getZone(ZoneType.Hand), affId, extra, AZ_ALL));
            azVisitAll(v, azMovedOf(player.getZone(ZoneType.Library), affId, extra, AZ_LIBRARY));
            azVisitAll(v, azMovedOf(player.getZone(ZoneType.Battlefield), affId, extra, AZ_BATTLEFIELD));
            azVisitAll(v, azMovedOf(player.getZone(ZoneType.Exile), affId, extra, AZ_ALL));
            for (final ZoneType zt : ZoneType.PART_OF_COMMAND_ZONE) {
                azVisitAll(v, azMovedOf(player.getZone(zt), affId, extra, AZ_ALL));
            }
            for (final Card c : player.getInboundTokens()) {
                v.visit(c);
            }
        }
        azVisitAll(v, azMovedOf(getStackZone(), affId, extra, AZ_ALL));
    }

    private static java.util.List<Card> azMovedOf(final forge.game.zone.Zone z, final int affId, final java.util.Set<Integer> extra,
                                                  final int how) {
        if (z == null) {
            return java.util.Collections.emptyList();
        }
        return forge.azbridge.ZoneCarriers.movedVisit(z, affId, extra, () -> how == AZ_BATTLEFIELD
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : how == AZ_LIBRARY && z.azPending() ? z.azBuiltCards() : z.getCards());
    }

    public void azVisitCarriers(final Visitor<Card> v, final int kind, final boolean withSideboard) {
        for (final Player player : getPlayers()) {
            azVisitAll(v, azCarriersOf(player.getZone(ZoneType.Graveyard), kind, AZ_ALL));
            azVisitAll(v, azCarriersOf(player.getZone(ZoneType.Hand), kind, AZ_ALL));
            azVisitAll(v, azCarriersOf(player.getZone(ZoneType.Library), kind, AZ_LIBRARY));
            azVisitAll(v, azCarriersOf(player.getZone(ZoneType.Battlefield), kind, AZ_BATTLEFIELD));
            azVisitAll(v, azCarriersOf(player.getZone(ZoneType.Exile), kind, AZ_ALL));
            for (final ZoneType zt : ZoneType.PART_OF_COMMAND_ZONE) {
                azVisitAll(v, azCarriersOf(player.getZone(zt), kind, AZ_ALL));
            }
            if (withSideboard) {
                azVisitAll(v, azCarriersOf(player.getZone(ZoneType.Sideboard), kind, AZ_ALL));
            }
            for (final Card c : player.getInboundTokens()) {   // in no zone: read as the stock walk reads them
                v.visit(c);
            }
        }
        azVisitAll(v, azCarriersOf(getStackZone(), kind, AZ_ALL));
    }

    /**
     * can any Moved replacement in the game apply to a move of {@code e} -- one that is not Self-restricted,
     * or one Self-restricted to {@code e} -- over the zones (and inbound tokens) azVisitCarriers(REPLACEMENTS) visits,
     * read from the zones' counts (ZoneCarriers.movedCanSee), not by asking each carrier.
     */
    /** This game's last OppEstimate.unseenExpected answer and the numbers it was keyed on. */
    public Object azUnseenMemo;

    public boolean azMovedCanSee(final Card e) {
        final int id = e.getId();
        for (final Player player : getPlayers()) {
            if (azMovedIn(player.getZone(ZoneType.Graveyard), id, AZ_ALL) || azMovedIn(player.getZone(ZoneType.Hand), id, AZ_ALL)
                    || azMovedIn(player.getZone(ZoneType.Library), id, AZ_LIBRARY)
                    || azMovedIn(player.getZone(ZoneType.Battlefield), id, AZ_BATTLEFIELD)
                    || azMovedIn(player.getZone(ZoneType.Exile), id, AZ_ALL)) {
                return true;
            }
            for (final ZoneType zt : ZoneType.PART_OF_COMMAND_ZONE) {
                if (azMovedIn(player.getZone(zt), id, AZ_ALL)) {
                    return true;
                }
            }
            for (final Card c : player.getInboundTokens()) {
                final int f = forge.azbridge.ZoneCarriers.movedFlagOf(c);
                if (f == forge.azbridge.ZoneCarriers.MOVED_OTHER || f == id) {
                    return true;
                }
            }
        }
        return azMovedIn(getStackZone(), id, AZ_ALL);
    }

    private static boolean azMovedIn(final forge.game.zone.Zone z, final int id, final int how) {
        if (z == null) {
            return false;
        }
        return forge.azbridge.ZoneCarriers.movedCanSee(z, id, () -> how == AZ_BATTLEFIELD
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : how == AZ_LIBRARY && z.azPending() ? z.azBuiltCards() : z.getCards());
    }
    // ---- END AZ BRIDGE PATCH ----

    public void azForEachCardInGame(Visitor<Card> visitor, boolean withSideboard, boolean skipUnbuilt) {
        azForEachCardInGame(visitor, withSideboard, skipUnbuilt, false);
    }

    /** As above; {@code skipLibraries}: no library is read (a copier that shares them). */
    public void azForEachCardInGame(Visitor<Card> visitor, boolean withSideboard, boolean skipUnbuilt, boolean skipLibraries) {
        for (final Player player : getPlayers()) {
            if (!visitor.visitAll(player.getZone(ZoneType.Graveyard).getCards())) {
                return;
            }
            if (!visitor.visitAll(player.getZone(ZoneType.Hand).getCards())) {
                return;
            }
            if (!skipLibraries && !visitor.visitAll(skipUnbuilt && player.getZone(ZoneType.Library).azPending()
                    ? player.getZone(ZoneType.Library).azBuiltCards() : player.getZone(ZoneType.Library).getCards())) {
                return;
            }
            if (!visitor.visitAll(player.getZone(ZoneType.Battlefield).getCards(false))) {
                return;
            }
            if (!visitor.visitAll(player.getZone(ZoneType.Exile).getCards())) {
                return;
            }
            if (!visitor.visitAll(player.getCardsIn(ZoneType.PART_OF_COMMAND_ZONE))) {
                return;
            }
            if (withSideboard && !visitor.visitAll(player.getZone(ZoneType.Sideboard).getCards())) {
                return;
            }
            if (!visitor.visitAll(player.getInboundTokens())) {
                return;
            }
        }
        visitor.visitAll(getStackZone().getCards());
    }
    public CardCollectionView getCardsInGame() {
        final CardCollection all = new CardCollection();
        Visitor<Card> visitor = new Visitor<Card>() {
            @Override
            public boolean visit(Card card) {
                all.add(card);
                return true;
            }
        };
        forEachCardInGame(visitor);
        return all;
    }

    public final GameAction getAction() {
        return action;
    }

    public final Match getMatch() {
        return match;
    }

    /**
     * Get the player whose turn it is after a given player's turn, taking turn
     * order into account.
     * @param playerTurn a {@link Player}, or {@code null}.
     * @return A {@link Player}, whose turn comes after the current player, or
     * {@code null} if there are no players in the game.
     */
    public Player getNextPlayerAfter(final Player playerTurn) {
        return getNextPlayerAfter(playerTurn, getTurnOrder());
    }

    /**
     * Get the player whose turn it is after a given player's turn, taking turn
     * order into account.
     * @param playerTurn a {@link Player}, or {@code null}.
     * @param turnOrder a {@link Direction}
     * @return A {@link Player}, whose turn comes after the current player, or
     * {@code null} if there are no players in the game.
     */
    public Player getNextPlayerAfter(final Player playerTurn, final Direction turnOrder) {
        int iPlayer = ingamePlayers.indexOf(playerTurn);

        if (ingamePlayers.isEmpty()) {
            return null;
        }

        final int shift = turnOrder.getShift();
        if (-1 == iPlayer) { // if playerTurn has just lost
        	final int totalNumPlayers = allPlayers.size();
            int iAlive;
            iPlayer = allPlayers.indexOf(playerTurn);
            do {
                iPlayer = (iPlayer + shift) % totalNumPlayers;
                if (iPlayer < 0) {
                	iPlayer += totalNumPlayers;
                }
                iAlive = ingamePlayers.indexOf(allPlayers.get(iPlayer));
            } while (iAlive < 0);
            iPlayer = iAlive;
        } else { // for the case playerTurn hasn't died
        	final int numPlayersInGame = ingamePlayers.size();
        	iPlayer = (iPlayer + shift) % numPlayersInGame;
        	if (iPlayer < 0) {
        		iPlayer += numPlayersInGame;
        	}
        }

        return ingamePlayers.get(iPlayer);
    }

    public int getPosition(Player player, Player startingPlayer) {
        int startPosition = ingamePlayers.indexOf(startingPlayer);
        int myPosition = ingamePlayers.indexOf(player);
        if (startPosition > myPosition) {
            myPosition += ingamePlayers.size();
        }

        return myPosition - startPosition + 1;
    }

    public void onPlayerLost(Player p) {
        //set for Avatar
        p.setHasLost(true);
        // CR 800.4 Losing a Multiplayer game
        // AZ BRIDGE PATCH: an unbuilt library slot has no active trigger to clear and nothing attached (LazyLibrary's rule)
        CardCollectionView cards = this.azCardsInGameBuilt();
        boolean planarControllerLost = false;
        boolean planarOwnerLost = false;
        boolean isMultiplayer = getPlayers().size() > 2;
        CardZoneTable triggerList = new CardZoneTable(getLastStateBattlefield(), getLastStateGraveyard());

        // CR 702.142f & 707.9
        // If a player leaves the game, all face-down cards that player owns must be revealed to all players.
        // At the end of each game, all face-down cards must be revealed to all players.
        if (isMultiplayer) {
            p.revealFaceDownCards();
        } else {
            for (Player pl : getPlayers()) {
                pl.revealFaceDownCards();
            }
        }

        // TODO free any mindslaves

        for (Card c : cards) {
            // CR 800.4d if card is controlled by opponent, LTB should trigger
            if (c.getOwner().equals(p) && c.getController().equals(p)) {
                getTriggerHandler().clearActiveTriggers(c, null);
            }
        }

        if (getActivePlanes() != null) {
            for (Card c : getActivePlanes()) {
                if (c.getController().equals(p)) {
                    planarControllerLost = true;
                }
                if (c.getOwner().equals(p)) {
                    planarOwnerLost = true;
                }
            }
        }

        for (Card c : cards) {
            if (isMultiplayer) {
                // unattach all "Enchant Player"
                c.removeAttachedTo(p);
                if (c.getOwner().equals(p)) {
                    // check that it wasn't cleaned up already
                    if (c.getEffectSource() != null && !c.isEmblem() && p.getZone(ZoneType.Command).contains(c)) {
                        c.getZone().remove(c);
                        // move effect to another player so they continue to work
                        getNextPlayerAfter(p).getZone(ZoneType.Command).add(c);
                    } else {
                        for (Card cc : cards) {
                            cc.removeImprintedCard(c);
                            cc.removeEncodedCard(c);
                            cc.removeRemembered(c);
                            cc.removeAttachedTo(c);
                            cc.removeAttachedCard(c);
                        }
                        triggerList.put(c.getZone().getZoneType(), null, c);
                        getAction().ceaseToExist(c, false);
                    }
                } else {
                    // return stolen permanents
                    if (c.isInPlay() && (c.getController().equals(p) || c.getZone().getPlayer().equals(p))) {
                        c.removeTempController(p);
                        getAction().controllerChangeZoneCorrection(c);
                    }
                    c.removeTempController(p);
                    // return stolen spells
                    if (c.isInZone(ZoneType.Stack)) {
                        SpellAbilityStackInstance si = getStack().getInstanceMatchingSpellAbilityID(c.getCastSA());
                        if (si != null) {
                            si.setActivatingPlayer(c.getController());
                        }
                    }
                    if (c.getController().equals(p) && !(c.isPlane() || c.isPhenomenon())) {
                        getAction().exile(c, null, null);
                        triggerList.put(ZoneType.Battlefield, c.getZone().getZoneType(), c);
                    }
                }
            } else {
                c.forceTurnFaceUp();
            }
        }

        triggerList.triggerChangesZoneAll(this, null);

        // CR 901.6 If the current planar controller would leave the game, instead the next player
        // in turn order that wouldn't leave the game becomes the planar controller
        if (planarControllerLost) {
            for (Card c : getActivePlanes()) {
                if (!c.getOwner().equals(p)) {
                    c.setController(getNextPlayerAfter(p), 0);
                    getAction().controllerChangeZoneCorrection(c);
                }
            }
        }
        // CR 901.10 When a player leaves the game, all objects owned by that player except abilities
        // from phenomena leave the game. (See rule 800.4a.) If that includes a face-up plane card
        // or phenomenon card, the planar controller turns the top card of his or her planar deck face up
        if (planarOwnerLost) {
            Player planarController = getPhaseHandler().getPlayerTurn();
            if (planarController.equals(p)) {
                planarController = getNextPlayerAfter(p);
            }
            CardCollection planesLeavingGame =  new CardCollection();
            for (Card c : getActivePlanes()) {
                if (c.getOwner().equals(p)) {
                    planesLeavingGame.add(c);
                    planarController.removeCurrentPlane(c);
                }
            }
            final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
            runParams.put(AbilityKey.Cards, planesLeavingGame);
            getTriggerHandler().runTrigger(TriggerType.PlaneswalkedFrom, runParams, false);
            planarController.planeswalk(null);
        }

        if (p.isMonarch()) {
            // CR 724.4 if the player who lost was the Monarch, someone else will be the monarch
            // TODO need to check rules if it should try the next player if able
            if (p.equals(getPhaseHandler().getPlayerTurn())) {
                getAction().becomeMonarch(getNextPlayerAfter(p), p.getMonarchSet());
            } else {
                getAction().becomeMonarch(getPhaseHandler().getPlayerTurn(), p.getMonarchSet());
            }
        }

        if (p.hasInitiative()) {
            // CR 725.4 If the player who has the initiative leaves the game, the active player takes the initiative
            // If the active player is leaving the game or if there is no active player, the next player in turn order takes the initiative.
            if (p.equals(getPhaseHandler().getPlayerTurn())) {
                getAction().takeInitiative(getNextPlayerAfter(p), p.getInitiativeSet());
            } else {
                getAction().takeInitiative(getPhaseHandler().getPlayerTurn(), p.getInitiativeSet());
            }
        }

        // Remove leftover items from
        getStack().removeInstancesControlledBy(p);

        ingamePlayers.remove(p);
        lostPlayers.add(p);

        final Map<AbilityKey, Object> runParams = AbilityKey.mapFromPlayer(p);
        getTriggerHandler().runTrigger(TriggerType.LosesGame, runParams, false);

        getTriggerHandler().onPlayerLost(p);
    }

    /**
     * Fire only the events after they became real for gamestate and won't get replaced.<br>
     * The events are sent to UI, log and sound system. Network listeners are under development.
     */
    public void fireEvent(final Event event) {
        events.post(event);
    }
    public void subscribeToEvents(final Object subscriber) {
        events.register(subscriber);
    }

    public GameRules getRules() {
        return rules;
    }

    public List<Card> getActivePlanes() {
        return activePlanes;
    }
    public void setActivePlanes(List<Card> activePlane0) {
        activePlanes = activePlane0;
    }

    public GameStage getAge() {
        return age;
    }
    public void setAge(GameStage value) {
        age = value;
    }

    private int cardIdCounter = 0, hiddenCardIdCounter = 0;
    public int nextCardId() {
        return ++cardIdCounter;
    }
    /** AZ BRIDGE: the card counter, swapped while the search mints cards of its own (azbridge.OwnIds). */
    public int azCardIdCounter() {
        return cardIdCounter;
    }
    public void azSetCardIdCounter(int c) {
        cardIdCounter = c;
    }
    public int nextHiddenCardId() {
        return ++hiddenCardIdCounter;
    }

    public Multimap<Player, Card> chooseCardsForAnte(final boolean matchRarity, final boolean includeBasicLands) {
        Multimap<Player, Card> anteed = ArrayListMultimap.create();

        if (matchRarity) {
            boolean onePlayerHasTimeShifted = false;

            List<CardRarity> validRarities = new ArrayList<>(Arrays.asList(CardRarity.values()));
            for (final Player player : getPlayers()) {
                final Set<CardRarity> playerRarity = getValidRarities(player.getCardsIn(ZoneType.Library));
                if (!onePlayerHasTimeShifted) {
                    onePlayerHasTimeShifted = playerRarity.contains(CardRarity.Special);
                }
                validRarities.retainAll(playerRarity);
            }

            if (validRarities.size() == 0) { //If no possible rarity matches were found, use the original method to choose antes
                for (Player player : getPlayers()) {
                    chooseRandomCardsForAnte(player, anteed, includeBasicLands);
                }
                return anteed;
            }

            //If possible, don't ante basic lands (unless the option to include them is enabled)
            if (!includeBasicLands) {
                if (validRarities.size() > 1) {
                    validRarities.remove(CardRarity.BasicLand);
                } else if (validRarities.size() == 1 && validRarities.get(0) == CardRarity.BasicLand) {
                    for (Player player : getPlayers()) {
                        chooseRandomCardsForAnte(player, anteed, includeBasicLands);
                    }
                    return anteed;
                }
            }

            if (validRarities.contains(CardRarity.Special)) {
                onePlayerHasTimeShifted = false;
            }

            CardRarity anteRarity = validRarities.get(MyRandom.getRandom().nextInt(validRarities.size()));

            System.out.println("Rarity chosen for ante: " + anteRarity.name());

            for (final Player player : getPlayers()) {
                CardCollection library = new CardCollection(player.getCardsIn(ZoneType.Library));
                CardCollection toRemove = new CardCollection();

                //Remove all cards that aren't of the chosen rarity
                for (Card card : library) {
                    if (onePlayerHasTimeShifted && card.getRarity() == CardRarity.Special) {
                        //Since Time Shifted cards don't have a traditional rarity, they're wildcards
                        continue;
                    } else if (anteRarity == CardRarity.MythicRare || anteRarity == CardRarity.Rare) {
                        //Rare and Mythic Rare cards are considered the same rarity, just as in booster packs
                        //Otherwise it's possible to never lose Mythic Rare cards if you choose opponents carefully
                        //It also lets you win Mythic Rare cards when you don't have any to ante
                        if (card.getRarity() != CardRarity.MythicRare && card.getRarity() != CardRarity.Rare) {
                            toRemove.add(card);
                        }
                    } else {
                        if (card.getRarity() != anteRarity) {
                            toRemove.add(card);
                        }
                    }
                }

                library.removeAll(toRemove);

                if (library.size() > 0) { //Make sure that matches were found. If not, use the original method to choose antes
                    Card ante = library.get(MyRandom.getRandom().nextInt(library.size()));
                    anteed.put(player, ante);
                } else {
                    chooseRandomCardsForAnte(player, anteed, includeBasicLands);
                }
            }
        }
        else {
            for (Player player : getPlayers()) {
                chooseRandomCardsForAnte(player, anteed, includeBasicLands);
            }
        }
        return anteed;
    }

    private void chooseRandomCardsForAnte(final Player player, final Multimap<Player, Card> anteed, final boolean includeBasicLands) {
        final CardCollectionView lib = player.getCardsIn(ZoneType.Library);
        if (includeBasicLands) {
            Card ante = Aggregates.random(lib);
            if (ante != null) {
                anteed.put(player, ante);
            }
            return;
        }
        Predicate<Card> goodForAnte = CardPredicates.BASIC_LANDS.negate();
        Card ante = Aggregates.random(IterableUtil.filter(lib, goodForAnte));
        if (ante == null) {
            fireEvent(new GameEventAddLog(GameLogEntryType.ANTE, "Only basic lands found. Will ante one of them"));
            ante = Aggregates.random(lib);
        }
        anteed.put(player, ante);
    }

    private static Set<CardRarity> getValidRarities(final Iterable<Card> cards) {
        final Set<CardRarity> rarities = new HashSet<>();
        for (final Card card : cards) {
            if (card.getRarity() == CardRarity.Rare || card.getRarity() == CardRarity.MythicRare) {
                //Since both rare and mythic rare are considered the same, adding both rarities
                //massively increases the odds chances of the game picking rare cards to ante.
                //This is a little unfair, so we add just one of the two.
                rarities.add(CardRarity.Rare);
            } else {
                rarities.add(card.getRarity());
            }
        }
        return rarities;
    }

    public void clearCaches() {
        azViewAnchored = false;
        lastStateBattlefield.clear();
        lastStateGraveyard.clear();
        //playerCache.clear();
    }

    // Does the player control any cards that care about the order of cards in the graveyard?
    public boolean isGraveyardOrdered(final Player p) {
        for (Card c : p.getAllCards()) {
            if (c.hasSVar("NeedsOrderedGraveyard")) {
                return true;
            } else if (c.getOriginalState(CardStateName.Original).hasSVar("NeedsOrderedGraveyard")) {
                return true;
            }
        }
        for (Card c : p.getOpponents().getCardsIn(ZoneType.Battlefield)) {
            // Bone Dancer is important when an opponent has it active on the battlefield
            if ("opponent".equalsIgnoreCase(c.getSVar("NeedsOrderedGraveyard"))) {
                return true;
            }
        }
        return false;
    }

    public Player getControlVote() {
        Player result = null;
        long maxValue = 0;
        for (Player p : getPlayers()) {
            Long v = p.getHighestControlVote();
            if (v != null && v > maxValue) {
                maxValue = v;
                result = p;
            }
        }
        return result;
    }

    public void incPiledGuessedSA() {
        numPiledGuessedSA++;
    }
    public int getNumPiledGuessedSA() {
        return numPiledGuessedSA;
    }
    public void resetNumPiledGuessedSA() {
        numPiledGuessedSA = 0;
    }

    /**
     * AZ BRIDGE PATCH: cleanup resets each card's per-turn activation counts, and Forge did it by walking every card in
     * the game -- building every lazy library of a game copy on the way. Only a card that activated something this turn
     * holds any (Card.addAbilityActivated / addPlaneswalkerAbilityActivated note it here, and a game copy notes the copies
     * that came over holding some), so cleanup resets those. -Daz.cleanupaudit checks every built card afterwards.
     */
    public static final boolean AZ_CLEANUP_AUDIT = forge.azbridge.AzFlags.on("cleanupaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_CLEANUP_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_CLEANUP_MISSED = new java.util.concurrent.atomic.AtomicLong();
    public final java.util.Set<Card> azActivatedThisTurn =
            java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());

    public void azNoteActivated(final Card c) {
        azActivatedThisTurn.add(c);
        forge.azbridge.LegalMoves.azLegalCardChanged(this, c);   // an activation count moved
    }

    public void onCleanupPhase() {
        resetNumPiledGuessedSA();
        clearLeftBattlefieldThisTurn();
        clearLeftGraveyardThisTurn();
        clearCounterAddedThisTurn();
        clearCounterRemovedThisTurn();
        clearGlobalDamageHistory();
        // some cards need this info updated even after a player lost, so don't skip them
        for (Player player : getRegisteredPlayers()) {
            player.onCleanupPhase();
        }
        for (final Card c : getCardsIncludePhasingIn(ZoneType.Battlefield)) {
            c.onCleanupPhase(getPhaseHandler().getPlayerTurn());
        }
        for (final Card card : azActivatedThisTurn) {
            card.resetActivationsPerTurn();
        }
        azActivatedThisTurn.clear();
        if (AZ_CLEANUP_AUDIT) {
            AZ_CLEANUP_AUDITED.incrementAndGet();
            for (final Card card : azCardsInGameBuilt()) {
                if (card.azHasTurnActivations() && AZ_CLEANUP_MISSED.incrementAndGet() <= 10) {
                    System.out.println("[cleanupset] MISSED " + card + " in " + card.getZone());
                    System.out.flush();
                }
            }
        }
    }

    public void addCounterAddedThisTurn(Player putter, CounterType cType, Card card, Integer value) {
        if (putter == null || card == null || value <= 0) {
            return;
        }
        List<Pair<Card, Integer>> result = countersAddedThisTurn.get(cType, putter);
        if (result == null) {
            result = Lists.newArrayList();
            countersAddedThisTurn.put(cType, putter, result);
        }
        result.add(Pair.of(CardCopyService.getLKICopy(card), value));
    }

    public int getCounterAddedThisTurn(CounterType cType, String validPlayer, String validCard, Card source, Player sourceController, CardTraitBase ctb) {
        int result = 0;
        Set<CounterType> types;
        if (cType == null) {
            types = countersAddedThisTurn.rowKeySet();
        } else if (!countersAddedThisTurn.containsRow(cType)) {
            return result;
        } else {
            types = Sets.newHashSet(cType);
        }
        for (CounterType type : types) {
            for (Map.Entry<Player, List<Pair<Card, Integer>>> e : countersAddedThisTurn.row(type).entrySet()) {
                if (e.getKey().isValid(validPlayer.split(","), sourceController, source, ctb)) {
                    for (Pair<Card, Integer> p : e.getValue()) {
                        if (p.getKey().isValid(validCard.split(","), sourceController, source, ctb)) {
                            result += p.getValue();
                        }
                    }
                }
            }
        }
        return result;
    }
    public int getCounterAddedThisTurn(CounterType cType, Card card) {
        int result = 0;
        Set<CounterType> types;
        if (cType == null) {
            types = countersAddedThisTurn.rowKeySet();
        } else if (!countersAddedThisTurn.containsRow(cType)) {
            return result;
        } else {
            types = Sets.newHashSet(cType);
        }
        for (CounterType type : types) {
            for (List<Pair<Card, Integer>> l : countersAddedThisTurn.row(type).values()) {
                for (Pair<Card, Integer> p : l) {
                    if (p.getKey().equalsWithGameTimestamp(card)) {
                        result += p.getValue();
                    }
                }
            }
        }
        return result;
    }

    public void clearCounterAddedThisTurn() {
        countersAddedThisTurn.clear();
    }

    public void addCounterRemovedThisTurn(CounterType cType, Card card, Integer value) {
        countersRemovedThisTurn.put(cType, Pair.of(CardCopyService.getLKICopy(card), value));
    }
    public void addCounterRemovedThisTurn(CounterType cType, Player player, Integer value) {
        countersRemovedThisTurn.put(cType, Pair.of(player, value));
    }

    public int getCounterRemovedThisTurn(CounterType cType, String valid, Card source, Player sourceController, CardTraitBase ctb) {
        int result = 0;
        for (Pair<GameEntity, Integer> p : countersRemovedThisTurn.get(cType)) {
            if (p.getKey().isValid(valid.split(","), sourceController, source, ctb)) {
                result += p.getValue();
            }
        }
        return result;
    }

    public void clearCounterRemovedThisTurn() {
        countersRemovedThisTurn.clear();
    }

    /**
     * Gets the damage instances done this turn.
     * @param isCombat if true only combat damage matters, pass null for both
     * @param anyIsEnough if true returns early once result has an entry
     * @param validSourceCard
     * @param validTargetEntity
     * @param source
     * @param sourceController
     * @param ctb
     * @return List<Integer> for each source
     */
    public List<Integer> getDamageDoneThisTurn(Boolean isCombat, boolean anyIsEnough, String validSourceCard, String validTargetEntity, Card source, Player sourceController, CardTraitBase ctb) {
        final List<Integer> dmgList = Lists.newArrayList();
        for (CardDamageHistory cdh : globalDamageHistory) {
            int dmg = cdh.getDamageDoneThisTurn(isCombat, anyIsEnough, validSourceCard, validTargetEntity, source, sourceController, ctb);
            if (dmg == 0) {
                continue;
            }

            dmgList.add(dmg);

            if (anyIsEnough) {
                break;
            }
        }

        return dmgList;
    }

    public int getSingleMaxDamageDoneThisTurn() {
        return globalDamageHistory.stream().flatMap(cdh -> cdh.getAllDmgInstances().stream()).
                mapToInt(dmg -> dmg.getLeft()).max().orElse(0);
    }

    public void addGlobalDamageHistory(CardDamageHistory cdh, Pair<Integer, Boolean> dmg, Card source, GameEntity target) {
        globalDamageHistory.add(cdh);
        damageThisTurnLKI.put(dmg, Pair.of(source, target));
    }
    public void clearGlobalDamageHistory() {
        globalDamageHistory.clear();
        damageThisTurnLKI.clear();
    }

    public Pair<Card, GameEntity> getDamageLKI(Pair<Integer, Boolean> dmg) {
        return damageThisTurnLKI.get(dmg);
    }

    public Card getTopLibForPlayer(Player P) {
        return topLibsCast.get(P);
    }
    public void setTopLibsCast() {
        for (Player p : getPlayers()) {
            topLibsCast.put(p, p.getTopXCardsFromLibrary(1).isEmpty() ? null : p.getTopXCardsFromLibrary(1).get(0));
        }
    }
    public void clearTopLibsCast(SpellAbility sa) {
        // if nothing left to pay
        if (sa.getActivatingPlayer().getPaidForSA() == null) {
            topLibsCast.clear();
            for (Card c : facedownWhileCasting.keySet()) {
                // maybe it was discarded as payment?
                if (c.isInZone(ZoneType.Hand)) {
                    c.forceTurnFaceUp();

                    // If an effect allows or instructs a player to reveal the card as it’s being drawn,
                    // it’s revealed after the spell becomes cast or the ability becomes activated.
                    final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(c);
                    runParams.put(AbilityKey.Number, facedownWhileCasting.get(c));
                    runParams.put(AbilityKey.Player, c.getOwner());
                    runParams.put(AbilityKey.CanReveal, true);
                    // need to hold trigger to clear list first
                    getTriggerHandler().runTrigger(TriggerType.Drawn, runParams, true);
                }
            }
            facedownWhileCasting.clear();
        }
    }
    public void addFacedownWhileCasting(Card c, int numDrawn) {
        facedownWhileCasting.put(c, numDrawn);
    }

    public boolean isDay() {
        return this.daytime != null && this.daytime == false;
    }
    public boolean isNight() {
        return this.daytime != null && this.daytime == true;
    }
    public boolean isNeitherDayNorNight() {
        return this.daytime == null;
    }

    public Boolean getDayTime() {
        return this.daytime;
    }
    public void setDayTime(Boolean value) {
        if (StaticAbilityCantChangeDayTime.cantChangeDay(this, value)) {
            return;
        }
        Boolean previous = this.daytime;
        this.daytime = value;

        if (previous != null && value != null && previous != value) {
            Map<AbilityKey, Object> params = AbilityKey.newMap();
            this.getTriggerHandler().runTrigger(TriggerType.DayTimeChanges, params, false);
        }
        if (!isNeitherDayNorNight())
            fireEvent(new GameEventDayTimeChanged(isDay()));
    }

    public boolean isVoid() {
        return getLeftBattlefieldThisTurn().stream().anyMatch(c -> !c.isLand()) ||
                getStack().getSpellsCastThisTurn().stream().anyMatch(SpellAbility::isWarp);
    }

    public int getAITimeout() {
        return AI_TIMEOUT;
    }
    public boolean canUseTimeout() {
        return AI_CAN_USE_TIMEOUT;
    }
}
