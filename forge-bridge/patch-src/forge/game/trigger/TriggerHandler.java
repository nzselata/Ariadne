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
package forge.game.trigger;

import java.util.*;

import com.google.common.collect.*;

import forge.game.CardTraitBase;
import forge.game.CardTraitPredicates;
import forge.game.Game;
import forge.game.IHasSVars;
import forge.game.ability.AbilityFactory;
import forge.game.ability.AbilityKey;
import forge.game.ability.AbilityUtils;
import forge.game.card.*;
import forge.game.player.Player;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.SpellAbility;
import forge.game.staticability.StaticAbilityDisableTriggers;
import forge.game.staticability.StaticAbilityPanharmonicon;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;
import forge.util.FileSection;
import io.sentry.Breadcrumb;
import io.sentry.Sentry;

public class TriggerHandler {
    private final Set<TriggerType> suppressedModes = EnumSet.noneOf(TriggerType.class);
    private boolean allSuppressed = false;
    private final AzModeList activeTriggers = new AzModeList();

    // ---- AZ BRIDGE PATCH: the active list by mode ----
    /*
     * The active list keeps, as it is changed, its triggers per mode (in the list's own order) and a count per trigger id.
     * An event reads its mode's triggers and a registration its id's count; neither walks the list. Every change to the
     * list goes through these overrides; the methods not overridden here are never called on it.
     */
    public static final java.util.concurrent.atomic.AtomicLong AZ_TM_READS = new java.util.concurrent.atomic.AtomicLong(),
            AZ_TM_VISITED = new java.util.concurrent.atomic.AtomicLong(), AZ_TM_MIDINSERT = new java.util.concurrent.atomic.AtomicLong();

    static final class AzModeList extends ArrayList<Trigger> {
        private final java.util.EnumMap<TriggerType, ArrayList<Trigger>> byMode = new java.util.EnumMap<>(TriggerType.class);
        private final java.util.HashMap<Integer, Integer> ids = new java.util.HashMap<>();
        /** the list's order (its walk keys), so a trigger is placed in its mode's list by binary search. */
        java.util.Comparator<Trigger> order;

        /** The first place in {@code l} whose trigger sorts after {@code t} (ties: after them). */
        private int placeOf(final ArrayList<Trigger> l, final Trigger t) {
            int lo = 0, hi = l.size();
            while (lo < hi) {
                final int mid = (lo + hi) >>> 1;
                if (order.compare(l.get(mid), t) <= 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }

        private ArrayList<Trigger> of(final Trigger t) {
            return byMode.computeIfAbsent(t.getMode(), k -> new ArrayList<>());
        }

        List<Trigger> mode(final TriggerType m) {
            final ArrayList<Trigger> l = byMode.get(m);
            return l == null ? java.util.Collections.emptyList() : l;
        }

        boolean hasId(final int id) {
            return ids.containsKey(id);
        }

        /** Structural changes so far (a copy holding this list maps it only if this has not moved). */
        int azMods() {
            return modCount;
        }

        private void counted(final Trigger t, final int d) {
            ids.merge(t.getId(), d, (a, b) -> a + b == 0 ? null : a + b);
        }

        private static void removeIdentity(final List<Trigger> l, final Trigger t) {
            for (int i = 0; i < l.size(); i++) {
                if (l.get(i) == t) {
                    l.remove(i);
                    return;
                }
            }
        }

        @Override
        public boolean add(final Trigger t) {
            super.add(t);
            of(t).add(t);
            counted(t, 1);
            return true;
        }

        @Override
        public void add(final int i, final Trigger t) {
            super.add(i, t);
            counted(t, 1);
            final ArrayList<Trigger> l = of(t);
            if (order != null) {
                l.add(placeOf(l, t), t);
                return;
            }
            // its place among its mode: before the next trigger of its mode that follows it in the list
            for (int j = i + 1; j < size(); j++) {
                final Trigger n = get(j);
                if (n.getMode() == t.getMode()) {
                    AZ_TM_MIDINSERT.incrementAndGet();
                    for (int k = 0; k < l.size(); k++) {
                        if (l.get(k) == n) {
                            l.add(k, t);
                            return;
                        }
                    }
                }
            }
            l.add(t);
        }

        @Override
        public boolean addAll(final java.util.Collection<? extends Trigger> c) {
            for (final Trigger t : c) {
                add(t);
            }
            return !c.isEmpty();
        }

        @Override
        public Trigger remove(final int i) {
            final Trigger t = super.remove(i);
            final ArrayList<Trigger> l = of(t);
            if (order != null) {
                // the triggers sorting with it end at placeOf: search back from there for it
                for (int k = placeOf(l, t) - 1; k >= 0; k--) {
                    if (l.get(k) == t) {
                        l.remove(k);
                        counted(t, -1);
                        return t;
                    }
                    if (order.compare(l.get(k), t) != 0) {
                        break;
                    }
                }
                AZ_TM_MIDINSERT.incrementAndGet();   // not at its key's place: found by the walk (counted)
            }
            removeIdentity(l, t);
            counted(t, -1);
            return t;
        }

        @Override
        public boolean remove(final Object o) {
            final int i = indexOf(o);
            if (i < 0) {
                return false;
            }
            remove(i);
            return true;
        }

        @Override
        public boolean removeAll(final java.util.Collection<?> c) {
            boolean any = false;
            for (int i = size() - 1; i >= 0; i--) {
                if (c.contains(get(i))) {
                    remove(i);
                    any = true;
                }
            }
            return any;
        }

        @Override
        public void clear() {
            super.clear();
            byMode.clear();
            ids.clear();
        }

        @Override
        public Trigger set(final int i, final Trigger t) {
            throw new UnsupportedOperationException("-Daz.trigmodes: set on the active list");
        }

        @Override
        public boolean removeIf(final java.util.function.Predicate<? super Trigger> p) {
            throw new UnsupportedOperationException("-Daz.trigmodes: removeIf on the active list");
        }

        @Override
        public boolean retainAll(final java.util.Collection<?> c) {
            throw new UnsupportedOperationException("-Daz.trigmodes: retainAll on the active list");
        }

        @Override
        public boolean addAll(final int i, final java.util.Collection<? extends Trigger> c) {
            throw new UnsupportedOperationException("-Daz.trigmodes: addAll at an index on the active list");
        }

        @Override
        public java.util.Iterator<Trigger> iterator() {
            final java.util.Iterator<Trigger> it = super.iterator();
            return new java.util.Iterator<>() {
                public boolean hasNext() {
                    return it.hasNext();
                }

                public Trigger next() {
                    return it.next();
                }
            };   // no remove(): every change goes through the overrides
        }
    }

    /**
     * Whether an event of {@code mode} could fire anything: an active trigger of the mode (the list's own
     * per-mode count) or a delayed one (that list is short). With none, the event's pass over the triggers does nothing.
     */
    public boolean azAnyOfMode(final TriggerType mode) {
        azEnsureSeeded();
        if (!activeTriggers.mode(mode).isEmpty()) {
            return true;
        }
        for (final Trigger t : delayedTriggers) {
            if (t.getMode() == mode) {
                return true;
            }
        }
        return false;
    }

    /** The active triggers an event of {@code mode} can fire, in the list's order. */
    private List<Trigger> azMode(final TriggerType mode) {
        AZ_TM_READS.incrementAndGet();
        final List<Trigger> l = activeTriggers.mode(mode);
        AZ_TM_VISITED.addAndGet(l.size());
        return l;
    }
    // ---- END AZ BRIDGE PATCH ----

    private final List<Trigger> delayedTriggers = new ArrayList<>();
    private final List<Trigger> thisTurnDelayedTriggers = new ArrayList<>();
    private final ListMultimap<Player, Trigger> playerDefinedDelayedTriggers = ArrayListMultimap.create();
    private final List<TriggerWaiting> waitingTriggers = new ArrayList<>();
    private final Game game;

    public TriggerHandler(final Game gameState) {
        game = gameState;
    }

    public final void registerDelayedTrigger(final Trigger trig) {
        delayedTriggers.add(trig);
    }

    public final void clearDelayedTrigger() {
        delayedTriggers.clear();
    }

    public final void registerThisTurnDelayedTrigger(final Trigger trig) {
        thisTurnDelayedTriggers.add(trig);
        delayedTriggers.add(trig);
    }

    public final void clearThisTurnDelayedTrigger() {
        delayedTriggers.removeAll(thisTurnDelayedTriggers);
        thisTurnDelayedTriggers.clear();
    }

    public final void clearDelayedTrigger(final Card card) {
        final List<Trigger> deltrigs = new ArrayList<>(delayedTriggers);

        for (final Trigger trigger : deltrigs) {
            if (trigger.getHostCard().equals(card)) {
                delayedTriggers.remove(trigger);
            }
        }
    }

    public final void registerPlayerDefinedDelayedTrigger(final Player player, final Trigger trig) {
        playerDefinedDelayedTriggers.put(player, trig);
    }

    public final void clearPlayerDefinedDelayedTrigger() {
        playerDefinedDelayedTriggers.clear();
    }

    public final void handlePlayerDefinedDelTriggers(final Player player) {
        final List<Trigger> playerTriggers = playerDefinedDelayedTriggers.removeAll(player);
        playerTriggers.stream().filter(CardTraitPredicates.hasParam("ThisTurn")).forEach(thisTurnDelayedTriggers::add);
        delayedTriggers.addAll(playerTriggers);
    }

    public final void suppressMode(final TriggerType mode) {
        suppressedModes.add(mode);
    }

    public final void setSuppressAllTriggers(final boolean suppress) {
        allSuppressed = suppress;
    }

    public final void clearSuppression(final TriggerType mode) {
        suppressedModes.remove(mode);
    }
    public boolean isTriggerSuppressed(final TriggerType mode) {
        return allSuppressed || suppressedModes.contains(mode);
    }

    public static Trigger parseTrigger(final String trigParse, final Card host, final boolean intrinsic) {
        return parseTrigger(trigParse, host, intrinsic, host.getCurrentState());
    }

    public static Trigger parseTrigger(final String trigParse, final Card host, final boolean intrinsic, final IHasSVars sVarHolder) {
        try {
            final Map<String, String> mapParams = TriggerHandler.parseParams(trigParse);
            return TriggerHandler.parseTrigger(mapParams, host, intrinsic, sVarHolder);
        } catch (Exception e) {
            String msg = "TriggerHandler:parseTrigger failed to parse";

            Breadcrumb bread = new Breadcrumb(msg);
            bread.setData("Card", host.getName());
            bread.setData("Trigger", trigParse);
            Sentry.addBreadcrumb(bread);

            //rethrow
            throw new RuntimeException("Error in Trigger for Card: " + host.getName(), e);
        }
    }

    public static Trigger parseTrigger(final Map<String, String> mapParams, final Card host, final boolean intrinsic, final IHasSVars sVarHolder) {
        Trigger result;

        try {
            final TriggerType type = TriggerType.smartValueOf(mapParams.get("Mode"));
            result = type.createTrigger(mapParams, host, intrinsic);
            if (sVarHolder != null) {
                result.ensureAbility(sVarHolder);

                if (sVarHolder instanceof CardState) {
                    result.setCardState((CardState)sVarHolder);
                } else if (sVarHolder instanceof CardTraitBase) {
                    result.setCardState(((CardTraitBase)sVarHolder).getCardState());
                }
            }
        } catch (Exception e) {
            String msg = "TriggerHandler:parseTrigger failed to parse";

            Breadcrumb bread = new Breadcrumb(msg);
            bread.setData("Card", host.getName());
            bread.setData("Params", mapParams.toString());
            Sentry.addBreadcrumb(bread);

            //rethrow
            throw new RuntimeException("Error in Trigger for Card: " + host.getName(), e);
        }

        return result;
    }

    private static Map<String, String> parseParams(final String trigParse) {
        if (trigParse.length() == 0) {
            throw new RuntimeException("TriggerFactory : registerTrigger -- trigParse too short");
        }

        return FileSection.parseToMap(trigParse, FileSection.DOLLAR_SIGN_KV_SEPARATOR);
    }

    /** are triggers queued for the next state-based check to collect and run? */
    public boolean azHasWaiting() {
        return !waitingTriggers.isEmpty();
    }

    public void collectTriggerForWaiting() {
        azEnsureSeeded();
        for (final TriggerWaiting wt : waitingTriggers) {
            if (wt.getTriggers() != null)
                continue;

            // TODO we don't seem to handle Static ones from this,
            // so they shouldn't be checked for performance in the first place
            wt.setTriggers(getActiveTrigger(wt.getMode(), wt.getParams()));
        }
    }

    public final void resetActiveTriggers() {
        azEnsureSeeded();
        resetActiveTriggers(true, null);
    }
    // ================= AZ BRIDGE PATCH: the maintained list's audits compare in order ============
    private static boolean azSameOrder(final List<Trigger> a, final List<Trigger> b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (int i = 0; i < a.size(); i++) {
            if (a.get(i) != b.get(i)) {
                return false;
            }
        }
        return true;
    }
    // ================= END AZ BRIDGE PATCH ======================================================

    // ================= AZ BRIDGE PATCH: the maintained active list ===============================
    //
    // The active list MAINTAINED. The stock reset clears it and visits every trigger carrier in every zone; here a reset
    // re-tests only the triggers whose activity can have moved: those of the cards a change named (a card moved, its
    // traits changed, Forge registered or cleared its triggers directly), the phase-gated ones when the phase key moved,
    // the state ("Always") ones (the stack decides them), and inbound tokens'. The list is kept in the stock walk's
    // order by a key per trigger (player, zone in walk order, the card's place in its zone's carrier list, the trigger's
    // place on the card), so a reset yields the list the walk would. A look-back reset drops the look-back triggers of
    // the cards in play its snapshot lacks, as the walk skips them. -Daz.mtriggersaudit runs the stock walk beside every
    // reset and compares the two lists element by element, in order.
    public static final boolean AZ_MTRIG_AUDIT = forge.azbridge.AzFlags.on("mtriggersaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_MT_RESETS = new java.util.concurrent.atomic.AtomicLong(),
            AZ_MT_RETESTED = new java.util.concurrent.atomic.AtomicLong(), AZ_MT_BUILDS = new java.util.concurrent.atomic.AtomicLong(),
            AZ_MT_AUDITED = new java.util.concurrent.atomic.AtomicLong(), AZ_MT_WRONG = new java.util.concurrent.atomic.AtomicLong(),
            AZ_MT_SKIPPED = new java.util.concurrent.atomic.AtomicLong(), AZ_MT_FORCED = new java.util.concurrent.atomic.AtomicLong();
    private final java.util.IdentityHashMap<Trigger, long[]> azKey = new java.util.IdentityHashMap<>();
    private final java.util.HashMap<Integer, java.util.ArrayList<Trigger>> azByHost = new java.util.HashMap<>();
    private final java.util.HashMap<Integer, Trigger> azById = new java.util.HashMap<>();
    private final java.util.HashSet<Integer> azPending = new java.util.HashSet<>();
    /** Hosts re-tested at the next reset whatever their signature (phase, state triggers, look-back, direct registration). */
    private final java.util.HashSet<Integer> azForce = new java.util.HashSet<>();
    /** Each re-tested host's object, zone, controller and trait version, as last re-tested. */
    private final java.util.HashMap<Integer, Object[]> azSig = new java.util.HashMap<>();
    /** The phase-gated and the state ("Always") triggers of the tested hosts, active or not, each with its key and host id:
     *  a phase move or a reset toggles these alone, never re-reading a host. */
    private final java.util.IdentityHashMap<Trigger, Object[]> azPhaseTrig = new java.util.IdentityHashMap<>(),
            azAlwaysTrig = new java.util.IdentityHashMap<>();
    private final java.util.HashMap<Integer, java.util.ArrayList<Trigger>> azGatedByHost = new java.util.HashMap<>();
    private final java.util.HashSet<Integer> azPhaseHosts = new java.util.HashSet<>(), azAlwaysHosts = new java.util.HashSet<>(),
            azInbound = new java.util.HashSet<>();
    private final java.util.Set<Trigger> azAdhoc = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    private final java.util.Set<Trigger> azLookBack = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    private boolean azMtBuilt;
    private long azPhaseKey = Long.MIN_VALUE;
    /**
     * the phase-gated triggers by what phasesCheck reads of the phase handler: each phase a trigger admits,
     * the active player, the turn number, the first-upkeep and first-combat flags, the main-phase count. A phase move
     * toggles the triggers reading what moved, never all of them.
     */
    private final java.util.EnumMap<forge.game.phase.PhaseType, java.util.Set<Trigger>> azBkPhase =
            new java.util.EnumMap<>(forge.game.phase.PhaseType.class);
    private final java.util.Set<Trigger> azBkPlayer = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>()),
            azBkTurn = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>()),
            azBkFlags = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>()),
            azBkMain = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    /** The phase handler's values at the last reset: phase ordinal, turn, active player index, main count, flags. */
    private long[] azPhaseWas;

    private long[] azPhaseNow() {
        final forge.game.phase.PhaseHandler ph = game.getPhaseHandler();
        if (ph == null) {
            return new long[]{-1, 0, -1, 0, 0};
        }
        return new long[]{ph.getPhase() == null ? -1 : ph.getPhase().ordinal(), ph.getTurn(),
                ph.getPlayerTurn() == null ? -1 : game.getPlayers().indexOf(ph.getPlayerTurn()), ph.getNumMain(),
                (ph.isFirstUpkeep() ? 1 : 0) | (ph.isFirstUpkeepThisGame() ? 2 : 0) | (ph.isFirstCombat() ? 4 : 0)};
    }

    private void azPhasePut(final Trigger t, final Object[] e) {
        azPhaseTrig.put(t, e);
        final java.util.Set<forge.game.phase.PhaseType> ps = t.azValidPhases();
        if (ps != null) {
            for (final forge.game.phase.PhaseType p : ps) {
                azBkPhase.computeIfAbsent(p, k -> java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>())).add(t);
            }
        }
        if (t.hasParam("PlayerTurn") || t.hasParam("NotPlayerTurn") || t.hasParam("OpponentTurn")) {
            azBkPlayer.add(t);
        }
        if (t.hasParam("TurnCount")) {
            azBkTurn.add(t);
        }
        if (t.hasParam("FirstUpkeep") || t.hasParam("FirstUpkeepThisGame") || t.hasParam("FirstCombat")) {
            azBkFlags.add(t);
        }
        if (t.hasParam("PhaseCount")) {
            azBkMain.add(t);
        }
    }

    private void azPhaseRemove(final Trigger t) {
        if (azPhaseTrig.remove(t) == null) {
            return;
        }
        final java.util.Set<forge.game.phase.PhaseType> ps = t.azValidPhases();
        if (ps != null) {
            for (final forge.game.phase.PhaseType p : ps) {
                final java.util.Set<Trigger> b = azBkPhase.get(p);
                if (b != null) {
                    b.remove(t);
                }
            }
        }
        azBkPlayer.remove(t);
        azBkTurn.remove(t);
        azBkFlags.remove(t);
        azBkMain.remove(t);
    }

    private void azPhaseClear() {
        azPhaseTrig.clear();
        azBkPhase.clear();
        azBkPlayer.clear();
        azBkTurn.clear();
        azBkFlags.clear();
        azBkMain.clear();
    }

    /** trigger ids whose "already on the stack" answer moved since the last reset (MagicStack). */
    private final java.util.HashSet<Integer> azStateDirty = new java.util.HashSet<>();
    /** The state ("Always") triggers of the tested hosts by trigger id: a stack change toggles its id's alone. */
    private final java.util.HashMap<Integer, java.util.ArrayList<Trigger>> azAlwaysById = new java.util.HashMap<>();

    /** The stack started or stopped holding an entry this trigger id sources. */
    public void azStateFlip(final int id) {
        azStateDirty.add(id);
    }

    private void azAlwaysPut(final Trigger t, final Object[] e) {
        if (azAlwaysTrig.put(t, e) == null) {
            azAlwaysById.computeIfAbsent(t.getId(), k -> new java.util.ArrayList<>()).add(t);
        }
    }

    private void azAlwaysRemove(final Trigger t) {
        if (azAlwaysTrig.remove(t) != null) {
            final java.util.ArrayList<Trigger> l = azAlwaysById.get(t.getId());
            if (l != null) {
                l.remove(t);
                if (l.isEmpty()) {
                    azAlwaysById.remove(t.getId());
                }
            }
        }
    }

    /** Re-test this card's triggers at the next reset whatever its signature (its zone's walk order was read again). */
    public void azForceRetest(final int id) {
        azForce.add(id);
        AZ_MT_WHY[2].incrementAndGet();
    }
    /** Forced re-tests by source: phase hosts, state-trigger hosts, zone carrier resets, direct registration. */
    public static final java.util.concurrent.atomic.AtomicLong[] AZ_MT_WHY = {new java.util.concurrent.atomic.AtomicLong(),
            new java.util.concurrent.atomic.AtomicLong(), new java.util.concurrent.atomic.AtomicLong(),
            new java.util.concurrent.atomic.AtomicLong()};
    public static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> AZ_MT_SEED_WHY =
            new java.util.concurrent.ConcurrentHashMap<>();

    public static String azMtReport() {
        return String.format("MAINTAINED TRIGGERS: %,d resets, %,d hosts re-tested, %,d named "
                + "hosts unchanged (not re-tested), %,d whole builds (a game's first reset) | audit: %,d resets compared with the "
                + "stock walk, %,d DIFFER (MUST be 0) | %,d forced hosts | "
                + "copies: %,d took the live list, %,d did not map %s | forced by phase %,d, state %,d, zone reset %,d, direct %,d",
                AZ_MT_RESETS.get(), AZ_MT_RETESTED.get(), AZ_MT_SKIPPED.get(), AZ_MT_BUILDS.get(), AZ_MT_AUDITED.get(), AZ_MT_WRONG.get(),
                AZ_MT_FORCED.get(),
                AZ_MT_SEEDED.get(), AZ_MT_SEED_FAILED.get(), AZ_MT_SEED_WHY, AZ_MT_WHY[0].get(), AZ_MT_WHY[1].get(),
                AZ_MT_WHY[2].get(), AZ_MT_WHY[3].get());
    }

    private static boolean azPhaseGated(final Trigger t) {
        return t.azPhaseGated();
    }

    private long azPhaseKeyNow() {
        final forge.game.phase.PhaseHandler ph = game.getPhaseHandler();
        if (ph == null) {
            return 0L;
        }
        long h = ph.getPhase() == null ? -1 : ph.getPhase().ordinal();
        h = h * 1000003L + ph.getTurn();
        h = h * 1000003L + (ph.getPlayerTurn() == null ? -1 : game.getPlayers().indexOf(ph.getPlayerTurn()));
        h = h * 1000003L + ph.getNumMain();
        h = h * 1000003L + ((ph.isFirstUpkeep() ? 1 : 0) | (ph.isFirstUpkeepThisGame() ? 2 : 0) | (ph.isFirstCombat() ? 4 : 0));
        return h;
    }

    /** isTriggerActive without the "already active" test (the maintained list keeps one per id by walk order). */
    private boolean azActiveNow(final Trigger t) {
        if (!t.phasesCheck(game) || t.isSuppressed()) {
            return false;
        }
        if (TriggerType.Always.equals(t.getMode()) && game.getStack().hasStateTrigger(t.getId())) {
            return false;
        }
        return t.getSpawningAbility() != null || t.zonesCheck(game.getZoneOf(t.getHostCard()));
    }

    private static int azCompare(final long[] a, final long[] b) {
        for (int i = 0; i < a.length; i++) {
            if (a[i] != b[i]) {
                return Long.compare(a[i], b[i]);
            }
        }
        return 0;
    }

    /** The walk's place of a card's zone: player, then the zone's rank in azVisitCarriers' order; null when not walked. */
    private long[] azZonePlace(final Zone z) {
        if (z == null) {
            return null;
        }
        final java.util.List<Player> ps = game.getPlayers();
        if (z.is(ZoneType.Stack)) {
            return new long[]{ps.size(), 0};
        }
        final int pi = ps.indexOf(z.getPlayer());
        if (pi < 0) {
            return null;
        }
        final ZoneType zt = z.getZoneType();
        final int rank;
        switch (zt) {
            case Graveyard: rank = 0; break;
            case Hand: rank = 1; break;
            case Library: rank = 2; break;
            case Battlefield: rank = 3; break;
            case Exile: rank = 4; break;
            default:
                int ci = -1, k = 0;
                for (final ZoneType x : ZoneType.PART_OF_COMMAND_ZONE) {   // EnumSet: azVisitCarriers' (ordinal) order
                    if (x == zt) {
                        ci = k;
                        break;
                    }
                    k++;
                }
                if (ci < 0) {
                    return null;
                }
                rank = 5 + ci;
        }
        return new long[]{pi, rank};
    }

    private void azRemoveHost(final int id) {
        final java.util.ArrayList<Trigger> old = azByHost.remove(id);
        if (old != null) {
            for (final Trigger t : old) {
                azRemoveIdentity(t);
                azKey.remove(t);
                azLookBack.remove(t);
                if (azById.get(t.getId()) == t) {
                    azById.remove(t.getId());
                }
            }
        }
        azPhaseHosts.remove(id);
        azAlwaysHosts.remove(id);
        final java.util.ArrayList<Trigger> gated = azGatedByHost.remove(id);
        if (gated != null) {
            for (final Trigger t : gated) {
                azPhaseRemove(t);
                azAlwaysRemove(t);
            }
        }
    }

    /** A gated trigger's activity re-read: inserted at its key or removed, as it now is. */
    private void azToggle(final Trigger t, final Object[] e) {
        final boolean active = azActiveNow(t);
        final boolean in = azKey.containsKey(t);
        if (active && !in) {
            azInsert(t, (long[]) e[0], (Integer) e[1]);
        } else if (!active && in) {
            azRemoveIdentity(t);
            azKey.remove(t);
            azLookBack.remove(t);
            if (azById.get(t.getId()) == t) {
                azById.remove(t.getId());
            }
            final java.util.ArrayList<Trigger> hs = azByHost.get((Integer) e[1]);
            if (hs != null) {
                hs.remove(t);
            }
        }
    }

    /** -Daz.lkilogaudit: whether registering this card's look-back triggers would add any. */
    public boolean azWouldRegisterLTB(final Card c) {
        azEnsureSeeded();
        for (final Trigger t : c.getTriggers()) {
            if (t.looksBackInTime() && isTriggerActive(t)) {
                return true;
            }
        }
        return false;
    }

    /** One trigger out of the list and every table that holds it. */
    private void azDrop(final Trigger t) {
        azRemoveIdentity(t);
        azKey.remove(t);
        azLookBack.remove(t);
        azAdhoc.remove(t);
        if (azById.get(t.getId()) == t) {
            azById.remove(t.getId());
        }
        if (t.getHostCard() != null) {
            final java.util.ArrayList<Trigger> hs = azByHost.get(t.getHostCard().getId());
            if (hs != null) {
                hs.remove(t);
            }
        }
    }

    private void azRemoveIdentity(final Trigger t) {
        final long[] k = azKey.get(t);
        if (k != null) {
            // the list is sorted by key: the first place at or after it, then the triggers sharing that key
            int lo = 0, hi = activeTriggers.size();
            while (lo < hi) {
                final int mid = (lo + hi) >>> 1;
                final long[] mk = azKey.get(activeTriggers.get(mid));
                if (mk != null && azCompare(mk, k) < 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            for (int i = lo; i < activeTriggers.size(); i++) {
                final Trigger x = activeTriggers.get(i);
                if (x == t) {
                    activeTriggers.remove(i);
                    return;
                }
                final long[] xk = azKey.get(x);
                if (xk == null || azCompare(xk, k) != 0) {
                    break;
                }
            }
            if (AZ_MT_REMOVE_WALK.incrementAndGet() <= 5) {   // not where its key puts it: found by the walk below (counted)
                int at = -1;
                for (int i = 0; i < activeTriggers.size(); i++) {
                    if (activeTriggers.get(i) == t) {
                        at = i;
                        break;
                    }
                }
                final StringBuilder sb = new StringBuilder();
                for (int i = Math.max(0, Math.min(lo, at < 0 ? lo : at) - 2); i < Math.min(activeTriggers.size(), Math.max(lo, at) + 3); i++) {
                    final long[] xk = azKey.get(activeTriggers.get(i));
                    sb.append(i).append(':').append(activeTriggers.get(i).getId()).append(xk == null ? "nokey" : java.util.Arrays.toString(xk)).append(' ');
                }
                System.out.println("[mtriggers] REMOVE WALK " + t + " key " + java.util.Arrays.toString(k) + " search at " + lo
                        + " actually at " + at + " | " + sb);
            }
        }
        // no key: registered directly, so appended after every keyed trigger -- searched from the tail
        for (int i = activeTriggers.size() - 1; i >= 0; i--) {
            if (activeTriggers.get(i) == t) {
                activeTriggers.remove(i);
                return;
            }
            if (k == null && azKey.get(activeTriggers.get(i)) != null) {
                return;   // past the unkeyed tail: not in the list
            }
        }
    }

    /** One trigger into the list at its walk place; one per id, the earlier place winning (the walk's first visit). */
    private void azInsert(final Trigger t, final long[] key, final int hostId) {
        final Trigger other = azById.get(t.getId());
        if (other != null) {
            final long[] ok = azKey.get(other);
            if (ok != null && azCompare(ok, key) <= 0) {
                return;
            }
            azRemoveIdentity(other);
            azKey.remove(other);
            azLookBack.remove(other);
            final java.util.ArrayList<Trigger> hs = azByHost.get(other.getHostCard().getId());
            if (hs != null) {
                hs.remove(other);
            }
        }
        int lo = 0, hi = activeTriggers.size();
        while (lo < hi) {
            final int mid = (lo + hi) >>> 1;
            final long[] mk = azKey.get(activeTriggers.get(mid));
            if (mk != null && azCompare(mk, key) <= 0) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        azKey.put(t, key);   // first: the per-mode list places it by its key
        activeTriggers.add(lo, t);
        azById.put(t.getId(), t);
        azByHost.computeIfAbsent(hostId, k -> new java.util.ArrayList<>()).add(t);
        if (t.looksBackInTime()) {
            azLookBack.add(t);
        }
    }

    /** A card's triggers re-tested at its walk place (none when the walk does not visit it). */
    private void azRetest(final Card c, final long[] place, final long seq) {
        final int id = c.getId();
        int idx = 0;
        for (final Trigger t : c.getTriggers()) {
            final long[] key = new long[]{place[0], place[1], seq, idx};
            if (azPhaseGated(t)) {
                azPhaseHosts.add(id);
                azPhasePut(t, new Object[]{key, id});
                azGatedByHost.computeIfAbsent(id, k -> new java.util.ArrayList<>()).add(t);
            }
            if (TriggerType.Always.equals(t.getMode())) {
                azAlwaysHosts.add(id);
                azAlwaysPut(t, new Object[]{key, id});
                azGatedByHost.computeIfAbsent(id, k -> new java.util.ArrayList<>()).add(t);
            }
            if (azActiveNow(t)) {
                azInsert(t, key, id);
            }
            idx++;
        }
    }

    /**
     * A named card: re-tested only when something its triggers' activity reads moved -- its object (a zone change makes a
     * new one), its zone, its controller (phase-gated triggers read it), or its trait lists (Card.azGen, bumped wherever
     * its triggers can change). A tap, damage or counter moves none of them.
     */
    private void azRetestIfMoved(final int id) {
        final Card c = game.findById(id);
        final Object[] was = azSig.get(id);
        if (c != null && was != null && was[0] == c && was[1] == c.getZone() && was[2] == c.getController()
                && azSameTriggers((Trigger[]) was[3], c) && java.util.Objects.equals(was[4], azSeqOf(c))) {
            AZ_MT_SKIPPED.incrementAndGet();
            return;
        }
        if (was == null && azCarriesNothing(id, c)) {
            AZ_MT_EMPTY.incrementAndGet();
            return;
        }
        if (was == null && c != null && azSigThrough(id, c)) {
            AZ_MT_SIG_THROUGH.incrementAndGet();
            return;
        }
        // why: the first part of the signature that moved (object, zone, controller, traits, carrier place; new host)
        AZ_MT_RT_WHY[c == null ? 6 : was == null ? 5 : was[0] != c ? 0 : was[1] != c.getZone() ? 1 : was[2] != c.getController() ? 2
                : !azSameTriggers((Trigger[]) was[3], c) ? 3 : 4].incrementAndGet();
        azRetestId(id, c);
    }

    /**
     * A card with no triggers that holds nothing in the tables: re-testing it would change nothing (and record a
     * signature only a later naming reads). It is re-tested in full once it carries a trigger.
     */
    private boolean azCarriesNothing(final int id, final Card c) {
        if (c == null) {
            return !azSig.containsKey(id) && !azByHost.containsKey(id) && !azGatedByHost.containsKey(id);
        }
        final java.util.ArrayList<Trigger> hs = azByHost.get(id);
        return (hs == null || hs.isEmpty()) && !azGatedByHost.containsKey(id) && c.getTriggers().isEmpty();
    }

    public static final java.util.concurrent.atomic.AtomicLong AZ_MT_EMPTY = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The card's trigger list as it was read (object by object): what a re-test is for. A change that leaves the list as
     * it was (counters, types, a keyword granting no trigger) re-tests nothing.
     */
    private static Trigger[] azTriggersOf(final Card c) {
        final java.util.ArrayList<Trigger> l = new java.util.ArrayList<>();
        for (final Trigger t : c.getTriggers()) {
            l.add(t);
        }
        return l.toArray(new Trigger[0]);
    }

    private static boolean azSameTriggers(final Trigger[] was, final Card c) {
        int i = 0;
        for (final Trigger t : c.getTriggers()) {
            if (i >= was.length || was[i] != t) {
                return false;
            }
            i++;
        }
        return i == was.length;
    }

    /** The card's place in its zone's trigger-carrier list (a card leaving and rejoining it gets a new one), or null. */
    private Long azSeqOf(final Card c) {
        final Zone z = game.getZoneOf(c);
        if (azZonePlace(z) == null) {
            return null;
        }
        return forge.azbridge.ZoneCarriers.trigSeqOf(z, c, () -> z.is(ZoneType.Battlefield)
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : z.is(ZoneType.Library) && z.azPending() ? z.azBuiltCards() : z.getCards());
    }

    public static final java.util.concurrent.atomic.AtomicLong[] AZ_MT_RT_WHY = new java.util.concurrent.atomic.AtomicLong[7];
    static {
        for (int i = 0; i < 7; i++) {
            AZ_MT_RT_WHY[i] = new java.util.concurrent.atomic.AtomicLong();
        }
    }

    private void azRetestId(final int id) {
        azRetestId(id, game.findById(id));
    }

    private void azRetestId(final int id, final Card c) {
        AZ_MT_RETESTED.incrementAndGet();
        azRemoveHost(id);
        azRetestId0(id, c);
    }

    private void azRetestId0(final int id, final Card c) {
        if (c == null) {
            azSig.remove(id);
            return;
        }
        final Zone z = game.getZoneOf(c);
        final long[] place = azZonePlace(z);
        final Long seq = place == null ? null : forge.azbridge.ZoneCarriers.trigSeqOf(z, c, () -> z.is(ZoneType.Battlefield)
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : z.is(ZoneType.Library) && z.azPending() ? z.azBuiltCards() : z.getCards());
        azSig.put(id, new Object[]{c, c.getZone(), c.getController(), azTriggersOf(c), seq});   // the place read once
        if (seq == null) {
            return;
        }
        azRetest(c, place, seq);
    }

    private void azMaintainedReset(final CardCollectionView lastStateBattlefield) {
        if (activeTriggers.order == null) {
            // keyed triggers by their walk keys, unkeyed (registered directly, appended last) after every keyed one
            activeTriggers.order = (a, b) -> {
                final long[] ka = azKey.get(a), kb = azKey.get(b);
                return ka == null ? (kb == null ? 0 : 1) : kb == null ? -1 : azCompare(ka, kb);
            };
        }
        azMaintainedReset0(lastStateBattlefield);
    }

    private void azMaintainedReset0(final CardCollectionView lastStateBattlefield) {
        AZ_MT_RESETS.incrementAndGet();
        azResetsHere++;
        // what Forge registered directly since the last reset is settled with its host
        for (final Trigger t : azAdhoc) {
            if (azKey.get(t) == null) {
                azRemoveIdentity(t);
            }
        }
        azAdhoc.clear();
        if (!azMtBuilt) {
            azMtBuild();
        } else {
            final long pk = azPhaseKeyNow();
            final boolean azPhaseMoved = pk != azPhaseKey;
            azPhaseKey = pk;
            // only the hosts whose zone, controller, trigger list, suppression or phasing moved
            forge.azbridge.Deltas.sink(game, forge.azbridge.Deltas.TRIGGERS).drainCards((id, k) -> azPending.add(id));
            final Integer[] ids = azPending.toArray(new Integer[0]);
            azPending.clear();
            for (final Integer id : ids) {
                if (!azForce.contains(id)) {
                    azRetestIfMoved(id);
                }
            }
            final Integer[] forced = azForce.toArray(new Integer[0]);
            azForce.clear();
            for (final Integer id : forced) {
                final Card fc = game.findById(id);
                if (azCarriesNothing(id, fc)) {
                    azSig.remove(id);   // nothing to re-test; a later naming looks at it afresh
                    AZ_MT_EMPTY.incrementAndGet();
                } else {
                    azRetestId(id, fc);
                }
            }
            AZ_MT_FORCED.addAndGet(forced.length);
            // the gated triggers alone, after the hosts' re-tests (which refreshed their own)
            if (azPhaseMoved) {
                // the triggers reading what moved: the phase left and the phase entered, the active player, the turn,
                // the flags, the main count
                final long[] now = azPhaseNow();
                final long[] was = azPhaseWas == null ? new long[]{-2, -2, -2, -2, -2} : azPhaseWas;
                final java.util.Set<Trigger> todo = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                if (now[0] != was[0]) {
                    final forge.game.phase.PhaseType[] all = forge.game.phase.PhaseType.values();
                    for (final long o : new long[]{was[0], now[0]}) {
                        if (o >= 0 && o < all.length) {
                            final java.util.Set<Trigger> b = azBkPhase.get(all[(int) o]);
                            if (b != null) {
                                todo.addAll(b);
                            }
                        }
                    }
                }
                if (now[1] != was[1]) {
                    todo.addAll(azBkTurn);
                }
                if (now[2] != was[2]) {
                    todo.addAll(azBkPlayer);
                }
                if (now[3] != was[3]) {
                    todo.addAll(azBkMain);
                }
                if (now[4] != was[4]) {
                    todo.addAll(azBkFlags);
                }
                for (final Trigger t : todo) {
                    final Object[] e = azPhaseTrig.get(t);
                    if (e != null) {
                        azToggle(t, e);
                    }
                }
                AZ_MT_WHY[0].addAndGet(todo.size());
                azPhaseWas = now;
            }
            // state triggers: only those whose "already on the stack" answer moved (their hosts' own changes re-tested
            // them above)
            if (!azStateDirty.isEmpty()) {
                for (final Integer sid : azStateDirty) {
                    final java.util.ArrayList<Trigger> ts = azAlwaysById.get(sid);
                    if (ts != null) {
                        for (final Trigger t : new java.util.ArrayList<>(ts)) {
                            final Object[] e = azAlwaysTrig.get(t);
                            if (e != null) {
                                azToggle(t, e);
                                AZ_MT_WHY[1].incrementAndGet();
                            }
                        }
                    }
                }
                azStateDirty.clear();
            }
            azInboundTokens();
        }
        if (lastStateBattlefield != null) {
            // the walk skips a look-back trigger of a card in play the snapshot lacks; it returns at the next reset
            // those cards are the ones that entered since the snapshot, read from the log
            final java.util.Collection<Trigger> azLbCand;
            if (lastStateBattlefield instanceof forge.azbridge.BfSnapshot azS
                    && !forge.azbridge.BfLog.of(game).wholeAfter(azS.pos(), ZoneType.Battlefield, false)) {
                azLbCand = new java.util.ArrayList<>();
                for (final Card h : azS.entered()) {
                    for (final Trigger t : azByHost.getOrDefault(h.getId(), new java.util.ArrayList<>())) {
                        if (azLookBack.contains(t)) {
                            azLbCand.add(t);
                        }
                    }
                }
                if (forge.azbridge.BfLog.AUDIT) {
                    final java.util.Set<Trigger> azStock = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                    for (final Trigger t : azLookBack) {
                        final Card c = t.getHostCard();
                        if (c != null && c.isInPlay() && !lastStateBattlefield.contains(c)) {
                            azStock.add(t);
                        }
                    }
                    final java.util.Set<Trigger> azOurs = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                    for (final Trigger t : azLbCand) {
                        final Card c = t.getHostCard();
                        if (c != null && c.isInPlay() && !lastStateBattlefield.contains(c)) {
                            azOurs.add(t);
                        }
                    }
                    forge.azbridge.BfLog.auditSet(azStock.equals(azOurs), "look-back reset: log " + azOurs + " vs walk " + azStock);
                }
            } else {
                azLbCand = new java.util.ArrayList<>(azLookBack);
            }
            for (final Trigger t : azLbCand) {
                final Card c = t.getHostCard();
                if (c != null && c.isInPlay() && !lastStateBattlefield.contains(c)) {
                    azRemoveIdentity(t);
                    azKey.remove(t);
                    azLookBack.remove(t);
                    if (azById.get(t.getId()) == t) {
                        azById.remove(t.getId());
                    }
                    final java.util.ArrayList<Trigger> hs = azByHost.get(c.getId());
                    if (hs != null) {
                        hs.remove(t);
                    }
                    azForce.add(c.getId());
                }
            }
        }
        if (AZ_MTRIG_AUDIT) {
            final java.util.List<Trigger> azKept = new java.util.ArrayList<>(activeTriggers);
            final java.util.HashSet<Integer> azIds = new java.util.HashSet<>();
            activeTriggers.clear();
            final forge.util.Visitor<Card> azCollect = c -> {
                for (final Trigger t : c.getTriggers()) {
                    if (c.isInPlay() && lastStateBattlefield != null && !lastStateBattlefield.contains(c) && t.looksBackInTime()) {
                        continue;
                    }
                    if (azActiveNow(t) && azIds.add(t.getId())) {
                        activeTriggers.add(t);
                    }
                }
                return true;
            };
            game.azVisitCarriers(azCollect, forge.game.Game.AZ_CARRY_TRIGGERS, false);
            AZ_MT_AUDITED.incrementAndGet();
            if (!azSameOrder(azKept, activeTriggers) && AZ_MT_WRONG.incrementAndGet() <= 10) {
                System.out.println("[mtriggers] DIFFERS turn " + game.getPhaseHandler().getTurn() + " " + game.getPhaseHandler().getPhase()
                        + (lastStateBattlefield != null ? " (look-back)" : "") + "\n    maintained " + azDescribe(azKept)
                        + "\n    stock      " + azDescribe(activeTriggers) + forge.azbridge.LogTag.where(game));
                // the hosts of the triggers the maintained list lacks: what the table recorded of them, and what they are now
                final java.util.Set<Trigger> azHave = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                azHave.addAll(azKept);
                for (final Trigger t : activeTriggers) {
                    if (azHave.contains(t)) {
                        continue;
                    }
                    final Card h = t.getHostCard();
                    final Object[] sig = h == null ? null : azSig.get(h.getId());
                    System.out.println("    missing " + t.getMode() + "#" + t.getId() + " host " + h + " zone=" + (h == null ? null : h.getZone())
                            + " ctl=" + (h == null ? null : h.getController()) + " | recorded sig: " + (sig == null ? "none"
                            : "obj " + (sig[0] == h ? "same" : "OTHER " + System.identityHashCode(sig[0]) + " vs " + System.identityHashCode(h))
                            + ", zone " + (sig[1] == (h == null ? null : h.getZone()) ? "same" : "OTHER " + sig[1])
                            + ", ctl " + (sig[2] == (h == null ? null : h.getController()) ? "same" : "OTHER")
                            + ", triggers " + (h != null && azSameTriggers((Trigger[]) sig[3], h) ? "same" : "OTHER " + java.util.Arrays.toString((Trigger[]) sig[3])))
                            + " | byHost " + (h == null ? null : azByHost.get(h.getId())) + " | sink pending " + (h == null
                            ? "-" : forge.azbridge.Deltas.kinds(forge.azbridge.Deltas.sink(game, forge.azbridge.Deltas.TRIGGERS).pendingKinds(h.getId()))));
                }
                System.out.flush();
            }
            activeTriggers.clear();
            activeTriggers.addAll(azKept);
        }
    }

    private String azDescribe(final java.util.List<Trigger> l) {
        final StringBuilder sb = new StringBuilder("[");
        for (final Trigger t : l) {
            final long[] k = azKey.get(t);
            sb.append(t.getMode()).append('#').append(t.getId()).append('@').append(t.getHostCard()).append('/')
                    .append(System.identityHashCode(t.getHostCard())).append(game.getZoneOf(t.getHostCard()) == null ? "(no zone)" : "")
                    .append(k == null ? " nokey" : " k" + java.util.Arrays.toString(k)).append("; ");
        }
        return sb.append(']').toString();
    }

    /** Inbound tokens (in no zone): re-tested at every reset, as the walk reads them. */
    private void azInboundTokens() {
        for (final Integer id : azInbound) {
            azRemoveHost(id);
        }
        azInbound.clear();
        final java.util.List<Player> ps = game.getPlayers();
        for (int pi = 0; pi < ps.size(); pi++) {
            int k = 0;
            for (final Card c : ps.get(pi).getInboundTokens()) {
                azInbound.add(c.getId());
                azRetest(c, new long[]{pi, 99}, k++);
            }
        }
    }

    public static final java.util.concurrent.atomic.AtomicLong AZ_MT_SEEDED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_MT_SEED_FAILED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** A COPY TAKES ITS LIVE GAME'S ACTIVE LIST; IT NEVER WALKS ITS CARRIERS. *** The copy's zones inherit their
     * carrier lists and order numbers, so each live trigger's key is the copy's; the copy's trigger is found on the mapped
     * host by id. Anything that does not map leaves the copy to build its own at its first reset (counted).
     */
    public void azSeedFrom(final TriggerHandler live, final java.util.function.Function<Card, Card> map) {
        azMtBuilt = false;
        azDeferLive = null;
        azDeferMap = null;
        // *** WHAT THE COPIER NAMED IS NOT THE COPY'S CHANGE. *** Assembling the copy names every card it places; the
        // copy is its live game at copy time, so those names are dropped here, as a seed at copy time replaced them with
        // the live table's own pending names. Only what changes in the copy from now on is the copy's to re-test.
        azPending.clear();
        azForce.clear();
        azStateDirty.clear();
        final java.util.function.Function<Card, Card> m = map != null ? map : c -> game.findById(c.getId());
        if (live != null && live.azDeferLive != null) {
            // a copy of a copy that never used its table: the source's, through both mappings, with what the middle
            // copy's own changes named
            azDeferLive = live.azDeferLive;
            azDeferMap = live.azDeferMap.andThen(c -> c == null ? null : m.apply(c));
            azDeferResets = live.azDeferResets;
            azDeferMods = live.azDeferMods;
            azPending.addAll(live.azPending);
            azForce.addAll(live.azForce);
            azStateDirty.addAll(live.azStateDirty);
            AZ_MT_DEFERRED.incrementAndGet();
            return;
        }
        if (live == null || !live.azMtBuilt || !live.azAdhoc.isEmpty()) {
            AZ_MT_SEED_WHY.computeIfAbsent(live == null ? "no live" : !live.azMtBuilt ? "live not built"
                            : "live has direct registrations",
                    k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
            return;
        }
        // *** A COPY TAKES NOTHING AT COPY TIME. *** It holds its live table (its resets and its list's changes then);
        // the active list is mapped at the copy's first use of it, if the live table has not moved since (a copy runs
        // while its parent waits; if it has, the copy builds its own: counted). A copy that never uses it maps nothing.
        azDeferLive = live;
        azDeferMap = m;
        azDeferResets = live.azResetsHere;
        azDeferMods = live.activeTriggers.azMods();
        AZ_MT_DEFERRED.incrementAndGet();
    }

    private TriggerHandler azDeferLive;
    private java.util.function.Function<Card, Card> azDeferMap;
    private long azDeferResets;
    private int azDeferMods;
    public static final java.util.concurrent.atomic.AtomicLong AZ_MT_DEFERRED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_MT_DEFER_MOVED = new java.util.concurrent.atomic.AtomicLong();

    /** A held copy's first use: the live table mapped now, keeping what the copy's own changes named meanwhile. */
    private void azEnsureSeeded() {
        final TriggerHandler lv = azDeferLive;
        if (lv == null) {
            return;
        }
        final java.util.function.Function<Card, Card> m = azDeferMap;
        azDeferLive = null;
        azDeferMap = null;
        if (lv.azResetsHere != azDeferResets || lv.activeTriggers.azMods() != azDeferMods
                || !lv.azMtBuilt || !lv.azAdhoc.isEmpty()) {
            AZ_MT_DEFER_MOVED.incrementAndGet();   // this copy's first reset builds its own
            return;
        }
        final java.util.Set<Integer> p = new java.util.HashSet<>(azPending), f = new java.util.HashSet<>(azForce),
                sd = new java.util.HashSet<>(azStateDirty);
        azSeedNow(lv, m);
        azPending.addAll(p);
        azForce.addAll(f);
        azStateDirty.addAll(sd);
    }

    private void azSeedNow(final TriggerHandler live, final java.util.function.Function<Card, Card> m) {
        final java.util.List<Trigger> list = new java.util.ArrayList<>(live.activeTriggers.size());
        final java.util.IdentityHashMap<Trigger, long[]> keys = new java.util.IdentityHashMap<>();
        final java.util.IdentityHashMap<Zone, long[]> azPlaces = new java.util.IdentityHashMap<>();
        for (final Trigger lt : live.activeTriggers) {
            forge.azbridge.WalkCensus.table("trigger table seeded per copy", 1);
            if (azUnbuiltHere(lt.getHostCard())) {
                // the copy's walk reads only built library slots; the card joins when its slot is built
                AZ_MT_SEED_UNBUILT.incrementAndGet();
                continue;
            }
            final long[] k = live.azKey.get(lt);
            final Card ch = k == null || lt.getHostCard() == null ? null : m.apply(lt.getHostCard());
            Trigger ct = null;
            if (ch != null) {
                // traits keep their ids: the copy's trigger is the one with this id on the copied host, and
                // the copy's zones carry the original's order numbers, so the live key is the copy's
                for (final Trigger t : ch.getTriggers()) {
                    if (t.getId() == lt.getId()) {
                        ct = t;
                        break;
                    }
                }
                if (ct != null) {
                    keys.put(ct, k);
                }
            }
            if (ct == null) {
                AZ_MT_SEED_FAILED.incrementAndGet();
                AZ_MT_SEED_WHY.computeIfAbsent(ch == null ? "host did not map" : "trigger or its walk place did not map",
                        why -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
                return;
            }
            list.add(ct);
        }
        activeTriggers.clear();
        azKey.clear();
        azByHost.clear();
        azById.clear();
        azLookBack.clear();
        azSig.clear();
        for (final Trigger t : list) {
            activeTriggers.add(t);
            azKey.put(t, keys.get(t));
            azById.put(t.getId(), t);
            azByHost.computeIfAbsent(t.getHostCard().getId(), k -> new java.util.ArrayList<>()).add(t);
            if (t.looksBackInTime()) {
                azLookBack.add(t);
            }
            azSeedSig(live, t.getHostCard(), keys.get(t));
        }
        azPhaseHosts.clear();
        azPhaseHosts.addAll(live.azPhaseHosts);
        azAlwaysHosts.clear();
        azAlwaysHosts.addAll(live.azAlwaysHosts);
        azInbound.clear();
        azInbound.addAll(live.azInbound);
        azPending.clear();
        azPending.addAll(live.azPending);
        azForce.clear();
        azForce.addAll(live.azForce);
        azPhaseClear();
        azAlwaysTrig.clear();
        azAlwaysById.clear();
        azGatedByHost.clear();
        azStateDirty.clear();
        azStateDirty.addAll(live.azStateDirty);
        azPhaseWas = live.azPhaseWas;
        // the gated triggers mapped as the active ones were: by host and place on it, re-keyed on the copy's walk
        final java.util.HashMap<Card, java.util.List<Trigger>> trigsOf = new java.util.HashMap<>();
        for (int pass = 0; pass < 2; pass++) {
            final java.util.IdentityHashMap<Trigger, Object[]> src = pass == 0 ? live.azPhaseTrig : live.azAlwaysTrig;
            final java.util.IdentityHashMap<Trigger, Object[]> dst = pass == 0 ? azPhaseTrig : azAlwaysTrig;
            for (final java.util.Map.Entry<Trigger, Object[]> e : src.entrySet()) {
                final long[] lk = (long[]) e.getValue()[0];
                if (azUnbuiltHere(e.getKey().getHostCard())) {
                    continue;
                }
                final Card ch = e.getKey().getHostCard() == null ? null : m.apply(e.getKey().getHostCard());
                if (ch == null) {
                    azForce.add((Integer) e.getValue()[1]);
                    continue;
                }
                final java.util.List<Trigger> ts = trigsOf.computeIfAbsent(ch, x -> {
                    final java.util.List<Trigger> l = new java.util.ArrayList<>();
                    for (final Trigger t : x.getTriggers()) {
                        l.add(t);
                    }
                    return l;
                });
                final Trigger ct = lk[3] < ts.size() ? ts.get((int) lk[3]) : null;
                if (ct == null || ct.getMode() != e.getKey().getMode()) {
                    azForce.add(ch.getId());
                    continue;
                }
                // the copy's own walk place: its zone's place (once per zone) and the host's order number in the copy's
                // carrier list (a lookup in the inherited table)
                final long[] gk = azSeedKey(ch, lk, azPlaces);
                if (gk == null) {
                    azForce.add(ch.getId());
                    continue;
                }
                if (AZ_MTRIG_AUDIT) {
                    azAuditSeedKey(ch, gk);
                }
                if (pass == 0) {
                    azPhasePut(ct, new Object[]{gk, ch.getId()});
                } else {
                    azAlwaysPut(ct, new Object[]{gk, ch.getId()});
                }
                azSeedSig(live, ch, gk);
                azGatedByHost.computeIfAbsent(ch.getId(), x -> new java.util.ArrayList<>()).add(ct);
            }
        }
        azAdhoc.clear();
        azPhaseKey = live.azPhaseKey;
        azMtBuilt = true;
        azSeedFromLive = live;
        azSeedMap = m;
        azSeedLiveResets = live.azResetsHere;
        AZ_MT_SEEDED.incrementAndGet();
    }

    /**
     * *** A SEEDED HOST IS NOT NEW TO THE COPY. *** The live table had tested it (it holds its signature) and has nothing
     * pending for it, and the copy registered its triggers from the live ones just now: its signature is the copy card's
     * as it stands, so the copy's first naming of it compares, instead of re-testing a host it already holds.
     */
    private void azSeedSig(final TriggerHandler live, final Card ch, final long[] key) {
        final int id = ch.getId();
        if (azSig.containsKey(id) || !live.azSig.containsKey(id) || live.azPending.contains(id) || live.azForce.contains(id)) {
            return;
        }
        azSig.put(id, new Object[]{ch, ch.getZone(), ch.getController(), azTriggersOf(ch), key[2]});
        AZ_MT_SEED_SIGS.incrementAndGet();
    }

    /**
     * The table this copy was seeded from, read through for a host the copy has no signature of: the live table's
     * signature tables change only at its resets, counted by {@code azResetsHere} and guarded here.
     */
    private TriggerHandler azSeedFromLive;
    private java.util.function.Function<Card, Card> azSeedMap;
    private long azSeedLiveResets;
    private long azResetsHere;

    /**
     * *** A HOST THE LIVE TABLE HELD NOTHING OF, STANDING AS IT DID. *** The copy's first naming of a card it has no
     * signature of reads the live one: if the live table had tested it, had nothing of it registered (no active, no gated
     * trigger) and nothing pending, and the card's object, zone, controller, trigger list (modes, parameters,
     * suppression) and carrier place are as that signature has them, a re-test would register nothing either (a
     * trigger's registration reads its zone, its suppression and its gating, all compared). Its signature is recorded.
     */
    private boolean azSigThrough(final int id, final Card c) {
        final TriggerHandler lv = azSeedFromLive;
        if (lv == null || lv.azResetsHere != azSeedLiveResets || lv.azPending.contains(id) || lv.azForce.contains(id)) {
            return false;
        }
        final Object[] lw = lv.azSig.get(id);
        if (lw == null) {
            return false;
        }
        final java.util.ArrayList<Trigger> lh = lv.azByHost.get(id), ch = azByHost.get(id);
        if (lh != null && !lh.isEmpty() || lv.azGatedByHost.containsKey(id) || ch != null && !ch.isEmpty()
                || azGatedByHost.containsKey(id) || azSeedMap.apply((Card) lw[0]) != c) {
            return false;
        }
        final Zone lz = (Zone) lw[1], cz = c.getZone();
        if (lz == null || cz == null || lz.getZoneType() != cz.getZoneType()
                || (lz.getPlayer() == null ? cz.getPlayer() != null : cz.getPlayer() == null || lz.getPlayer().getId() != cz.getPlayer().getId())
                || ((Player) lw[2]).getId() != c.getController().getId()) {
            return false;
        }
        final Trigger[] lt = (Trigger[]) lw[3];
        int i = 0;
        for (final Trigger t : c.getTriggers()) {
            if (i >= lt.length || t.getMode() != lt[i].getMode() || t.isSuppressed() != lt[i].isSuppressed()
                    || !(t.getMapParams() == lt[i].getMapParams() || t.getMapParams().equals(lt[i].getMapParams()))) {
                return false;
            }
            i++;
        }
        if (i != lt.length) {
            return false;
        }
        final Long seq = azSeqOf(c);
        if (!java.util.Objects.equals(lw[4], seq)) {
            return false;
        }
        azSig.put(id, new Object[]{c, c.getZone(), c.getController(), azTriggersOf(c), seq});
        return true;
    }

    public static final java.util.concurrent.atomic.AtomicLong AZ_MT_SIG_THROUGH = new java.util.concurrent.atomic.AtomicLong();

    public static final java.util.concurrent.atomic.AtomicLong AZ_MT_SEED_SIGS = new java.util.concurrent.atomic.AtomicLong();

    /** A seeded host's key in this copy: the live key when it is the copy's, else the copy's own; null when not walked. */
    private long[] azSeedKey(final Card ch, final long[] k, final java.util.IdentityHashMap<Zone, long[]> places) {
        final Zone z = game.getZoneOf(ch);
        if (z == null) {
            return null;
        }
        long[] place = places.get(z);
        if (place == null && !places.containsKey(z)) {
            place = azZonePlace(z);
            places.put(z, place);
        }
        if (place == null) {
            return null;
        }
        Long seq = forge.azbridge.ZoneCarriers.trigSeqDirect(z, ch);
        if (seq == null) {
            seq = forge.azbridge.ZoneCarriers.trigSeqOf(z, ch, () -> z.is(ZoneType.Battlefield)
                    ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                    : z.is(ZoneType.Library) && z.azPending() ? z.azBuiltCards() : z.getCards());
        }
        if (seq == null) {
            return null;
        }
        return place[0] == k[0] && place[1] == k[1] && seq == k[2] ? k : new long[]{place[0], place[1], seq, k[3]};
    }

    /** -Daz.mtriggersaudit: the copy's own walk place for a seeded host, against the live key it took. */
    private void azAuditSeedKey(final Card ch, final long[] k) {
        final Zone z = game.getZoneOf(ch);
        final long[] place = azZonePlace(z);
        final Long seq = place == null ? null : forge.azbridge.ZoneCarriers.trigSeqOf(z, ch, () -> z.is(ZoneType.Battlefield)
                ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false)
                : z.is(ZoneType.Library) && z.azPending() ? z.azBuiltCards() : z.getCards());
        AZ_MT_SEED_KEYS.incrementAndGet();
        if (place == null || seq == null || place[0] != k[0] || place[1] != k[1] || seq != k[2]) {
            if (AZ_MT_SEED_KEY_WRONG.incrementAndGet() <= 5) {
                System.out.println("[mtriggers] SEED KEY live " + java.util.Arrays.toString(k) + " copy place "
                        + java.util.Arrays.toString(place) + " seq " + seq + " host " + ch);
            }
        }
    }

    public static final java.util.concurrent.atomic.AtomicLong AZ_MT_SEED_KEYS = new java.util.concurrent.atomic.AtomicLong(),
            AZ_MT_SEED_KEY_WRONG = new java.util.concurrent.atomic.AtomicLong();

    public static final java.util.concurrent.atomic.AtomicLong AZ_MT_SEED_UNBUILT = new java.util.concurrent.atomic.AtomicLong(),
            AZ_MT_REMOVE_WALK = new java.util.concurrent.atomic.AtomicLong();

    /** Whether the live card {@code c} sits in an unbuilt slot of one of this copy's libraries (never built to find out). */
    private boolean azUnbuiltHere(final Card c) {
        if (c == null) {
            return false;
        }
        for (final Player p : game.getPlayers()) {
            final Zone lib = p.getZone(ZoneType.Library);
            if (lib != null && lib.azUnbuiltSource(c)) {
                return true;
            }
        }
        return false;
    }

    /** A game's first reset: the walk, once, recording each trigger's place. */
    private void azMtBuild() {
        AZ_MT_BUILDS.incrementAndGet();
        // the build reads every host as it is now; what the sink held is covered by it
        forge.azbridge.Deltas.sink(game, forge.azbridge.Deltas.TRIGGERS).drainCards((id, k) -> { });
        azResetsHere++;
        azSeedFromLive = null;
        azSeedMap = null;
        activeTriggers.clear();
        azKey.clear();
        azByHost.clear();
        azById.clear();
        azPhaseHosts.clear();
        azAlwaysHosts.clear();
        azLookBack.clear();
        azPending.clear();
        azForce.clear();
        azSig.clear();
        azPhaseClear();
        azAlwaysTrig.clear();
        azAlwaysById.clear();
        azStateDirty.clear();
        azGatedByHost.clear();
        final java.util.List<Card> cards = new java.util.ArrayList<>();
        game.azVisitCarriers(c -> {
            cards.add(c);
            return true;
        }, forge.game.Game.AZ_CARRY_TRIGGERS, false);
        final java.util.Set<Integer> inbound = new java.util.HashSet<>();
        for (final Player p : game.getPlayers()) {
            for (final Card c : p.getInboundTokens()) {
                inbound.add(c.getId());
            }
        }
        for (final Card c : cards) {
            forge.azbridge.WalkCensus.table("trigger table built whole", 1);
            if (!inbound.contains(c.getId())) {
                azRetestId(c.getId());
            }
        }
        azInboundTokens();
        azPhaseKey = azPhaseKeyNow();
        azPhaseWas = azPhaseNow();
        azMtBuilt = true;
    }
    // ================= END AZ BRIDGE PATCH ======================================================

    public final void resetActiveTriggers(boolean collect, CardCollectionView lastStateBattlefield) {
        final int azWs = forge.azbridge.WalkCensus.enter(forge.azbridge.WalkCensus.TRIG_RESET);   // -Daz.walkcensus: the scope its visits are charged to
        try {
            resetActiveTriggersAzW(collect, lastStateBattlefield);
        } finally {
            forge.azbridge.WalkCensus.exit(azWs);
        }
    }

    private final void resetActiveTriggersAzW(boolean collect, CardCollectionView lastStateBattlefield) {
        azEnsureSeeded();
        if (collect) {
            collectTriggerForWaiting();
        }
        // ---- AZ BRIDGE PATCH: the active list maintained, never rebuilt ----
        azMaintainedReset(lastStateBattlefield);
    }

    public final void clearActiveTriggers(final Card c, Zone zoneFrom) {
        azEnsureSeeded();
        azForce.add(c.getId());   // its host is re-tested at the next reset
        AZ_MT_WHY[3].incrementAndGet();
        if (azMtBuilt) {
            // the card's own triggers (kept by host) and those registered directly since the last reset, never a
            // walk of the list; the key table drops what the list drops
            final List<Trigger> cand = new ArrayList<>(azByHost.getOrDefault(c.getId(), new java.util.ArrayList<>()));
            for (final Trigger t : azAdhoc) {
                if (t.getHostCard() != null && t.getHostCard().getId() == c.getId() && !cand.contains(t)) {
                    cand.add(t);
                }
            }
            for (final Trigger t : cand) {
                if (c.getId() == t.getHostCard().getId() && (!c.getTriggers().contains(t) || !t.zonesCheck(zoneFrom))) {
                    azDrop(t);
                }
            }
            return;
        }
        final List<Trigger> toBeRemoved = Lists.newArrayList();

        for (Trigger t : activeTriggers) {
            // Clear if no ZoneFrom, or not coming from the TriggerZone
            if (c.getId() == t.getHostCard().getId() && (!c.getTriggers().contains(t) || !t.zonesCheck(zoneFrom))) {
                toBeRemoved.add(t);
            }
        }

        activeTriggers.removeAll(toBeRemoved);
    }

    public final void registerActiveTrigger(final Card c, final boolean onlyExtrinsic) {
        azEnsureSeeded();
        for (final Trigger t : c.getTriggers()) {
            if (!onlyExtrinsic || c.isCloned() || !t.isIntrinsic() || TriggerType.Always.equals(t.getMode())) {
                registerOneTrigger(t);
            }
        }
    }

    public final void registerActiveLTBTrigger(final Card c) {
        azEnsureSeeded();
        for (final Trigger t : c.getTriggers()) {
            if (t.looksBackInTime()) {
                registerOneTrigger(t);
            }
        }
    }

    public final boolean registerOneTrigger(final Trigger t) {
        azEnsureSeeded();
        if (isTriggerActive(t)) {
            activeTriggers.add(t);
            azAdhoc.add(t);   // settled at the next reset with its host
            if (t.getHostCard() != null) {
                azForce.add(t.getHostCard().getId());
                AZ_MT_WHY[3].incrementAndGet();
            }
            return true;
        }
        return false;
    }

    public final void runTrigger(final TriggerType mode, final Map<AbilityKey, Object> runParams, boolean holdTrigger) {
        final int azWs = forge.azbridge.WalkCensus.enter(forge.azbridge.WalkCensus.TRIG_RUN);   // -Daz.walkcensus: the scope its visits are charged to
        try {
            runTriggerAzW(mode, runParams, holdTrigger);
        } finally {
            forge.azbridge.WalkCensus.exit(azWs);
        }
    }

    private final void runTriggerAzW(final TriggerType mode, final Map<AbilityKey, Object> runParams, boolean holdTrigger) {
        azEnsureSeeded();
        if (isTriggerSuppressed(mode)) {
            return;
        }

        // too many waiting triggers might cause OutOfMemory exception
        // such high amount usually happens from looping on one type:
        // e.g. Heroes' Bane counters ability
        // we can just run further triggers directly, side effects are highly unlikely
        // (could also make this depend on Runtime.getRuntime().freeMemory()
        // - but probably overkill)
        boolean canWait = waitingTriggers.size() < 9999;
        if (mode == TriggerType.Always) {
            runStateTrigger(runParams);
        } else if (canWait && (game.getStack().isFrozen() || holdTrigger) && mode != TriggerType.TapsForMana && mode != TriggerType.ManaAdded) {
            waitingTriggers.add(new TriggerWaiting(mode, runParams));
        } else {
            runWaitingTrigger(new TriggerWaiting(mode, runParams));
        }
    }

    private void runStateTrigger(final Map<AbilityKey, Object> runParams) {
        for (final Trigger t: Lists.newArrayList(azMode(TriggerType.Always))) {
            forge.azbridge.WalkCensus.table("state (Always) triggers, every sweep", 1);
            if (canRunTrigger(t, TriggerType.Always, runParams)) {
                runSingleTrigger(t, runParams);
            }
        }
    }

    public final boolean runWaitingTriggers() {
        azEnsureSeeded();
        if (waitingTriggers.isEmpty()) {
            return false;
        }
        final List<TriggerWaiting> waiting = new ArrayList<>(waitingTriggers);
        waitingTriggers.clear();

        boolean haveWaiting = false;
        for (final TriggerWaiting wt : waiting) {
            haveWaiting |= runWaitingTrigger(wt);
        }

        return haveWaiting;
    }

    private boolean runWaitingTrigger(final TriggerWaiting wt) {
        final Player playerAP = game.getPhaseHandler().getPlayerTurn();
        if (playerAP == null) {
            // This should only happen outside of games, so it's safe to abort.
            return false;
        }

        final TriggerType mode = wt.getMode();
        final Map<AbilityKey, Object> runParams = wt.getParams();
        // Copy triggers here, so things can be modified just in case
        final List<Trigger> delayedTriggersWorkingCopy = new ArrayList<>(delayedTriggers);
        boolean checkStatics = false;

        // Static ones should happen first
        for (final Trigger t : Lists.newArrayList(azMode(mode))) {
            forge.azbridge.WalkCensus.table("trigger dispatch: every trigger of the mode", 1);
            if (t.isStatic() && canRunTrigger(t, mode, runParams)) {
                int trigAmt = 1 + StaticAbilityPanharmonicon.handlePanharmonicon(game, t, runParams);
                for (int i = 0; i < trigAmt; ++i) {
                    runSingleTrigger(t, runParams);
                }
                checkStatics = true;
            }
        }

        if (runParams.containsKey(AbilityKey.Destination)) {
            // Check static abilities when a card enters the battlefield
            if (runParams.get(AbilityKey.Destination) instanceof String) {
                final String type = (String) runParams.get(AbilityKey.Destination);
                checkStatics |= type.equals("Battlefield");
            } else {
                final ZoneType zone = (ZoneType) runParams.get(AbilityKey.Destination);
                if (zone != null) {
                    checkStatics |= zone.equals(ZoneType.Battlefield);
                }
            }
        }

        final boolean wasCollected = wt.getTriggers() != null;
        final Iterable<Trigger> triggers = wasCollected ? wt.getTriggers() : azMode(mode);

        // the trigger will be ordered later in MagicStack
        for (final Trigger t : triggers) {
            if (!t.isStatic() && (wasCollected || canRunTrigger(t, mode, runParams))) {
                if (wasCollected && !t.checkActivationLimit()) {
                    continue;
                }
                int trigAmt = 1 + StaticAbilityPanharmonicon.handlePanharmonicon(game, t, runParams);
                for (int i = 0; i < trigAmt; ++i) {
                    runSingleTrigger(t, runParams, wt.getController(t));
                }
                checkStatics = true;
            }
        }

        for (final Trigger deltrig : delayedTriggersWorkingCopy) {
            forge.azbridge.WalkCensus.table("trigger dispatch: every delayed trigger", 1);
            if (isTriggerActive(deltrig) && canRunTrigger(deltrig, mode, runParams)) {
                delayedTriggers.remove(deltrig);
                runSingleTrigger(deltrig, runParams);
            }
        }

        return checkStatics;
    }

    public void clearWaitingTriggers() {
        waitingTriggers.clear();
    }

    private boolean isTriggerActive(final Trigger regtrig) {
        if (!regtrig.phasesCheck(game)) {
            return false; // It's not the right phase to go off.
        }

        if (regtrig.isSuppressed()) {
            return false; // Trigger removed by effect
        }

        if (TriggerType.Always.equals(regtrig.getMode()) && game.getStack().hasStateTrigger(regtrig.getId())) {
            return false; // State triggers that are already on the stack
            // don't trigger again.
        }

        // do not check delayed
        if (regtrig.getSpawningAbility() == null && !regtrig.zonesCheck(game.getZoneOf(regtrig.getHostCard()))) {
            return false; // Host card isn't where it needs to be.
        }

        return !activeTriggers.hasId(regtrig.getId());   // the list's id count
    }

    /** -Daz.fplog diagnostic sink (GameSession sets it per game): where a trigger went, or which check stopped it. */
    public java.util.function.Consumer<String> azFpSink;

    private String azWhyNot(final Trigger regtrig, final TriggerType mode, final Map<AbilityKey, Object> runParams) {
        if (regtrig.getMode() != mode) return "mode";
        if (regtrig.isSuppressed()) return "suppressed";
        if (!regtrig.checkActivationLimit()) return "activationLimit";
        if (!regtrig.requirementsCheck(game)) return "requirements";
        if (!regtrig.meetsRequirementsOnTriggeredObjects(game, runParams)) return "triggeredObjects";
        if (!regtrig.performTest(runParams)) return "performTest";
        if (TriggerType.Always.equals(regtrig.getMode()) && game.getStack().hasStateTrigger(regtrig.getId())) return "stateOnStack";
        if (!regtrig.isStatic() && StaticAbilityDisableTriggers.disabled(game, regtrig, runParams)) return "disabledByStatic";
        return null;
    }

    private boolean canRunTrigger(final Trigger regtrig, final TriggerType mode, final Map<AbilityKey, Object> runParams) {
        final boolean azRun = canRunTrigger0(regtrig, mode, runParams);
        if (!azRun && azFpSink != null && regtrig.getMode() == mode
                && regtrig.getHostCard() != null && regtrig.getHostCard().equals(runParams.get(AbilityKey.Card))) {
            azFpSink.accept("NOTRIG " + regtrig.getHostCard().getName() + " " + mode + " " + azWhyNot(regtrig, mode, runParams));
        }
        return azRun;
    }

    private boolean canRunTrigger0(final Trigger regtrig, final TriggerType mode, final Map<AbilityKey, Object> runParams) {
        if (regtrig.getMode() != mode) {
            return false; // Not the right mode.
        }

        if (regtrig.isSuppressed()) {
            return false; // Trigger removed by effect
        }

        /* this trigger can only be activated once per turn, verify it hasn't already run */
        if (!regtrig.checkActivationLimit()) {
            return false;
        }

        if (!regtrig.requirementsCheck(game)) {
            return false; // Conditions aren't right.
        }

        if (!regtrig.meetsRequirementsOnTriggeredObjects(game, runParams)) {
            return false; // Conditions aren't right.
        }

        if (!regtrig.performTest(runParams)) {
            return false; // Test failed.
        }

        if (TriggerType.Always.equals(regtrig.getMode()) && game.getStack().hasStateTrigger(regtrig.getId())) {
            return false; // State triggers that are already on the stack
            // don't trigger again.
        }

        // check if any static abilities are disabling the trigger (Torpor Orb and the like)
        if (!regtrig.isStatic() && StaticAbilityDisableTriggers.disabled(game, regtrig, runParams)) {
            return false;
        }

        return true;
    }

    private void runSingleTrigger(final Trigger regtrig, final Map<AbilityKey, Object> runParams) {
        runSingleTrigger(regtrig, runParams, null);
    }
    private void runSingleTrigger(final Trigger regtrig, final Map<AbilityKey, Object> runParams, Player controller) {
        if (controller == null) {
            controller = regtrig.getHostCard().getController();
        }
        // If the runParams contains MergedCards, it is called from GameAction.changeZone()
        if (runParams.get(AbilityKey.MergedCards) != null) {
            // Check if the trigger cares the origin is from battlefield
            Card original = (Card) runParams.get(AbilityKey.Card);
            CardCollection mergedCards = (CardCollection) runParams.get(AbilityKey.MergedCards);
            mergedCards.set(mergedCards.indexOf(original), original);
            Map<AbilityKey, Object> newParams = AbilityKey.newMap(runParams);
            if ("Battlefield".equals(regtrig.getParam("Origin"))) {
                // If yes, only trigger once
                newParams.put(AbilityKey.Card, mergedCards);
                runSingleTriggerInternal(regtrig, newParams, controller);
            } else {
                // Else, trigger for each merged components
                for (final Card c : mergedCards) {
                    newParams.put(AbilityKey.Card, c);
                    runSingleTriggerInternal(regtrig, newParams, controller);
                }
            }
        } else {
            runSingleTriggerInternal(regtrig, runParams, controller);
        }
    }

    // Checks if the conditions are right for a single trigger to go off, and
    // runs it if so.
    // Return true if the trigger went off, false otherwise.
    private void runSingleTriggerInternal(final Trigger regtrig, final Map<AbilityKey, Object> runParams, Player controller) {
        // All tests passed, execute ability.
        if (azFpSink != null) {
            azFpSink.accept("TRIG " + (regtrig.getHostCard() == null ? "-" : regtrig.getHostCard().getName()) + " "
                    + regtrig.getMode());
        }

        adjustUndoStack(regtrig, runParams);

        Card host = regtrig.getHostCard();
        SpellAbility sa = regtrig.getOverridingAbility();
        if (sa == null) {
            if (!regtrig.hasParam("Execute")) {
                sa = new SpellAbility.EmptySa(host);
            } else {
                String name = regtrig.getParam("Execute");
                if (!host.getCurrentState().hasSVar(name)) {
                    System.err.println("Warning: tried to run a trigger for card " + host + " referencing a SVar " + name + " not present on the current state " + host.getCurrentState() + ". Aborting trigger execution to prevent a crash.");
                    return;
                }

                sa = AbilityFactory.getAbility(host, name);
                // need to set as Overriding Ability so it can be copied better
                regtrig.setOverridingAbility(sa);
            }
            sa.setActivatingPlayer(controller);

            if (regtrig.isIntrinsic()) {
                sa.setIntrinsic(true);
                sa.changeText();
            }
        } else {
            if (regtrig.getSpawningAbility() != null) {
                controller = regtrig.getSpawningAbility().getActivatingPlayer();
            }
            // need to copy the SA because of TriggeringObjects
            sa = sa.copy(host, controller, false, true);
        }

        sa.setTrigger(regtrig);
        regtrig.setTriggeringObjects(sa, runParams);

        if (regtrig.hasParam("TriggerController")) {
            Player p = AbilityUtils.getDefinedPlayers(host, regtrig.getParam("TriggerController"), sa).get(0);
            sa.setActivatingPlayer(p);
        }

        if (!sa.getActivatingPlayer().isInGame()) {
            return;
        }

        sa.setStackDescription(sa.toString());

        Player decider = null;
        boolean isMandatory = false;
        if (regtrig.hasParam("OptionalDecider")) {
            sa.setOptionalTrigger(true);
            decider = AbilityUtils.getDefinedPlayers(host, regtrig.getParam("OptionalDecider"), sa).get(0);
        }
        else if (sa instanceof AbilitySub || !sa.hasParam("Cost") || (sa.getPayCosts() != null && sa.getPayCosts().isMandatory()) || sa.getParam("Cost").equals("0")) {
            isMandatory = true;
        } else { // triggers with a cost can't be mandatory
            sa.setOptionalTrigger(true);
            decider = sa.getActivatingPlayer();
        }

        final WrappedAbility wrapperAbility = new WrappedAbility(regtrig, sa, decider);
        //wrapperAbility.setDescription(wrapperAbility.getStackDescription());
        //wrapperAbility.setDescription(wrapperAbility.toUnsuppressedString());

        if (regtrig.isStatic()) {
            if (wrapperAbility.getActivatingPlayer().getController().playTrigger(host, wrapperAbility, isMandatory)) {
                final Map<AbilityKey, Object> staticParams = AbilityKey.mapFromCard(host);
                staticParams.put(AbilityKey.SpellAbility, sa);
                game.getTriggerHandler().runTrigger(TriggerType.AbilityResolves, staticParams, false);
            }
        } else {
            game.getStack().addSimultaneousStackEntry(wrapperAbility);
            game.getTriggerHandler().runTrigger(TriggerType.AbilityTriggered, TriggerAbilityTriggered.getRunParams(regtrig, wrapperAbility, runParams), false);
        }

        regtrig.triggerRun();

        boolean removeBoon = host.isBoon();
        if (regtrig.hasParam("BoonAmount")) {
            int x = AbilityUtils.calculateAmount(host, regtrig.getParam("BoonAmount"), wrapperAbility);
            int y = host.getAbilityActivatedThisGame(regtrig.getOverridingAbility());
            if (y < x) removeBoon = false;
        }
        if (regtrig.hasParam("OneOff") && host.isImmutable() || removeBoon) {
            host.getController().getZone(ZoneType.Command).remove(host);
        }
    }

    private void adjustUndoStack(Trigger regtrig, Map<AbilityKey, Object> runParams) {
        if (regtrig instanceof TriggerTapsForMana || regtrig instanceof TriggerManaAdded) {
            final SpellAbility abMana = (SpellAbility) runParams.get(AbilityKey.AbilityMana);
            if (null != abMana && null != abMana.getManaPart()) {
                abMana.setUndoable(false);
            }
        }
        else if (regtrig instanceof TriggerSpellAbilityCastOrCopy || regtrig instanceof TriggerAbilityResolves) {
            final SpellAbility abMana = (SpellAbility) runParams.get(AbilityKey.SpellAbility);
            if (null != abMana && null != abMana.getManaPart()) {
                abMana.setUndoable(false);
            }
        }
        else if (regtrig instanceof TriggerTaps || regtrig instanceof TriggerUntaps) {
            final Card c = (Card) runParams.get(AbilityKey.Card);
            for (SpellAbility sa : game.getStack().filterUndoStackByHost(c)) {
                sa.setUndoable(false);
            }
        }  
        else if (regtrig instanceof TriggerTapAll) {
            final Iterable<Card> cards = (Iterable<Card>) runParams.get(AbilityKey.Cards);
            for (Card c : cards) {
                for (SpellAbility sa : game.getStack().filterUndoStackByHost(c)) {
                    sa.setUndoable(false);
                }
            }
        }
        else if (regtrig instanceof TriggerUntapAll) {
            final Map<Player, CardCollection> map = (Map<Player, CardCollection>) runParams.get(AbilityKey.Map);
            for (Card c : Iterables.concat(map.values())) {
                for (SpellAbility sa : game.getStack().filterUndoStackByHost(c)) {
                    sa.setUndoable(false);
                }
            }
        } 
    }

    public List<Trigger> getActiveTrigger(final TriggerType mode, final Map<AbilityKey, Object> runParams) {
        azEnsureSeeded();
        List<Trigger> trigger = Lists.newArrayList();
        for (final Trigger t : azMode(mode)) {
            if (canRunTrigger(t, mode, runParams)) {
                trigger.add(t);
            }
        }
        return trigger;
    }

    public void onPlayerLost(Player p) {
        azEnsureSeeded();
        List<Trigger> lost = new ArrayList<>(delayedTriggers);
        for (Trigger t : lost) {
            // CR 800.4d trigger controller lost game
            if (p.equals(t.getSpawningAbility().getActivatingPlayer())) {
                delayedTriggers.remove(t);
            }
        }
        // run all ChangesZone
        runWaitingTriggers();
    }
}
