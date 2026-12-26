package forge.azbridge;

import forge.game.CardTraitBase;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * an IsPresent count (CardTraitBase's IsPresent / IsPresent2, StaticAbility's IsPresent condition) as a
 * maintained set of the card ids that pass the restriction, kept by the presence consumer's deltas (Deltas.PRESENCE).
 *
 * <p>An entry belongs to one trait's one count. It is built from the zones at the trait's first question in a game (a
 * copy builds its own: its first question reads the copy as it is). After that, each question first drains the
 * consumer's sink: a card changed in a kind the restriction reads is re-tested alone, against every entry that reads
 * that kind; a change to an entry's host in a kind the entry reads of it, or in its zone or controller (the activator
 * and the players counted are its controller's), drops the entry, and the next question rebuilds it. So a question
 * costs the changes since the last one, never the board.
 *
 * <p>Declined (Forge counts the stock way, tallied): a restriction whose answer for a card can change without a delta
 * naming that card (MStatics.restrictionReads: greatest/least, amounts read elsewhere, unknown properties); the stack;
 * a library with unbuilt slots; a game being assembled by a copier (what it names is not yet its change).
 * -Daz.presenceaudit counts both ways at every question.
 */
public final class Presence {
    public static final boolean AUDIT = AzFlags.on("presenceaudit");
    static final AtomicLong ANSWERED = new AtomicLong(), BUILT = new AtomicLong(), BUILD_CARDS = new AtomicLong(),
            RETESTS = new AtomicLong(), DROPPED = new AtomicLong(), DRAINED = new AtomicLong(), AUDITED = new AtomicLong(),
            MISMATCH = new AtomicLong();
    static final Map<String, AtomicLong> DECLINED_BY = new ConcurrentHashMap<>(), MISMATCH_BY = new ConcurrentHashMap<>();

    private Presence() {
    }

    private static final class Entry {
        final CardTraitBase trait;
        final int slot;
        final Card host;
        final int hostId;
        final Player activator;
        final List<Player> players;
        final List<ZoneType> zones;
        final String[] restrictions;
        final String validText;
        final long reads;
        final Set<Integer> members = new HashSet<>();

        Entry(CardTraitBase trait, int slot, Card host, Player activator, List<Player> players, List<ZoneType> zones,
              String valid, long reads) {
            this.trait = trait;
            this.slot = slot;
            this.host = host;
            this.hostId = host.getId();
            this.activator = activator;
            this.players = players;
            this.zones = zones;
            this.restrictions = valid.split(",");
            this.validText = valid;
            this.reads = reads;
        }
    }

    private static final class State {
        /** Each trait's entries, by slot (0: a static's condition, 1: IsPresent, 2: IsPresent2). */
        final IdentityHashMap<CardTraitBase, Entry[]> byTrait = new IdentityHashMap<>();
        /** A trait's Count$Valid battlefield counts (AbilityUtils.playerXProperty), by restriction text: one trait can
         *  count several (its X and its Y), so these are keyed by what they count, not by a slot. */
        final IdentityHashMap<CardTraitBase, java.util.HashMap<String, Entry>> byValid = new IdentityHashMap<>();
        final List<Entry> live = new ArrayList<>();
    }

    private static State state(Game g) {
        if (g.azPresence instanceof State s) {
            return s;
        }
        final State s = new State();
        g.azPresence = s;
        return s;
    }

    private static void decline(String why) {
        DECLINED_BY.computeIfAbsent(why, k -> new AtomicLong()).incrementAndGet();
    }

    /**
     * The number of cards in {@code zones} of {@code players} passing {@code valid} for {@code trait} (its host the
     * source, {@code activator} its controller), or -1 when declined.
     */
    public static int count(final CardTraitBase trait, final int slot, final List<Player> players, final List<ZoneType> zones,
                            final String valid, final Player activator, final Card host) {
        if (host == null || activator == null) {
            return -1;
        }
        final Game g = host.getGame();
        if (g == null || g.azBfQuiet) {
            decline("a game being assembled");
            return -1;
        }
        final long reads = MStatics.restrictionReads(valid);
        if (reads == MStatics.READS_OTHERS) {
            decline("reads other cards or an unknown property: " + valid);
            return -1;
        }
        for (final ZoneType zt : zones) {
            if (zt == ZoneType.Stack || zt == ZoneType.Flashback) {
                decline("zone " + zt);
                return -1;
            }
            if (zt == ZoneType.Library) {
                for (final Player p : players) {
                    final Zone z = p.getZone(zt);
                    if (z != null && z.azPending()) {
                        decline("a library with unbuilt slots");
                        return -1;
                    }
                }
            }
        }
        final State s = state(g);
        drain(g, s);
        Entry[] es = s.byTrait.get(trait);
        Entry e = es == null ? null : es[slot];
        if (e != null && (e.host != host || e.activator != activator || !e.players.equals(players) || !e.zones.equals(zones))) {
            drop(s, e);
            e = null;
        }
        if (e == null) {
            e = new Entry(trait, slot, host, activator, players, zones, valid, reads);
            build(e);
            if (es == null) {
                es = new Entry[3];
                s.byTrait.put(trait, es);
            }
            es[slot] = e;
            s.live.add(e);
        }
        ANSWERED.incrementAndGet();
        return e.members.size();
    }

    /**
     * AbilityUtils.playerXProperty's "Valid <restriction>" count: the cards on every battlefield passing it for
     * {@code trait} ({@code host} its source, {@code activator} the counting player), or -1 when declined -- the same
     * declines as an IsPresent count.
     */
    public static int countValid(final CardTraitBase trait, final String valid, final Player activator, final Card host) {
        if (trait == null || host == null || activator == null) {
            return -1;
        }
        final Game g = host.getGame();
        if (g == null || g.azBfQuiet) {
            decline("a game being assembled");
            return -1;
        }
        final long reads = MStatics.restrictionReads(valid);
        if (reads == MStatics.READS_OTHERS) {
            decline("reads other cards or an unknown property: " + valid);
            return -1;
        }
        final List<Player> players = new ArrayList<>(g.getPlayers());
        final List<ZoneType> zones = List.of(ZoneType.Battlefield);
        final State s = state(g);
        drain(g, s);
        java.util.HashMap<String, Entry> m = s.byValid.get(trait);
        Entry e = m == null ? null : m.get(valid);
        if (e != null && (e.host != host || e.activator != activator || !e.players.equals(players))) {
            drop(s, e);
            e = null;
        }
        if (e == null) {
            e = new Entry(trait, -1, host, activator, players, zones, valid, reads);
            build(e);
            if (m == null) {
                m = new java.util.HashMap<>();
                s.byValid.put(trait, m);
            }
            m.put(valid, e);
            s.live.add(e);
        }
        ANSWERED.incrementAndGet();
        return e.members.size();
    }

    /** Every card of the entry's zones, tested once. */
    private static void build(final Entry e) {
        BUILT.incrementAndGet();
        for (final Player p : e.players) {
            for (final ZoneType zt : e.zones) {
                for (final Card c : p.getCardsIn(zt)) {
                    BUILD_CARDS.incrementAndGet();
                    if (c.isValid(e.restrictions, e.activator, e.host, e.trait)) {
                        e.members.add(c.getId());
                    }
                }
            }
        }
    }

    private static void drop(final State s, final Entry e) {
        DROPPED.incrementAndGet();
        s.live.remove(e);
        if (e.slot < 0) {
            final java.util.HashMap<String, Entry> m = s.byValid.get(e.trait);
            if (m != null && m.get(e.validText) == e) {
                m.remove(e.validText);
                if (m.isEmpty()) {
                    s.byValid.remove(e.trait);
                }
            }
            return;
        }
        final Entry[] es = s.byTrait.get(e.trait);
        if (es != null && es[e.slot] == e) {
            es[e.slot] = null;
            if (es[0] == null && es[1] == null && es[2] == null) {
                s.byTrait.remove(e.trait);
            }
        }
    }

    /** Whether {@code c} sits where the entry counts: a zone of one of its players, not phased out on the battlefield. */
    private static boolean inScope(final Entry e, final Card c) {
        final Zone z = c.getZone();
        if (z == null || !e.zones.contains(z.getZoneType()) || !e.players.contains(z.getPlayer())) {
            return false;
        }
        return z.getZoneType() != ZoneType.Battlefield || !c.isPhasedOut();
    }

    private static final long HOST_KINDS = Deltas.ZONE | Deltas.CONTROLLER;

    /** The changes since the last question: hosts that moved drop their entries, changed cards are re-tested. */
    private static void drain(final Game g, final State s) {
        final Deltas.Sink sink = Deltas.sink(g, Deltas.PRESENCE);
        if (s.live.isEmpty()) {
            sink.drainCards((id, k) -> { });   // no entry yet: what comes next is built from the zones as they are
            return;
        }
        sink.drainCards((id, k) -> {
            DRAINED.incrementAndGet();
            Card c = null;
            boolean looked = false;
            WalkCensus.table("presence: every live entry per changed card", s.live.size());
            for (final Entry e : s.live.toArray(new Entry[0])) {
                if (e.hostId == id && (k & (HOST_KINDS | e.reads)) != 0) {
                    drop(s, e);
                    continue;
                }
                if ((k & e.reads) == 0) {
                    continue;
                }
                if (!looked) {
                    c = g.azFindBuilt(id);   // never builds a library slot: an unbuilt slot is in no entry's scope
                    looked = true;
                }
                RETESTS.incrementAndGet();
                if (c != null && inScope(e, c) && c.isValid(e.restrictions, e.activator, e.host, e.trait)) {
                    e.members.add(id);
                } else {
                    e.members.remove(id);
                }
            }
        });
    }

    /** -Daz.presenceaudit: a maintained count against the stock one. */
    public static void audit(final int maintained, final int stock, final String what, final Card host) {
        AUDITED.incrementAndGet();
        if (maintained != stock) {
            final String k = what + " (" + (host == null ? "?" : host.getName()) + ")";
            MISMATCH_BY.computeIfAbsent(k, x -> new AtomicLong()).incrementAndGet();
            if (MISMATCH.incrementAndGet() <= 20) {
                System.out.println("[presence] MISMATCH " + k + " maintained " + maintained + " stock " + stock
                        + (host == null || host.getGame() == null ? "" : " turn " + host.getGame().getPhaseHandler().getTurn()
                        + " " + host.getGame().getPhaseHandler().getPhase() + LogTag.where(host.getGame())));
                System.out.flush();
            }
        }
    }

    private static String top(final Map<String, AtomicLong> m, final int n) {
        final StringBuilder sb = new StringBuilder();
        m.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().get(), a.getValue().get())).limit(n)
                .forEach(x -> sb.append(String.format("%n      %,10d  %s", x.getValue().get(), x.getKey())));
        return sb.toString();
    }

    public static String report() {
        return String.format("PRESENCE: %,d counts answered from maintained sets; %,d sets built (%,d cards "
                        + "tested), %,d dropped (their host moved), %,d cards drained, %,d re-tests%s | declined (Forge counts):%s",
                ANSWERED.get(), BUILT.get(), BUILD_CARDS.get(), DROPPED.get(), DRAINED.get(), RETESTS.get(),
                AUDIT ? String.format(" | AUDIT (-Daz.presenceaudit): %,d compared, %,d MISMATCH (MUST be 0):%s", AUDITED.get(),
                        MISMATCH.get(), top(MISMATCH_BY, 10)) : "", top(DECLINED_BY, 10));
    }
}
