package forge.azbridge;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

/**
 * the "last state" of the battlefields and graveyards as a position in a log of their changes, not a list.
 *
 * <p>With no last-state snapshot (Game.azLkiFor), Forge's last state of a zone is the live zone at the moment it is asked for: getLastStateBattlefield
 * built a new list of every battlefield card on every call, a zone-change table copied it again, and the table's
 * look-back trigger handling walked it. Here each game logs every change to its players' battlefields and graveyards
 * (a card added or removed at an index, a wholesale rewrite with the list it replaced, a battlefield renumbering its
 * order keys, a card phasing), and a snapshot is the log's length when it was asked for. "Was this card there then,
 * and as which object" is answered from the zone's id table and the log entries after that position; the list itself
 * is built (the current zone with the later entries undone, newest first) only for a reader that iterates it.
 *
 * <p>*** EVERY WRITE TO A LOGGED ZONE'S LIST MUST BE LOGGED. *** A write the log misses makes every later answer about
 * that zone wrong without an error. Zone's add, remove, reorder, setCards, removeAllCards and sort log; Card's phasing
 * setter logs. -Daz.lkilogaudit builds Forge's list beside every snapshot and compares every answer, the built order,
 * and every look-back registration skipped.
 */
public final class BfLog {
    public static final boolean AUDIT = AzFlags.on("lkilogaudit");
    public static final boolean WHO = AzFlags.on("lkilogwho");
    private static final Map<String, AtomicLong> WHO_BY = new java.util.concurrent.ConcurrentHashMap<>();

    static void who(String k) {
        WHO_BY.computeIfAbsent(k, x -> new AtomicLong()).incrementAndGet();
    }

    static final int ADD = 0, REMOVE = 1, WHOLE = 2, PHASE = 3, RENUMBER = 4, REORDER = 5;

    static final class Rec {
        final int seq;
        final Zone z;
        final Card c;
        final int kind;
        final int index;
        /** The card's battlefield order key when it was added or removed (sbaorder). */
        final double key;
        /** REMOVE: the seq of the entry that added this object (-1: there before the log began). */
        final int addSeq;
        /** REMOVE: whether the card was phased out when it left. */
        final boolean phased;
        /** WHOLE: the list the rewrite replaced. */
        final List<Card> old;

        Rec(int seq, Zone z, Card c, int kind, int index, double key, int addSeq, boolean phased, List<Card> old) {
            this.seq = seq;
            this.z = z;
            this.c = c;
            this.kind = kind;
            this.index = index;
            this.key = key;
            this.addSeq = addSeq;
            this.phased = phased;
            this.old = old;
        }
    }

    final ArrayList<Rec> recs = new ArrayList<>();
    /** REMOVE entries by card id, oldest first. */
    final HashMap<Integer, ArrayList<Rec>> removedById = new HashMap<>();
    /** PHASE entries by card (identity), oldest first. */
    final IdentityHashMap<Card, ArrayList<Rec>> phasedByCard = new IdentityHashMap<>();
    /** Per zone: the seq of its last WHOLE entry and of its last WHOLE-or-RENUMBER entry (-1: none). */
    final IdentityHashMap<Zone, int[]> lastWhole = new IdentityHashMap<>();
    int lastPhase = -1;

    public static final AtomicLong SNAPSHOTS = new AtomicLong(), BUILT = new AtomicLong(), ASKED = new AtomicLong(),
            ASKED_BY_LIST = new AtomicLong(), RECORDS = new AtomicLong(), LB_DEPARTED = new AtomicLong(),
            LB_BY_LIST = new AtomicLong(), LB_ENTERED = new AtomicLong(), AUDITED = new AtomicLong(), WRONG = new AtomicLong(),
            UNDO_MISMATCH = new AtomicLong(), WHOLES = new AtomicLong();
    private static final Map<String, AtomicLong> WRONG_BY = new java.util.concurrent.ConcurrentHashMap<>();

    public static BfLog of(Game g) {
        Object o = g.azBfLog;
        if (o == null) {
            o = new BfLog();
            g.azBfLog = o;
        }
        return (BfLog) o;
    }

    public int pos() {
        return recs.size();
    }

    /** Whether writes to this zone are logged: a player's own battlefield or graveyard in a game, not an LKI copy's. */
    public static boolean logs(Zone z) {
        if (z == null) {
            return false;
        }
        final ZoneType zt = z.getZoneType();
        if (zt != ZoneType.Battlefield && zt != ZoneType.Graveyard) {
            return false;
        }
        final Player p = z.getPlayer();
        return p != null && z.azGame() != null && !z.azGame().azBfQuiet && p.getZone(zt) == z
                && IncStatics.LKI_COPYING.get()[0] == 0;
    }

    private static int zi(Zone z) {
        return z.getZoneType() == ZoneType.Battlefield ? 0 : 1;
    }

    private Rec put(Zone z, Card c, int kind, int index, double key, int addSeq, boolean phased, List<Card> old) {
        final Rec r = new Rec(recs.size(), z, c, kind, index, key, addSeq, phased, old);
        recs.add(r);
        RECORDS.incrementAndGet();
        return r;
    }

    // ---------------------------------------------------------------- the zone's writes

    public static void added(Zone z, Card c, int index) {
        if (!logs(z)) {
            return;
        }
        final BfLog l = of(z.azGame());
        final Rec r = l.put(z, c, ADD, index, c.azZonePos, -1, false, null);
        c.azLogAdd[zi(z)] = r.seq;
    }

    public static void removed(Zone z, Card c, int index) {
        if (!logs(z)) {
            return;
        }
        final BfLog l = of(z.azGame());
        final Rec r = l.put(z, c, REMOVE, index, c.azZonePos, c.azLogAdd[zi(z)], c.isPhasedOut(), null);
        l.removedById.computeIfAbsent(c.getId(), k -> new ArrayList<>()).add(r);
    }

    /** A wholesale rewrite of the zone's list (setCards, clear, sort, reorder): {@code old} is the list it replaced. */
    public static void whole(Zone z, List<Card> old) {
        if (!logs(z)) {
            return;
        }
        final BfLog l = of(z.azGame());
        WHOLES.incrementAndGet();
        final Rec r = l.put(z, null, WHOLE, -1, 0, -1, false, new ArrayList<>(old));
        l.lastWhole.computeIfAbsent(z, k -> new int[]{-1, -1});
        l.lastWhole.get(z)[0] = r.seq;
        l.lastWhole.get(z)[1] = r.seq;
    }

    /** The cards a wholesale rewrite put in: each is the zone's from here (its add entry, for membership). */
    public static void wholeAdded(Zone z, Iterable<Card> now) {
        if (!logs(z)) {
            return;
        }
        final int seq = of(z.azGame()).recs.size() - 1;
        for (final Card c : now) {
            c.azLogAdd[zi(z)] = seq;
        }
    }

    /** The zone's order changed, its cards did not (reorder, sort): {@code old} is the order it replaced. */
    public static void reordered(Zone z, List<Card> old) {
        if (!logs(z)) {
            return;
        }
        final BfLog l = of(z.azGame());
        WHOLES.incrementAndGet();
        final Rec r = l.put(z, null, REORDER, -1, 0, -1, false, new ArrayList<>(old));
        l.lastWhole.computeIfAbsent(z, k -> new int[]{-1, -1})[1] = r.seq;
    }

    public static void renumbered(Zone z) {
        if (!logs(z)) {
            return;
        }
        final BfLog l = of(z.azGame());
        final Rec r = l.put(z, null, RENUMBER, -1, 0, -1, false, null);
        l.lastWhole.computeIfAbsent(z, k -> new int[]{-1, -1})[1] = r.seq;
    }

    public static void phased(Card c) {
        if (c == null) {
            return;
        }
        final Zone z = c.getZone();
        if (!logs(z) || z.getZoneType() != ZoneType.Battlefield) {
            return;
        }
        final BfLog l = of(z.azGame());
        final Rec r = l.put(z, c, PHASE, -1, 0, -1, false, null);
        l.phasedByCard.computeIfAbsent(c, k -> new ArrayList<>()).add(r);
        l.lastPhase = r.seq;
    }

    // ---------------------------------------------------------------- answers at a position

    /** Whether a wholesale rewrite of a {@code zt} zone came after {@code p} (membership must then be read from the list). */
    public boolean wholeAfter(int p, ZoneType zt, boolean orRenumber) {
        for (final Map.Entry<Zone, int[]> e : lastWhole.entrySet()) {
            if (e.getKey().getZoneType() == zt && e.getValue()[orRenumber ? 1 : 0] >= p) {
                return true;
            }
        }
        return false;
    }

    /** Whether {@code c} was phased out at {@code p}, given its state {@code at} the seq {@code until} (exclusive). */
    private boolean phasedAt(int p, Card c, boolean at, int until) {
        if (lastPhase < p) {
            return at;
        }
        final ArrayList<Rec> ps = phasedByCard.get(c);
        if (ps == null) {
            return at;
        }
        boolean v = at;
        for (int i = ps.size() - 1; i >= 0; i--) {
            final Rec r = ps.get(i);
            if (r.seq < p) {
                break;
            }
            if (r.seq < until) {
                v = !v;
            }
        }
        return v;
    }

    /**
     * The object with this id that the {@code zt} zones held at {@code p} (and, for the battlefield, did not hold phased
     * out), or null. Only when no wholesale rewrite of such a zone came after {@code p}.
     */
    Card memberAt(Game g, int p, ZoneType zt, int id) {
        final int zi = zt == ZoneType.Battlefield ? 0 : 1;
        Card cand = null;
        boolean ph = false;
        for (final Player pl : g.getPlayers()) {
            final Card o = Game.azZoneCardById(pl.getZone(zt), id);
            if (o != null && o.azLogAdd[zi] < p) {
                cand = o;
                ph = zi == 0 && phasedAt(p, o, o.isPhasedOut(), Integer.MAX_VALUE);
                break;
            }
        }
        if (cand == null) {
            final ArrayList<Rec> rs = removedById.get(id);
            if (rs != null) {
                for (final Rec r : rs) {
                    if (r.seq >= p && r.addSeq < p && r.z.getZoneType() == zt) {
                        cand = r.c;
                        ph = zi == 0 && phasedAt(p, r.c, r.phased, r.seq);
                        break;
                    }
                }
            }
        }
        return cand == null || ph ? null : cand;
    }

    /** The {@code zt} zones' cards at {@code p}, in Forge's order (player by player, each zone's list, phased-out left out). */
    List<Card> listAt(Game g, int p, ZoneType zt) {
        BUILT.incrementAndGet();
        final List<Card> out = new ArrayList<>();
        for (final Player pl : g.getPlayers()) {
            final Zone z = pl.getZone(zt);
            final List<Card> l = new ArrayList<>(zt == ZoneType.Battlefield
                    ? ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false) : z.getCards());
            for (int i = recs.size() - 1; i >= p; i--) {
                final Rec r = recs.get(i);
                if (r.z != z) {
                    continue;
                }
                switch (r.kind) {
                    case ADD:
                        if (r.index >= 0 && r.index < l.size() && l.get(r.index) == r.c) {
                            l.remove(r.index);
                        } else {
                            UNDO_MISMATCH.incrementAndGet();
                            l.remove(r.c);
                        }
                        break;
                    case REMOVE:
                        l.add(Math.min(Math.max(r.index, 0), l.size()), r.c);
                        break;
                    case WHOLE:
                    case REORDER:
                        l.clear();
                        l.addAll(r.old);
                        break;
                    default:
                        break;
                }
            }
            for (final Card c : l) {
                if (zt != ZoneType.Battlefield) {
                    out.add(c);
                    continue;
                }
                // phased out at p: its state now (or as it left), with the later toggles undone
                final ArrayList<Rec> rs = removedById.get(c.getId());
                Rec left = null;
                if (rs != null) {
                    for (final Rec r : rs) {
                        if (r.seq >= p && r.c == c && r.z == z) {
                            left = r;
                            break;
                        }
                    }
                }
                final boolean ph = left != null ? phasedAt(p, c, left.phased, left.seq) : phasedAt(p, c, c.isPhasedOut(), Integer.MAX_VALUE);
                if (!ph) {
                    out.add(c);
                }
            }
        }
        return out;
    }

    // ---------------------------------------------------------------- look-back triggers

    /**
     * The battlefield cards held at {@code p} whose look-back registration can do anything: the ones that left since (or
     * phased), in the snapshot's order. A card still there registers nothing: its look-back triggers are its live ones,
     * already active by id or inactive for the same reason. Null when a rewrite or renumbering came after {@code p} (the
     * caller walks the built list).
     */
    List<Card> departedSince(Game g, int p) {
        final IdentityHashMap<Card, double[]> at = departedPlaces(g, p);
        if (at == null) {
            return null;
        }
        final List<Card> out = new ArrayList<>(at.keySet());
        out.sort((a, b) -> {
            final double[] x = at.get(a), y = at.get(b);
            return x[0] != y[0] ? Double.compare(x[0], y[0]) : Double.compare(x[1], y[1]);
        });
        LB_DEPARTED.addAndGet(out.size());
        return out;
    }

    /**
     * The battlefield cards held at {@code p} among {@code carriers} (the cards there now that were there then) and the ones
     * that left since, in the last state's order (player, then battlefield order key); null when a rewrite or renumbering
     * came after {@code p}. For a reader that wants only the cards carrying something.
     */
    List<Card> heldThen(Game g, int p, Iterable<Card> carriers) {
        final IdentityHashMap<Card, double[]> at = departedPlaces(g, p);
        if (at == null) {
            return null;
        }
        for (final Card c : carriers) {
            if (c.isInZone(ZoneType.Battlefield) && !at.containsKey(c) && memberAt(g, p, ZoneType.Battlefield, c.getId()) == c) {
                at.put(c, new double[]{g.getPlayers().indexOf(c.getZone().getPlayer()), c.azZonePos});
            }
        }
        final List<Card> out = new ArrayList<>(at.keySet());
        out.sort((a, b) -> {
            final double[] x = at.get(a), y = at.get(b);
            return x[0] != y[0] ? Double.compare(x[0], y[0]) : Double.compare(x[1], y[1]);
        });
        return out;
    }

    private IdentityHashMap<Card, double[]> departedPlaces(Game g, int p) {
        if (wholeAfter(p, ZoneType.Battlefield, true)) {
            LB_BY_LIST.incrementAndGet();
            return null;
        }
        final IdentityHashMap<Card, double[]> at = new IdentityHashMap<>();
        for (int i = p; i < recs.size(); i++) {
            final Rec r = recs.get(i);
            if (r.z.getZoneType() != ZoneType.Battlefield || r.c == null || at.containsKey(r.c)) {
                continue;
            }
            if (r.kind == REMOVE || r.kind == PHASE) {
                if (memberAt(g, p, ZoneType.Battlefield, r.c.getId()) != r.c) {
                    continue;
                }
                final double key = r.kind == REMOVE ? r.key : r.c.azZonePos;
                at.put(r.c, new double[]{g.getPlayers().indexOf(r.z.getPlayer()), key});
            }
        }
        return at;
    }

    /** The cards on the battlefield now that it did not hold at {@code p}: added (or phased in) since. */
    List<Card> enteredSince(Game g, int p) {
        final List<Card> out = new ArrayList<>();
        final java.util.Set<Card> seen = java.util.Collections.newSetFromMap(new IdentityHashMap<>());
        for (int i = p; i < recs.size(); i++) {
            final Rec r = recs.get(i);
            if (r.z.getZoneType() != ZoneType.Battlefield) {
                continue;
            }
            final Iterable<Card> cs = r.kind == WHOLE ? r.z.getCards() : r.c == null ? List.<Card>of() : List.of(r.c);
            for (final Card c : cs) {
                if (seen.add(c) && c.isInPlay() && memberAt(g, p, ZoneType.Battlefield, c.getId()) == null) {
                    out.add(c);
                }
            }
        }
        LB_ENTERED.addAndGet(out.size());
        return out;
    }

    // ---------------------------------------------------------------- audit and readout

    static void audit(boolean same, String what) {
        AUDITED.incrementAndGet();
        if (!same) {
            WRONG.incrementAndGet();
            WRONG_BY.computeIfAbsent(what, k -> new AtomicLong()).incrementAndGet();
            if (WRONG.get() <= 10) {
                System.out.println("[lkilog] WRONG " + what);
            }
        }
    }

    /** The departed list against Forge's whole walk: in its order, and every card left out registers nothing. */
    public static void auditDeparted(Game g, BfSnapshot s, List<Card> dep) {
        final List<Card> stock = s.stockList();
        if (stock == null) {
            return;
        }
        int last = -1;
        boolean ordered = true;
        final java.util.Set<Card> in = java.util.Collections.newSetFromMap(new IdentityHashMap<>());
        for (final Card c : dep) {
            int at = -1;
            for (int i = 0; i < stock.size(); i++) {
                if (stock.get(i) == c) {
                    at = i;
                    break;
                }
            }
            ordered &= at > last;
            last = at;
            in.add(c);
        }
        audit(ordered, "departed order " + dep + " vs Forge " + stock);
        for (final Card c : stock) {
            if (!in.contains(c)) {
                audit(!g.getTriggerHandler().azWouldRegisterLTB(g.azLkiFor(c)), "a card left out of the departed would register: " + c);
            }
        }
    }

    public static void auditSet(boolean same, String what) {
        audit(same, what);
    }

    public static String report() {
        return String.format("LAST STATE LOG (-Daz.lkilog): %,d snapshots, %,d membership answers from the log, %,d from a built "
                        + "list, %,d lists built (a reader iterated); %,d entries; look-back: %,d departed registered, %,d "
                        + "entered checked, %,d walked a built list (rewrite after the snapshot); %,d wholesale rewrites or "
                        + "sorts logged with their old list; undo mismatches %,d (MUST be 0) "
                        + "| audit %,d compared, %,d WRONG (MUST be 0) %s",
                SNAPSHOTS.get(), ASKED.get(), ASKED_BY_LIST.get(), BUILT.get(), RECORDS.get(), LB_DEPARTED.get(), LB_ENTERED.get(),
                LB_BY_LIST.get(), WHOLES.get(), UNDO_MISMATCH.get(), AUDITED.get(), WRONG.get(), WRONG_BY) + (WHO ? " | built by " + WHO_BY : "");
    }
}
