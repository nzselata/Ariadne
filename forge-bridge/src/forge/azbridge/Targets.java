package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;
import forge.game.zone.ZoneType;

/**
 * "how many legal targets does this targeted ability have" (TargetRestrictions.getNumCandidates, asked by
 * enumeration's isFullyTargetable for every targeted candidate) from MAINTAINED sets. Each targeted (sub-)ability keeps
 * the ids of the cards in its target zones that it can target, and its place in the game's change log (the cards a typed
 * delta named, in order). At its next question it re-tests only the cards logged since then -- each alone, with Forge's
 * own canTarget -- and rebuilds when its own source card changed (protection from the source's colour, its controller).
 * Players and stack items are counted at each question (two players, a short stack).
 *
 * <p>*** A CANTTARGET STATIC ON THE BOARD MAKES THE ANSWER READ BEYOND THE TARGET: then the count is Forge's, counted. ***
 * A held set lives on its ability object and is valid only there (a clone carries the field).
 */
public final class Targets {
    static final boolean AUDIT = AzFlags.on("dtargetsaudit");
    static final java.util.concurrent.atomic.LongAdder ASKED = new java.util.concurrent.atomic.LongAdder(),
            BUILT = new java.util.concurrent.atomic.LongAdder(), RETESTED = new java.util.concurrent.atomic.LongAdder(),
            VOLATILE = new java.util.concurrent.atomic.LongAdder(), WRONG = new java.util.concurrent.atomic.LongAdder(),
            EPOCHS = new java.util.concurrent.atomic.LongAdder();
    private static final int[] CANT_TARGET = modes("CantTarget");

    private Targets() {
    }

    private static int[] modes(String... names) {
        final java.util.List<Integer> out = new java.util.ArrayList<>();
        for (final String n : names) {
            try {
                out.add(forge.game.staticability.StaticAbilityMode.valueOf(n).ordinal());
            } catch (IllegalArgumentException ignored) {
                Failures.fail("Targets.modes", ignored);
                // absent in this build: nothing to read
            }
        }
        return out.stream().mapToInt(Integer::intValue).toArray();
    }

    /** The game's change log: card ids in the order typed deltas named them (drained from Deltas.TARGETS). */
    private static final class Log {
        int[] ids = new int[256];
        int n;
        /**
         * The CantTarget statics' epoch: it moves when their active carriers change, when a carrier is logged (a delta on
         * it), or when what their conditions read moves. A set built at another epoch is built again; within one, a
         * static's effect on a card changes only with the card, which the log retests.
         */
        int cantEpoch;
        int[] cantIds = new int[0];
        int cantPos;
        boolean lifeMoved;
        long gameKinds;

        void add(int id) {
            if (n == ids.length) {
                ids = java.util.Arrays.copyOf(ids, n * 2);
            }
            ids[n++] = id;
        }
    }

    private static final class Held {
        final SpellAbility owner;
        final int activator;
        final Game game;
        final int sourceId;
        final java.util.HashSet<Integer> cards = new java.util.HashSet<>();
        int pos;
        /** Diagnostic: the log position of the set's last full build. */
        int builtAt;
        /** The CantTarget epoch the set was built at. */
        int cantEpoch = -1;

        Held(SpellAbility owner, int activator, Game game, int sourceId) {
            this.owner = owner;
            this.activator = activator;
            this.game = game;
            this.sourceId = sourceId;
        }
    }

    private static Log log(Game g) {
        Log l = g.azTargetsLog instanceof Log ll ? ll : null;
        if (l == null) {
            l = new Log();
            g.azTargetsLog = l;
        }
        final Log fl = l;
        final Deltas.Sink sink = Deltas.sink(g, Deltas.TARGETS);
        sink.drainCards((id, k) -> fl.add(id));
        sink.drainPlayers((pid, k) -> fl.lifeMoved = true);
        fl.gameKinds |= sink.drainGame();
        // the CantTarget statics: their active carriers, read current
        final int[][] ids = new int[1][];
        final int reads = LegalMoves.azActiveCarrierIds(g, CANT_TARGET, ids);
        boolean moved = !java.util.Arrays.equals(ids[0], l.cantIds);
        for (int i = l.cantPos; i < l.n && !moved; i++) {
            moved = java.util.Arrays.binarySearch(ids[0], l.ids[i]) >= 0;
        }
        moved |= (reads & LegalMoves.AZ_READS_CARDS) != 0 && (l.cantPos < l.n || l.lifeMoved)
                || (reads & LegalMoves.AZ_READS_TURN) != 0 && (l.gameKinds & Deltas.TURN) != 0L
                || (reads & LegalMoves.AZ_READS_PHASE) != 0 && (l.gameKinds & (Deltas.PHASE | Deltas.STACK)) != 0L;
        if (moved) {
            l.cantEpoch++;
            EPOCHS.increment();
        }
        l.cantIds = ids[0];
        l.cantPos = l.n;
        l.lifeMoved = false;
        l.gameKinds = 0L;
        return l;
    }

    /** Diagnostic: every zone whose list holds an object of this id. */
    private static String azZonesHolding(Game g, int id) {
        final StringBuilder b = new StringBuilder();
        for (final forge.game.player.Player p : g.getPlayers()) {
            for (final ZoneType zt : new ZoneType[]{ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Hand, ZoneType.Exile,
                    ZoneType.Library}) {
                for (final Card x : p.getZone(zt).getCards()) {
                    if (x.getId() == id) {
                        b.append(p.getZone(zt)).append(' ');
                    }
                }
            }
        }
        for (final Card x : g.getStackZone().getCards()) {
            if (x.getId() == id) {
                b.append("Stack ");
            }
        }
        return b.toString();
    }

    /** Diagnostic: the zone's own list holds a card of this id (or, with {@code obj}, that object). */
    private static boolean azListHas(forge.game.zone.Zone z, int id, Card obj) {
        if (z == null) {
            return false;
        }
        for (final Card x : z.getCards()) {
            if (x.getId() == id && (obj == null || x == obj)) {
                return true;
            }
        }
        return false;
    }

    private static boolean inZones(Card c, TargetRestrictions tgt) {
        final forge.game.zone.Zone z = c.getZone();
        return z != null && tgt.getZone().contains(z.getZoneType()) && z.contains(c)
                && !(z.getZoneType() == ZoneType.Battlefield && c.isPhasedOut());
    }

    private static void build(SpellAbility sa, TargetRestrictions tgt, Held h, Log l) {
        BUILT.increment();
        h.cards.clear();
        tgt.applyTargetTextChanges(sa);
        for (final Card c : h.game.getCardsIn(tgt.getZone())) {
            if (sa.canTarget(c)) {
                h.cards.add(c.getId());
            }
        }
        h.pos = l.n;
        h.builtAt = l.n;
        h.cantEpoch = l.cantEpoch;
    }

    private static int stockCount(SpellAbility sa) {
        return sa.getTargetRestrictions().getNumCandidates(sa);
    }

    /** TargetRestrictions.getNumCandidates(sa), from the ability's maintained set (see the class note). */
    public static int count(SpellAbility sa) {
        ASKED.increment();
        final Player act = sa.getActivatingPlayer();
        final Game g = act == null ? null : act.getGame();
        if (g == null || XTargets.readsX(sa)) {
            // no game, or a restriction that reads the ability's X: no card event moves that set, so it is not held
            VOLATILE.increment();
            return stockCount(sa);
        }
        final TargetRestrictions tgt = sa.getTargetRestrictions();
        final Held h = sync(sa, act, g, tgt);
        final Log l = (Log) g.azTargetsLog;   // the audit's diagnostics read it (sync drained it already)
        final Card src = sa.getHostCard();
        int num = h.cards.size();
        for (final Player p : g.getPlayers()) {
            if (sa.canTarget(p)) {
                num++;
            }
        }
        if (tgt.getZone().contains(ZoneType.Stack)) {
            for (final forge.game.spellability.SpellAbilityStackInstance si : g.getStack()) {
                if (sa.canTargetSpellAbility(si.getSpellAbility())) {
                    num++;
                }
            }
        }
        if (AUDIT) {
            final int stock = stockCount(sa);
            if (stock != num && WRONG.sum() < 20) {
                // which cards differ, and what the log has said about them since the set was built
                final StringBuilder d = new StringBuilder();
                for (final forge.game.GameObject o : tgt.getAllCandidates(sa, false)) {
                    if (!(o instanceof Card)) {
                        d.append(" non-card ").append(o);
                    }
                    if (o instanceof Card c && !h.cards.contains(c.getId())) {
                        int lastLogged = -1;
                        for (int i = 0; i < l.n; i++) {
                            if (l.ids[i] == c.getId()) {
                                lastLogged = i;
                            }
                        }
                        final Card byId = g.azFindBuilt(c.getId());
                        d.append(" Forge-only ").append(c).append(" in ").append(c.getZone()).append(" canTarget ")
                                .append(sa.canTarget(c)).append(" inZones ").append(inZones(c, tgt)).append(" byId same ")
                                .append(byId == c).append(byId == null ? "" : " byId in " + byId.getZone()
                                        + " list has id " + azListHas(byId.getZone(), c.getId(), null)
                                        + " list has that object " + azListHas(byId.getZone(), c.getId(), byId)
                                        + " | live " + GameSession.isLiveGame(g)
                                        + " | zones holding id " + c.getId() + ": " + azZonesHolding(g, c.getId())
                                        + " | " + ZoneCarriers.explain(byId))
                                .append(" last logged at ").append(lastLogged).append(" set built/advanced to ").append(h.pos)
                                .append(" built ").append(h.builtAt);
                    }
                }
                for (final int id : h.cards) {
                    final Card c = g.azFindBuilt(id);
                    if (c == null || !sa.canTarget(c) || !inZones(c, tgt)) {
                        d.append(" held-only ").append(c == null ? "#" + id : c + " in " + c.getZone());
                    }
                }
                System.out.println("[dtargetsaudit] held " + num + ", Forge " + stock + " for " + sa + " on " + src
                        + " | " + SelfPlay.GAME_LABEL.get() + " turn " + g.getPhaseHandler().getTurn() + " | built "
                        + (h.pos) + "/" + l.n + d);
            }
            if (stock != num) {
                WRONG.increment();
            }
            return stock;
        }
        return num;
    }

    /** The ability's held set, brought up to the log (built at its first question, or again after a CantTarget epoch). */
    private static Held sync(SpellAbility sa, Player act, Game g, TargetRestrictions tgt) {
        final Log l = log(g);
        final Card src = sa.getHostCard();
        Held h = sa.azTgt instanceof Held hh && hh.owner == sa && hh.activator == act.getId() && hh.game == g ? hh : null;
        if (h == null) {
            h = new Held(sa, act.getId(), g, src == null ? -1 : src.getId());
            sa.azTgt = h;
            build(sa, tgt, h, l);
        } else if (h.cantEpoch != l.cantEpoch) {
            build(sa, tgt, h, l);   // a CantTarget static arrived, left or moved: the set is read again once
        } else if (h.pos < l.n) {
            tgt.applyTargetTextChanges(sa);
            boolean rebuild = false;
            for (int i = h.pos; i < l.n && !rebuild; i++) {
                rebuild = l.ids[i] == h.sourceId;
            }
            if (rebuild) {
                build(sa, tgt, h, l);
            } else {
                for (int i = h.pos; i < l.n; i++) {
                    final int id = l.ids[i];
                    RETESTED.increment();
                    final Card c = g.azFindBuilt(id);
                    if (c != null && inZones(c, tgt) && sa.canTarget(c)) {
                        h.cards.add(id);
                    } else {
                        h.cards.remove(id);
                    }
                }
                h.pos = l.n;
            }
        }
        return h;
    }

    /** ComputerUtilAbility.isFullyTargetable, each targeting sub-ability's count from its maintained set. */
    public static boolean fullyTargetable(SpellAbility sa) {
        if (XTargets.link(sa) != null && sa.getActivatingPlayer() != null) {
            return XTargets.targetable(sa, sa.getActivatingPlayer());
        }
        SpellAbility sub = sa;
        while (sub != null) {
            if (sub.usesTargeting() && count(sub) < sub.getMinTargets()) {
                return false;
            }
            sub = sub.getSubAbility();
        }
        return true;
    }

    public static String report() {
        return String.format("TARGETS: %,d counts asked, %,d sets built (a new ability object or "
                + "its source changed), %,d cards re-tested from the log, %,d counted by Forge (no game), %,d CantTarget epochs (a working static arrived, left or moved)%s", ASKED.sum(), BUILT.sum(),
                RETESTED.sum(), VOLATILE.sum(), EPOCHS.sum(),
                AUDIT ? String.format("; audit: %,d counts differed from Forge's (MUST be 0)", WRONG.sum()) : "");
    }
}
