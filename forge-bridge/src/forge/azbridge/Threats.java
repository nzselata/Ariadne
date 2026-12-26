package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;

/**
 * AltAnswers.threat as MAINTAINED sums. For an opponent's card t, threat reads two things of OUR cards: what
 * share of our nonland hand, library and battlefield cards t's first answering targeting spell answers, and how many of
 * our hand and library cards answer t. Both are sums over our cards, so each of our cards keeps its contribution per
 * tracked t: a card delta on one of ours subtracts its old contribution and adds the one computed from the card now; a
 * delta on t drops t's entry (the next question builds it from our zones once). An entry whose damage or toughness
 * amounts count the board (non-numeric NumDmg / NumDef, on either side) is rebuilt on any card change. -Daz.threataudit
 * compares every answer with AltAnswers.threat.
 */
final class Threats {
    static final boolean AUDIT = AzFlags.on("threataudit");
    static final java.util.concurrent.atomic.LongAdder ASKED = new java.util.concurrent.atomic.LongAdder(),
            BUILT = new java.util.concurrent.atomic.LongAdder(), BUILD_CARDS = new java.util.concurrent.atomic.LongAdder(),
            RETESTS = new java.util.concurrent.atomic.LongAdder(), DROPPED = new java.util.concurrent.atomic.LongAdder(),
            VOLATILE = new java.util.concurrent.atomic.LongAdder(), AUDITED = new java.util.concurrent.atomic.LongAdder(),
            WRONG = new java.util.concurrent.atomic.LongAdder();
    private static final int CAT_NONE = 0, CAT_HAND = 1, CAT_LIB = 2, CAT_BF = 3;

    private Threats() {
    }

    private static final class Entry {
        final Player me;
        final Player them;
        final Card t;
        final int tId;
        /** t's targeting spells, in order: the targeting part, whether it counters, its valid targets. */
        final List<SpellAbility> xs = new ArrayList<>();
        final List<Boolean> counters = new ArrayList<>();
        final List<String[]> valids = new ArrayList<>();
        /** Per card of ours: {category, nonland, A-answers bitmask over t's spells, B (0 none, 1 hand answer, 2 library)}. */
        final HashMap<Integer, int[]> contrib = new HashMap<>();
        int tot, totH, ours, libAns;
        int[] hit, hitH;
        boolean volatileAmounts;

        Entry(Player me, Card t) {
            this.me = me;
            this.them = t.getOwner();
            this.t = t;
            this.tId = t.getId();
        }
    }

    private static final class State {
        final HashMap<Long, Entry> byKey = new HashMap<>();
    }

    private static State state(Game g) {
        if (g.azThreats instanceof State s) {
            return s;
        }
        final State s = new State();
        g.azThreats = s;
        return s;
    }

    private static boolean countsBoard(SpellAbility x) {
        for (SpellAbility y = x; y != null; y = y.getSubAbility()) {
            for (final String k : new String[]{"NumDmg", "NumDef"}) {
                final String v = y.getParam(k);
                if (v != null && !v.matches("-?[0-9]+")) {
                    return true;
                }
            }
        }
        return false;
    }

    private static int category(Entry e, Card c) {
        final Zone z = c.getZone();
        if (z == null || z.getPlayer() != e.me) {
            return CAT_NONE;
        }
        final ZoneType zt = z.getZoneType();
        if (zt == ZoneType.Hand) {
            return CAT_HAND;
        }
        if (zt == ZoneType.Library) {
            return CAT_LIB;
        }
        if (zt == ZoneType.Battlefield && !c.isPhasedOut()) {
            return CAT_BF;
        }
        return CAT_NONE;
    }

    /** One card of ours, exactly as AltAnswers.threat's loops read it. */
    private static int[] contribution(Entry e, Card c) {
        final int cat = category(e, c);
        if (cat == CAT_NONE) {
            return null;
        }
        final int nonland = c.isLand() ? 0 : 1;
        int mask = 0;
        if (nonland == 1) {
            for (int i = 0; i < e.xs.size(); i++) {
                final SpellAbility x = e.xs.get(i);
                final boolean ctr = e.counters.get(i);
                if (cat == CAT_BF && ctr) {
                    continue;                    // what is already on the battlefield cannot be countered
                }
                try {
                    final String[] valid = e.valids.get(i);
                    final boolean ans = cat == CAT_BF
                            ? (valid == null || c.isValid(valid, e.them, e.t, x))
                              && (ctr ? AltAnswers.answers(x, c, true) : c.isPermanent() && AltAnswers.answers(x, c, false))
                            : AltAnswers.answersPrinted(x, c, e.them, ctr);
                    if (ans) {
                        mask |= 1 << i;
                    }
                } catch (RuntimeException ex) {
                    Failures.fail("Threats.contribution.answer", ex);
                    // AltAnswers.threat counts the failure and moves on; the card answers nothing for this spell
                }
            }
        }
        int b = 0;
        if (cat == CAT_HAND || cat == CAT_LIB) {
            for (final SpellAbility s : c.getSpells()) {
                final SpellAbility x = AltAnswers.targetingOf(s);
                if (x == null) {
                    continue;
                }
                if (countsBoard(x)) {
                    e.volatileAmounts = true;
                }
                try {
                    s.setActivatingPlayer(e.me);
                    x.setActivatingPlayer(e.me);
                    final TargetRestrictions tr = x.getTargetRestrictions();
                    final String[] valid = tr.getValidTgts();
                    final boolean zoneOk = e.t.isPermanent()
                            ? tr.getZone() == null || tr.getZone().contains(ZoneType.Battlefield)
                            : tr.getZone() != null && tr.getZone().contains(ZoneType.Stack);
                    final boolean ok = zoneOk && (e.t.isInZone(ZoneType.Battlefield)
                            ? (valid == null || e.t.isValid(valid, e.me, c, x)) && AltAnswers.answers(x, e.t, false)
                            : AltAnswers.answersPrinted(x, e.t, e.me, !e.t.isPermanent()));
                    if (ok) {
                        b = cat == CAT_HAND ? 1 : 2;
                    }
                    break;
                } catch (RuntimeException ex) {
                    Failures.fail("Threats.contribution.band", ex);
                    // as AltAnswers.threat: a failed spell is skipped
                }
            }
        }
        return new int[]{cat, nonland, mask, b};
    }

    private static void add(Entry e, int[] v, int sign) {
        if (v == null) {
            return;
        }
        if (v[1] == 1) {
            if (v[0] == CAT_HAND) {
                e.totH += sign;
            } else {
                e.tot += sign;
            }
            for (int i = 0; i < e.xs.size(); i++) {
                if ((v[2] & (1 << i)) != 0) {
                    if (v[0] == CAT_HAND) {
                        e.hitH[i] += sign;
                    } else {
                        e.hit[i] += sign;
                    }
                }
            }
        }
        if (v[3] == 1) {
            e.ours += sign;
        } else if (v[3] == 2) {
            e.libAns += sign;
        }
    }

    private static Entry build(Player me, Card t) {
        BUILT.increment();
        final Entry e = new Entry(me, t);
        for (final SpellAbility s : t.getSpells()) {
            final SpellAbility x = AltAnswers.targetingOf(s);
            if (x == null) {
                continue;
            }
            s.setActivatingPlayer(e.them);
            x.setActivatingPlayer(e.them);
            final TargetRestrictions tr = x.getTargetRestrictions();
            e.xs.add(x);
            e.counters.add(tr.getZone() != null && tr.getZone().contains(ZoneType.Stack));
            e.valids.add(tr.getValidTgts());
            if (countsBoard(x)) {
                e.volatileAmounts = true;
            }
        }
        e.hit = new int[e.xs.size()];
        e.hitH = new int[e.xs.size()];
        for (final ZoneType zt : new ZoneType[]{ZoneType.Hand, ZoneType.Library, ZoneType.Battlefield}) {
            for (final Card c : me.getCardsIn(zt)) {
                BUILD_CARDS.increment();
                final int[] v = contribution(e, c);
                if (v != null) {
                    e.contrib.put(c.getId(), v);
                    add(e, v, 1);
                }
            }
        }
        return e;
    }

    private static void drain(Game g, State s) {
        final Deltas.Sink sink = Deltas.sink(g, Deltas.THREATS);
        if (s.byKey.isEmpty()) {
            sink.drainCards((id, k) -> { });
            return;
        }
        final boolean[] any = {false};
        sink.drainCards((id, k) -> {
            any[0] = true;
            Card c = null;
            boolean looked = false;
            for (final java.util.Iterator<Entry> it = s.byKey.values().iterator(); it.hasNext(); ) {
                final Entry e = it.next();
                if (e.tId == id) {
                    DROPPED.increment();
                    it.remove();
                    continue;
                }
                if (!looked) {
                    c = g.azFindBuilt(id);
                    looked = true;
                }
                RETESTS.increment();
                add(e, e.contrib.remove(id), -1);
                final int[] v = c == null ? null : contribution(e, c);
                if (v != null) {
                    e.contrib.put(id, v);
                    add(e, v, 1);
                }
            }
        });
        if (any[0]) {
            s.byKey.values().removeIf(e -> {
                if (e.volatileAmounts) {
                    VOLATILE.increment();
                    return true;
                }
                return false;
            });
        }
    }

    /** AltAnswers.threat for {@code t}, from the maintained sums. */
    static float[] threat(Player me, Card t) {
        ASKED.increment();
        final Game g = me.getGame();
        final State s = state(g);
        drain(g, s);
        final long key = ((long) me.getId() << 32) | (t.getId() & 0xffffffffL);
        Entry e = s.byKey.get(key);
        if (e != null && e.t != t) {
            e = null;
        }
        if (e == null) {
            e = build(me, t);
            s.byKey.put(key, e);
        }
        int i = 0;
        while (i < e.xs.size() && e.hit[i] + e.hitH[i] == 0) {
            i++;
        }
        final int pick = e.xs.isEmpty() ? -1 : Math.min(i, e.xs.size() - 1);
        final double tot = pick < 0 ? 0 : e.tot, totH = pick < 0 ? 0 : e.totH;
        final double hit = pick < 0 ? 0 : e.hit[pick], hitH = pick < 0 ? 0 : e.hitH[pick];
        final int libN = me.getZone(ZoneType.Library).size();
        final float[] out = new float[]{totH > 0 ? (float) (hitH / totH) : 0f, tot > 0 ? (float) (hit / tot) : 0f,
                Math.min(e.ours, AltAnswers.CAP) / (float) AltAnswers.CAP, libN > 0 ? (float) e.libAns / libN : 0f};
        if (AUDIT) {
            AUDITED.increment();
            final float[] fresh = AltAnswers.threat(me, t);
            if (!java.util.Arrays.equals(out, fresh)) {
                WRONG.increment();
                if (WRONG.sum() <= 20) {
                    System.out.println("[threataudit] maintained " + java.util.Arrays.toString(out) + ", fresh "
                            + java.util.Arrays.toString(fresh) + " for " + t + " (ours: " + me + ")");
                }
            }
        }
        return out;
    }

    static String report() {
        return String.format("THREATS: %,d questions; %,d entries built (%,d cards read), %,d dropped (their card "
                        + "changed), %,d rebuilt for board-counting amounts, %,d card contributions re-tested%s", ASKED.sum(),
                BUILT.sum(), BUILD_CARDS.sum(), DROPPED.sum(), VOLATILE.sum(), RETESTS.sum(),
                AUDIT ? String.format("; audit: %,d compared, %,d WRONG (MUST be 0)", AUDITED.sum(), WRONG.sum()) : "");
    }
}
