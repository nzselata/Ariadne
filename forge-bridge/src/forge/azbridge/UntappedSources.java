package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.HashMap;

/**
 * each player's untapped mana sources ({@link RaceFeatures#untappedSources}: [total, then how many can make
 * W, U, B, R, G]) MAINTAINED per game: every battlefield card's contribution, kept by card id, and the sums per player.
 * A card's contribution is recomputed only when a delta names it on the kinds a source's model reads (Deltas.MANA_KINDS:
 * zone, controller, tapped, sickness, phasing, abilities, types, keywords...), and the sums move by the difference. The
 * players whose sums moved are remembered until the encoder's rows take them ({@link #takeMoved}), which is the only
 * signal that marks the rows reading mana. A combat overlay's hypothetical board still walks (RaceFeatures).
 * -Daz.encodeaudit compares every read with the walk.
 */
final class UntappedSources {
    static final java.util.concurrent.atomic.LongAdder READS = new java.util.concurrent.atomic.LongAdder(),
            RECOMPUTED = new java.util.concurrent.atomic.LongAdder(), AUDITED = new java.util.concurrent.atomic.LongAdder();
    static final java.util.concurrent.atomic.AtomicLong WRONG = new java.util.concurrent.atomic.AtomicLong();

    private final Game g;
    /** Card id -> [its player id, then its six counts] (absent: it contributes nothing). */
    private final HashMap<Integer, int[]> contrib = new HashMap<>();
    /** Player id -> the six sums. */
    private final HashMap<Integer, int[]> sums = new HashMap<>();
    private final java.util.Set<Integer> moved = new java.util.HashSet<>();

    UntappedSources(Game g) {
        this.g = g;
        Deltas.sink(g, Deltas.UNTAPPED).drainCards((id, k) -> { });   // the build below reads the board as it is now
        for (final Player p : g.getPlayers()) {
            sums.put(p.getId(), new int[6]);
            for (final Card c : p.getCardsIn(ZoneType.Battlefield)) {
                final int[] v = contribution(c);
                if (v != null) {
                    contrib.put(c.getId(), v);
                    add(v, 1);
                }
            }
        }
    }

    /** RaceFeatures.untappedSources' test for one card on its controller's battlefield: [player id, six counts] or null. */
    private int[] contribution(Card c) {
        if (c == null || c.isTapped() || c.isPhasedOut()) {
            return null;
        }
        final forge.game.zone.Zone z = c.getZone();
        if (z == null || z.getZoneType() != ZoneType.Battlefield || z.getPlayer() == null) {
            return null;
        }
        boolean any = false;
        for (forge.game.spellability.SpellAbility ma : c.getManaAbilities()) {
            if (c.isCreature() && c.isSick() && ma.getPayCosts() != null && ma.getPayCosts().hasTapCost()) {
                continue;
            }
            any = true;
        }
        if (!any) {
            final int[] u = RaceFeatures.untapperSource(c);
            if (u == null) {
                return null;
            }
            final int[] v = new int[7];
            v[0] = z.getPlayer().getId();
            System.arraycopy(u, 0, v, 1, 6);
            return v;
        }
        final int[] v = new int[7];
        v[0] = z.getPlayer().getId();
        v[1] = 1;
        for (int k = 0; k < 5; k++) {
            final String col = "WUBRG".substring(k, k + 1);
            for (forge.game.spellability.SpellAbility ma : c.getManaAbilities()) {
                if (RaceFeatures.canProduce(ma, col, c)) {
                    v[k + 2] = 1;
                    break;
                }
            }
        }
        return v;
    }

    private void add(int[] v, int sign) {
        final int[] s = sums.computeIfAbsent(v[0], x -> new int[6]);
        for (int i = 0; i < 6; i++) {
            s[i] += sign * v[i + 1];
        }
    }

    /** The cards the deltas named, recomputed; the players whose sums moved are remembered. */
    private void drain() {
        Deltas.sink(g, Deltas.UNTAPPED).drainCards((id, k) -> {
            RECOMPUTED.increment();
            final int[] was = contrib.remove(id);
            final int[] now = contribution(g.azFindBuilt(id));
            if (java.util.Arrays.equals(was, now)) {
                if (now != null) {
                    contrib.put(id, now);
                }
                return;
            }
            if (was != null) {
                add(was, -1);
                moved.add(was[0]);
            }
            if (now != null) {
                contrib.put(id, now);
                add(now, 1);
                moved.add(now[0]);
            }
        });
    }

    /** The player's sums now (read-only: the caller must not write into it). */
    int[] of(Player p) {
        READS.increment();
        drain();
        final int[] s = sums.computeIfAbsent(p.getId(), x -> new int[6]);
        if (EncodeRows.AUDIT) {
            AUDITED.increment();
            final int[] walk = RaceFeatures.untappedSources(p);
            if (!java.util.Arrays.equals(walk, s) && WRONG.incrementAndGet() <= 10) {
                System.out.println("[untappedaudit] " + p + " kept " + java.util.Arrays.toString(s) + " walk "
                        + java.util.Arrays.toString(walk) + " | " + SelfPlay.GAME_LABEL.get());
            }
        }
        return s;
    }

    /** The players whose sums moved since the last call. */
    java.util.Set<Integer> takeMoved() {
        drain();
        if (moved.isEmpty()) {
            return java.util.Set.of();
        }
        final java.util.Set<Integer> out = new java.util.HashSet<>(moved);
        moved.clear();
        return out;
    }

    /** The game's maintained sums for {@code p}, or null (no kept state, or a combat overlay's board). */
    static int[] kept(Player p) {
        final Game g = p == null ? null : p.getGame();
        if (!CombatOverlay.active() && g != null && g.azEncodeRows instanceof EncodeRows.State st
                && st.sources != null) {
            return st.sources.of(p);
        }
        return null;
    }

    static String report() {
        return String.format(" | UNTAPPED SOURCES: %,d reads, %,d cards recomputed%s", READS.sum(), RECOMPUTED.sum(),
                EncodeRows.AUDIT ? String.format(", audit %,d compared, %,d WRONG (MUST be 0)", AUDITED.sum(), WRONG.get())
                        : "");
    }
}
