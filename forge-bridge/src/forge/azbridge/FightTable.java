package forge.azbridge;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;

/**
 * Forge's fight predictions (a band: one attacker and its blockers) and unblocked damage, kept ONCE
 * PER JVM, shared by every game, replay and lookahead copy, and keyed by what the fight is -- never by card ids,
 * timestamps or player objects -- so "a 2/2 Grizzly Bears blocks a 3/3 Hill Giant" is predicted once for every game
 * that meets it. The key ({@link CombatSolver}'s global signatures) holds each creature's combat state by content
 * (name, power, toughness, damage, keywords, counters, attachments by name, its controller's seat), the attacker's
 * target, and only the board effects that can reach a fight (combat triggers, damage-changing statics, replacement
 * effects), each by its card's name, state, seat and trait text -- plus the whole board by content when such an effect
 * reads it. A fight the key cannot express (a card whose signature cannot be read) is not kept.
 *
 * <p>A stored band records its blockers by POSITION and the life it gains by SEAT, so it is rebuilt against the asking
 * game's own cards and players. Each entry keeps the draws its prediction made on the search's generator, and a hit
 * replays them (MyRandom.burn): which games met a fight first must not move any search's random stream. -Daz.solvermemoaudit=N recomputes every Nth hit and compares; a mismatch is a key that
 * misses an input, and must stay 0.
 */
final class FightTable {
    private static final int CAP = 2_000_000;

    static final Map<String, Object> BANDS = new ConcurrentHashMap<>();
    /** Unblocked damage by key: {damage, the draws its prediction made (-1 unknown)}, replayed on a hit. */
    static final Map<String, long[]> UNBLOCKED = new ConcurrentHashMap<>();
    static final LongAdder HITS = new LongAdder(), MISSES = new LongAdder(), UNKEYABLE = new LongAdder(),
            AUDITED = new LongAdder(), MISMATCH = new LongAdder(), U_HITS = new LongAdder(), U_MISSES = new LongAdder(),
            LIVE_AUDITED = new LongAdder(), LIVE_MISMATCH = new LongAdder(), LIVE_DRAWS = new LongAdder();
    static final java.util.concurrent.atomic.AtomicLong AUDIT_TICK = new java.util.concurrent.atomic.AtomicLong();

    private FightTable() {
    }

    static void capCheck() {
        if (BANDS.size() > CAP) {
            BANDS.clear();
        }
        if (UNBLOCKED.size() > CAP) {
            UNBLOCKED.clear();
        }
    }

    static String report() {
        return String.format("FIGHT TABLE (per JVM, keyed by content): fights %,d reused, %,d predicted"
                        + " (%,d held); unblocked %,d reused, %,d predicted; %,d not keyable; audit %,d compared, %,d"
                        + " MISMATCHED; the search's band table: audit %,d hits compared, %,d MISMATCHED, %,d draws a fresh"
                        + " prediction would have made", HITS.sum(), MISSES.sum(), BANDS.size(), U_HITS.sum(), U_MISSES.sum(),
                UNKEYABLE.sum(), AUDITED.sum(), MISMATCH.sum(), LIVE_AUDITED.sum(), LIVE_MISMATCH.sum(), LIVE_DRAWS.sum());
    }
}
