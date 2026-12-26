package forge.azbridge;

import forge.ai.ComputerUtilCard;
import forge.ai.ComputerUtilCombat;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;


/**
 * *** THE RACE IS BUILT ONCE PER BOARD, NOT ONCE PER PLAN. *** Everything the race reads -- both sides' creatures,
 * their power, toughness and combat keywords, whether they survive lethal damage, whether they can attack next
 * turn, who can block whom, and for every attacker and blocker who kills whom -- is read off the cards ONCE, when
 * the solver first asks for a race (before any attacker of ours is declared, so an attacking bonus of this combat
 * does not count in next turn's race). A post-combat board is then only which creatures are gone, which of ours
 * are tapped, and the two life totals: three masks and two ints, the key of the clock memo. The memo is kept from
 * one declaration to the next while the board's fingerprint is unchanged. Up to 64 creatures a side; a bigger
 * board has no race board and is read card by card.
 *
 * <p>*** THE RACE. *** Each side attacks every turn with every creature that can attack, except one the other side
 * would EAT -- a creature at home that blocks it, kills it and survives. A trade does not keep an attacker home:
 * the defender declines it and swings back, and that is a race. At home are the creatures that do not attack and
 * the attackers with vigilance; fewer at home can let more attack, so the two sides' attackers are settled
 * together until nothing changes. A creature at home that blocks an attacker with neither dying (a wall) stops it
 * every turn; walls are matched to attackers exactly, for the most damage stopped. The rest comes off life. Only
 * when a hit would be lethal does the defender block with everything at home -- chumps and trades, matched
 * exactly -- and the deaths on both sides carry into the next turns. Their first attack comes right after this
 * combat, so our creatures tapped by it neither block it nor keep their attackers home. A board stall is a race in
 * which only what cannot be eaten attacks: a flyer nothing can block is still a clock.
 */
final class RaceBoard {
    /** A clock that never kills: the attack stops getting through and nothing more dies. */
    static final int NO_CLOCK = 99;
    /** Turns a race is simulated before it is called {@link #NO_CLOCK}. */
    static final int RACE_TURNS = 12;
    /** the smallest max(attackers, blockers at home) whose one-turn solve is memoised. */
    static final int RACE_TURN_MEMO_MIN = 4;
    static final ThreadLocal<RaceBoard> LAST = new ThreadLocal<>();

    final Player me;
    final Player opp;
    final Card[] mine;
    final Card[] theirs;
    private final Side sm;
    private final Side so;
    /** Ours attacking theirs, and theirs attacking ours. */
    private final Pair mOnT;
    private final Pair tOnM;
    private final String fingerprint;
    private final ClockMemo clockMemo = new ClockMemo();

    /**
     * The clock memo: an open-addressing table over the key's fields (gm, tm, go, lm, lo, theyNext) in primitive
     * arrays -- no key object allocated and hashed per lookup. Every field is compared, so a hit is exact.
     */
    private static final class ClockMemo {
        private long[] gm = new long[64], tm = new long[64], go = new long[64];
        private int[] life = new int[128];          // lm, lo
        private byte[] used = new byte[64];         // 0 empty, 1 theyNext false, 2 theyNext true
        private int[][] vals = new int[64][];
        private int size;

        private static int slot(long gm, long tm, long go, int lm, int lo, boolean t) {
            long h = gm * 0x9E3779B97F4A7C15L;
            h = (h ^ tm) * 0xC2B2AE3D27D4EB4FL;
            h = (h ^ go) * 0x165667B19E3779F9L;
            h = (h ^ (((long) lm << 32) | (lo & 0xffffffffL))) * 0x9E3779B97F4A7C15L;
            h ^= t ? 0x5bd1e995L : 0L;
            return (int) (h ^ (h >>> 29));
        }

        int[] get(long g, long t, long o, int lm, int lo, boolean tn) {
            final int mask = used.length - 1;
            final byte u = (byte) (tn ? 2 : 1);
            for (int i = slot(g, t, o, lm, lo, tn) & mask; used[i] != 0; i = (i + 1) & mask) {
                if (used[i] == u && gm[i] == g && tm[i] == t && go[i] == o && life[2 * i] == lm && life[2 * i + 1] == lo) {
                    return vals[i];
                }
            }
            return null;
        }

        void put(long g, long t, long o, int lm, int lo, boolean tn, int[] v) {
            if ((size + 1) * 2 > used.length) {
                grow();
            }
            final int mask = used.length - 1;
            final byte u = (byte) (tn ? 2 : 1);
            int i = slot(g, t, o, lm, lo, tn) & mask;
            while (used[i] != 0) {
                if (used[i] == u && gm[i] == g && tm[i] == t && go[i] == o && life[2 * i] == lm && life[2 * i + 1] == lo) {
                    vals[i] = v;
                    return;
                }
                i = (i + 1) & mask;
            }
            used[i] = u;
            gm[i] = g;
            tm[i] = t;
            go[i] = o;
            life[2 * i] = lm;
            life[2 * i + 1] = lo;
            vals[i] = v;
            size++;
        }

        private void grow() {
            final long[] og = gm, ot = tm, oo = go;
            final int[] ol = life;
            final byte[] ou = used;
            final int[][] ov = vals;
            final int c = ou.length * 2;
            gm = new long[c];
            tm = new long[c];
            go = new long[c];
            life = new int[2 * c];
            used = new byte[c];
            vals = new int[c][];
            size = 0;
            for (int i = 0; i < ou.length; i++) {
                if (ou[i] != 0) {
                    put(og[i], ot[i], oo[i], ol[2 * i], ol[2 * i + 1], ou[i] == 2, ov[i]);
                }
            }
        }
    }

    /** One side's creatures, as the race reads them. */
    static final class Side {
        final int n;
        final int[] pow;
        final int[] tough;
        final boolean[] menace;
        final boolean[] trample;
        final boolean[] deathtouch;
        final boolean[] first;
        final boolean[] dbl;
        final boolean[] survives;
        long attacks;
        long vigilant;

        /** Empty arrays for {@code n} creatures, filled by a reader with its own view of the cards. */
        Side(int n) {
            this.n = n;
            pow = new int[n];
            tough = new int[n];
            menace = new boolean[n];
            trample = new boolean[n];
            deathtouch = new boolean[n];
            first = new boolean[n];
            dbl = new boolean[n];
            survives = new boolean[n];
        }

        Side(Card[] cs, Player foe) {
            n = cs.length;
            pow = new int[n];
            tough = new int[n];
            menace = new boolean[n];
            trample = new boolean[n];
            deathtouch = new boolean[n];
            first = new boolean[n];
            dbl = new boolean[n];
            survives = new boolean[n];
            for (int i = 0; i < n; i++) {
                final Card c = cs[i];
                pow[i] = Math.max(0, CardStats.damage(c));
                tough[i] = c.getNetToughness();
                menace[i] = c.hasKeyword(Keyword.MENACE);
                trample[i] = c.hasKeyword(Keyword.TRAMPLE);
                deathtouch[i] = c.hasKeyword(Keyword.DEATHTOUCH);
                dbl[i] = c.hasKeyword(Keyword.DOUBLE_STRIKE);
                first[i] = dbl[i] || c.hasKeyword(Keyword.FIRST_STRIKE);
                survives[i] = CrackBack.survivesDeath(c);
                if (CrackBack.attacksNextTurn(c, foe)) {
                    attacks |= 1L << i;
                }
                if (c.hasKeyword(Keyword.VIGILANCE)) {
                    vigilant |= 1L << i;
                }
            }
            if (n > 0 && cs[0].getController() != null) {
                // the side's best mana pumper, pumped by all of that side's mana every turn
                final Lethal.Repeats reps = Lethal.nextTurnRepeats(cs[0].getController());
                int best = -1;
                int bp = 0;
                int bt = 0;
                for (int i = 0; i < n; i++) {
                    final int[] pt = CrackBack.pumpPT(cs[i], reps);
                    if (pt[0] + pt[1] > bp + bt) {
                        best = i;
                        bp = pt[0];
                        bt = pt[1];
                    }
                }
                if (best >= 0) {
                    pow[best] += bp;
                    tough[best] += bt;
                }
            }
        }

        /** Damage dealt to a player unblocked, or in a block over both steps. */
        int damage(int i) {
            return dbl[i] ? 2 * pow[i] : pow[i];
        }

        void print(StringBuilder k, Card[] cs) {
            for (int i = 0; i < n; i++) {
                k.append(cs[i].getId()).append(':').append(pow[i]).append('/').append(tough[i])
                        .append(menace[i] ? 'm' : '.').append(trample[i] ? 't' : '.')
                        .append(deathtouch[i] ? 'd' : '.').append(first[i] ? 'f' : '.').append(dbl[i] ? 'D' : '.')
                        .append(survives[i] ? 's' : '.').append((attacks >> i & 1) != 0 ? 'a' : '.')
                        .append((vigilant >> i & 1) != 0 ? 'v' : '.').append(',');
            }
        }
    }

    /** Does {@code s} (striking {@code d} in a block) kill it, first strike considered? */
    private static boolean kills(Side S, int s, Side D, int d) {
        if (!kills0(S, s, D, d)) {
            return false;
        }
        return !(D.first[d] && !S.first[s] && kills0(D, d, S, s));      // dead before it strikes
    }

    private static boolean kills0(Side S, int s, Side D, int d) {
        final int dmg = S.damage(s);
        return dmg > 0 && !D.survives[d] && (S.deathtouch[s] || dmg >= D.tough[d]);
    }

    /**
     * One removal ability of the defending side as the race uses it: its host's index on that
     * side (-1 for a non-creature host), whether it must be at home (it taps), the attackers it kills ({@code hits}:
     * a target it may aim at, and dies), whether those must be tapped (not vigilant), and whether its tap cost is
     * blocked by summoning sickness now ({@code sick}).
     */
    record Rem(int host, boolean atHome, long hits, boolean needsTapped, boolean sick) {
    }

    static final Rem[] NO_REM = new Rem[0];

    /**
     * The attackers among {@code att} the defender's removal kills before blocks this turn: each ability whose host
     * is alive (and at home, when it taps) takes the attacker dealing the most damage that it can still kill. With
     * {@code sickNow} (the first attack, before the defender's next turn) a host sick now does not act.
     */
    private static long snipe(Pair P, long att, long home, long deadB, boolean sickNow) {
        if (P.rem.length == 0 || att == 0) {
            return 0;
        }
        long killed = 0;
        for (Rem r : P.rem) {
            if (sickNow && r.sick()) {
                continue;
            }
            if (r.host() >= 0 && ((r.atHome() ? home : ~deadB) >> r.host() & 1) == 0) {
                continue;
            }
            long cand = att & r.hits() & ~killed;
            if (r.needsTapped()) {
                cand &= ~P.A.vigilant;
            }
            int best = -1;
            int bd = -1;
            for (long q = cand; q != 0; q &= q - 1) {
                final int x = Long.numberOfTrailingZeros(q);
                if (P.A.damage(x) > bd) {
                    bd = P.A.damage(x);
                    best = x;
                }
            }
            if (best >= 0) {
                killed |= 1L << best;
            }
        }
        return killed;
    }

    /**
     * {@code owner}'s board removal against {@code foeCards} (the side {@code foe} as the race reads it): the abilities
     * its mana pays together every turn (the planner on that turn's sources, ManaPlans.paysTogetherNextTurn; a host whose
     * cost taps or sacrifices it makes no mana for the set), those that kill most first;
     * each creature host that taps and has a target stays home to use it ({@code own}'s attackers).
     */
    private static Rem[] rems(Player owner, Card[] ownCards, Side own, Card[] foeCards, Side foe) {
        final List<CombatTricks.Removal> all = CombatTricks.boardRemoval(owner, false, false);
        if (all.isEmpty()) {
            return NO_REM;
        }
        final long[] hits = new long[all.size()];
        final Integer[] order = new Integer[all.size()];
        for (int i = 0; i < all.size(); i++) {
            order[i] = i;
            final CombatTricks.Removal r = all.get(i);
            for (int x = 0; x < foeCards.length; x++) {
                if (r.kills(foe.tough[x], foe.survives[x]) && r.canAimAtAttacker(foeCards[x], owner)) {
                    hits[i] |= 1L << x;
                }
            }
        }
        java.util.Arrays.sort(order, (a, b) -> Integer.compare(Long.bitCount(hits[b]), Long.bitCount(hits[a])));
        final List<forge.game.spellability.SpellAbility> chosen = new ArrayList<>();
        final java.util.Set<Integer> hostsSpent = new java.util.HashSet<>();
        final List<Rem> out = new ArrayList<>();
        for (int i : order) {
            if (hits[i] == 0) {
                continue;
            }
            final CombatTricks.Removal r = all.get(i);
            final List<forge.game.spellability.SpellAbility> with = new ArrayList<>(chosen);
            with.add(r.sa());
            final java.util.Set<Integer> without = new java.util.HashSet<>(hostsSpent);
            if (r.tapsHost() || r.sacsHost()) {
                without.add(r.host().getId());
            }
            if (!ManaPlans.paysTogetherNextTurn(with, owner, without)) {
                continue;
            }
            chosen.add(r.sa());
            hostsSpent.addAll(without);
            int host = -1;
            for (int j = 0; j < ownCards.length; j++) {
                if (ownCards[j].getId() == r.host().getId()) {
                    host = j;
                }
            }
            out.add(new Rem(host, r.tapsHost() && host >= 0, hits[i], r.needsTapped(),
                    r.tapsHost() && r.host().isSick()));
            if (r.tapsHost() && host >= 0 && (own.vigilant >> host & 1) == 0) {
                own.attacks &= ~(1L << host);
            }
        }
        return out.toArray(new Rem[0]);
    }

    /** One side attacking the other: for every attacker and blocker, what a block between them does. */
    static final class Pair {
        /** blockTurn's answers for this pairing, by (attackers, blockers at home, mode, gangs). */
        final java.util.HashMap<TurnKey, long[]> turns = new java.util.HashMap<>();
        /** The attacking side and the blocking side. */
        final Side A;
        final Side B;
        /** Per attacker: the blockers that would eat it (kill it and survive). */
        final long[] eatenBy;
        /** Damage a block stops, -1 when it cannot be made; and who dies in it. */
        final int[][] stop;
        final boolean[][] blockerDies;
        final boolean[][] attackerDies;
        /** The defending side's board removal used on these attackers every turn (the race's removal); none by
         *  default, so a pairing built anywhere else (the encoder's) races exactly as without it. */
        Rem[] rem = NO_REM;

        Pair(Side A, Side B, boolean[][] blockedBy) {
            this.A = A;
            this.B = B;
            eatenBy = new long[A.n];
            stop = new int[A.n][B.n];
            blockerDies = new boolean[A.n][B.n];
            attackerDies = new boolean[A.n][B.n];
            for (int x = 0; x < A.n; x++) {
                for (int y = 0; y < B.n; y++) {
                    if (A.menace[x] || !blockedBy[x][y]) {
                        stop[x][y] = -1;
                        continue;
                    }
                    final int d = A.damage(x);
                    stop[x][y] = A.trample[x] ? Math.min(d, Math.max(0, B.tough[y])) : d;
                    blockerDies[x][y] = kills(A, x, B, y);
                    attackerDies[x][y] = kills(B, y, A, x);
                    if (attackerDies[x][y] && !blockerDies[x][y]) {
                        eatenBy[x] |= 1L << y;
                    }
                }
            }
        }
    }

    private RaceBoard(Player me, Player opp, Card[] mine, Card[] theirs) {
        this.me = me;
        this.opp = opp;
        this.mine = mine;
        this.theirs = theirs;
        sm = new Side(mine, opp);
        so = new Side(theirs, me);
        // their removal on our attackers, ours on theirs: read before the fingerprint, which must carry it (a land
        // that pays for an ability changes the race without changing any creature)
        final Rem[] onMine = rems(opp, theirs, so, mine, sm);
        final Rem[] onTheirs = rems(me, mine, sm, theirs, so);
        final boolean[][] mineBlockedBy = new boolean[mine.length][theirs.length];
        final boolean[][] theirsBlockedBy = new boolean[theirs.length][mine.length];
        final StringBuilder k = new StringBuilder().append(me.getGame().getId()).append('|')
                .append(me.getId()).append('|').append(opp.getId()).append('|');
        sm.print(k, mine);
        k.append('|');
        so.print(k, theirs);
        k.append('|');
        for (Rem[] rs : List.of(onMine, onTheirs)) {
            for (Rem r : rs) {
                k.append('r').append(r.host()).append(r.atHome() ? 'h' : '.').append(r.needsTapped() ? 't' : '.')
                        .append(r.sick() ? 's' : '.')
                        .append(Long.toHexString(r.hits())).append(',');
            }
            k.append('|');
        }
        for (int j = 0; j < mine.length; j++) {
            for (int i = 0; i < theirs.length; i++) {
                mineBlockedBy[j][i] = CrackBack.canBlockBack(mine[j], theirs[i]);
                theirsBlockedBy[i][j] = CrackBack.canBlockBack(theirs[i], mine[j]);
                k.append(mineBlockedBy[j][i] ? '1' : '0').append(theirsBlockedBy[i][j] ? '1' : '0');
            }
        }
        mOnT = new Pair(sm, so, mineBlockedBy);
        tOnM = new Pair(so, sm, theirsBlockedBy);
        mOnT.rem = onMine;
        tOnM.rem = onTheirs;
        if (onMine.length + onTheirs.length > 0) {
            SolverStats.RACE_REMOVAL_BOARDS.incrementAndGet();
        }
        fingerprint = k.toString();
    }

    static RaceBoard of(Player me, Player opp) {
        final List<Card> m = new ArrayList<>();
        final List<Card> t = new ArrayList<>();
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature()) {
                m.add(c);
            }
        }
        for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature()) {
                t.add(c);
            }
        }
        if (m.size() > 64 || t.size() > 64) {
            return null;
        }
        final RaceBoard fresh = new RaceBoard(me, opp, m.toArray(new Card[0]), t.toArray(new Card[0]));
        final RaceBoard last = LAST.get();
        if (last != null && last.fingerprint.equals(fresh.fingerprint)) {
            SolverStats.RACE_BOARDS_REUSED.incrementAndGet();
            return last;                               // the same board: its clocks, already run, still hold
        }
        SolverStats.RACE_BOARDS_BUILT.incrementAndGet();
        LAST.set(fresh);
        return fresh;
    }

    int indexMine(Card c) {
        for (int i = 0; i < mine.length; i++) {
            if (mine[i].getId() == c.getId()) {
                return i;
            }
        }
        return -1;
    }

    int indexTheirs(Card c) {
        for (int i = 0; i < theirs.length; i++) {
            if (theirs[i].getId() == c.getId()) {
                return i;
            }
        }
        return -1;
    }

    /** The attackers {@code A} sends against a defender whose creatures at home are {@code homeB}. */
    private static long notEaten(long candidates, Pair P, long homeB) {
        long out = candidates;
        for (long r = candidates; r != 0; r &= r - 1) {
            final int x = Long.numberOfTrailingZeros(r);
            if ((P.eatenBy[x] & homeB) != 0) {
                out &= ~(1L << x);
            }
        }
        return out;
    }

    /** {@link #clocks(long, long, long, int, int, boolean)} with them striking next. */
    int[] clocks(long gm, long tm, long go, int lm, int lo) {
        return clocks(gm, tm, go, lm, lo, true);
    }

    /**
     * {turns until they kill us, turns until we kill them, their overkill on us, ours on them} on the board:
     * {@code gm} our creatures gone, {@code tm} ours tapped by this combat, {@code go} theirs gone, and the two life
     * totals. {@code theyNext}: they attack before we do (after an attack of ours); otherwise we do (after our
     * blocks), and ours tapped now have untapped by their first attack.
     */
    int[] clocks(long gm, long tm, long go, int lm, int lo, boolean theyNext) {
        SolverStats.RACE_CLOCKS_ASKED.incrementAndGet();
        final int[] hit = clockMemo.get(gm, tm, go, lm, lo, theyNext);
        if (hit != null) {
            return hit;
        }
        SolverStats.RACE_CLOCKS_RUN.incrementAndGet();
        final long t0 = System.nanoTime();
        final long aliveM = mask(sm.n) & ~gm;
        final long aliveT = mask(so.n) & ~go;
        long attM = aliveM & sm.attacks;
        long attT = aliveT & so.attacks;
        while (true) {
            final long homeM = aliveM & (~attM | sm.vigilant);
            final long homeT = aliveT & (~attT | so.vigilant);
            final long nM = notEaten(attM, mOnT, homeT);
            final long nT = notEaten(attT, tOnM, homeM);
            if (nM == attM && nT == attT) {
                break;
            }
            attM = nM;
            attT = nT;
        }
        final long homeM = aliveM & (~attM | sm.vigilant);
        final long homeT = aliveT & (~attT | so.vigilant);
        // their first attack: right after this combat, ours it tapped are not at home for it
        final long homeM1 = theyNext ? homeM & ~tm : homeM;
        final long attT1 = notEaten(aliveT & so.attacks, tOnM, homeM1);
        // a host sick now misses the first attack it faces when that comes before its controller's turn: our hosts
        // their attack right after ours (theyNext), theirs our attack right after theirs
        final int[] cT = racerClock(tOnM, so, attT1, attT, homeM1, homeM, lm, BLOCK_WALLS, theyNext);
        final int[] cM = racerClock(mOnT, sm, attM, attM, homeT, homeT, lo, BLOCK_WALLS, !theyNext);
        int[] c = {cT[0], cM[0], cT[1], cM[1]};
        final Boolean weWin = winner(c, theyNext);
        if (weWin != null) {
            int[] d = weWin ? theyDefend(aliveM, aliveT, tm, lm, lo, theyNext)
                    : weDefend(aliveM, aliveT, tm, lm, lo, theyNext);
            final Boolean w2 = winner(d, theyNext);
            if (w2 != null && !w2.equals(weWin)) {
                // the defence turned the race: now the other side is the one losing it, and defends
                d = w2 ? theyDefend(aliveM, aliveT, tm, lm, lo, theyNext)
                        : weDefend(aliveM, aliveT, tm, lm, lo, theyNext);
            }
            c = d;
        }
        clockMemo.put(gm, tm, go, lm, lo, theyNext, c);
        SolverStats.RACE_RUN_NS.addAndGet(System.nanoTime() - t0);
        return c;
    }

    private static long mask(int n) {
        return n >= 64 ? -1L : (1L << n) - 1;
    }

    /**
     * The race between two sides from any point of a turn: {turns until B kills A, turns until A kills B}.
     * {@code aNext}: A attacks before B does; the side that defends first cannot block that first attack with the
     * creatures tapped now ({@code tapA} / {@code tapB}). The same race as {@link #clocks}, from either side.
     */
    static int[] race(Side A, Side B, Pair aOnB, Pair bOnA, long tapA, long tapB, int lifeA, int lifeB,
                      boolean aNext) {
        final long aliveA = mask(A.n);
        final long aliveB = mask(B.n);
        long attA = aliveA & A.attacks;
        long attB = aliveB & B.attacks;
        while (true) {
            final long hA = aliveA & (~attA | A.vigilant);
            final long hB = aliveB & (~attB | B.vigilant);
            final long nA = notEaten(attA, aOnB, hB);
            final long nB = notEaten(attB, bOnA, hA);
            if (nA == attA && nB == attB) {
                break;
            }
            attA = nA;
            attB = nB;
        }
        final long homeA = aliveA & (~attA | A.vigilant);
        final long homeB = aliveB & (~attB | B.vigilant);
        if (aNext) {
            final long homeB1 = homeB & ~tapB;
            final long attA1 = notEaten(aliveA & A.attacks, aOnB, homeB1);
            return new int[]{clock(bOnA, B, attB, attB, homeA, homeA, lifeA),
                    clock(aOnB, A, attA1, attA, homeB1, homeB, lifeB)};
        }
        final long homeA1 = homeA & ~tapA;
        final long attB1 = notEaten(aliveB & B.attacks, bOnA, homeA1);
        return new int[]{clock(bOnA, B, attB1, attB, homeA1, homeA, lifeA),
                clock(aOnB, A, attA, attA, homeB, homeB, lifeB)};
    }

    /**
     * The most damage {@code m} blockers can stop against {@code n} attackers, one blocker per attacker, from a
     * table of what each block stops (-1 = cannot block): an exact maximum-weight matching.
     */
    static int maxPrevented(int[][] stop, int m, int n) {
        if (m == 0 || n == 0) {
            return 0;
        }
        final int k = Math.max(m, n);
        final int[][] w = new int[k][k];
        boolean any = false;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (stop[i][j] > 0) {
                    w[i][j] = stop[i][j];
                    any = true;
                }
            }
        }
        if (!any) {
            return 0;
        }
        final int[] rowOf = hungarianMax(w, k);
        int sum = 0;
        for (int j = 0; j < k; j++) {
            final int i = rowOf[j];
            if (i >= 0) {
                sum += w[i][j];
            }
        }
        return sum;
    }

    /** Who wins clocks {@code c}: true us, false them, null nobody (neither side has a clock). */
    private static Boolean winner(int[] c, boolean theyNext) {
        if (c[0] >= NO_CLOCK && c[1] >= NO_CLOCK) {
            return null;
        }
        if (c[1] >= NO_CLOCK) {
            return false;
        }
        if (c[0] >= NO_CLOCK) {
            return true;
        }
        return theyNext ? c[1] < c[0] : c[1] <= c[0];
    }

    /** The creatures among {@code alive} (blockers, B side of {@code P}) that can block one of {@code att}. */
    private static long canBlockAny(Pair P, long att, long alive) {
        long out = 0;
        for (long r = alive; r != 0; r &= r - 1) {
            final int y = Long.numberOfTrailingZeros(r);
            for (long q = att; q != 0; q &= q - 1) {
                if (P.stop[Long.numberOfTrailingZeros(q)][y] >= 0) {
                    out |= 1L << y;
                    break;
                }
            }
        }
        return out;
    }

    /** The clocks when THEY lose the race and defend; we race. Same layout as {@link #clocks}. */
    private int[] theyDefend(long aliveM, long aliveT, long tm, int lm, int lo, boolean theyNext) {
        final long ourAll = aliveM & sm.attacks;
        final long blockersT = canBlockAny(mOnT, ourAll, aliveT);
        long attT = aliveT & so.attacks & (~blockersT | so.vigilant);
        long attM = ourAll;
        while (true) {
            final long homeT = aliveT & (~attT | so.vigilant);
            final long homeM = aliveM & (~attM | sm.vigilant);
            final long nM = notEaten(attM, mOnT, homeT);
            final long nT = notEaten(attT, tOnM, homeM);
            if (nM == attM && nT == attT) {
                break;
            }
            attM = nM;
            attT = nT;
        }
        final long homeT = aliveT & (~attT | so.vigilant);
        int[] cM = defendedClock(mOnT, sm, attM, attM, homeT, homeT, lo, !theyNext);
        if (attT != 0) {
            // ours that could block one of their spare attackers stay home while our clock keeps its turns
            for (long r = canBlockAny(tOnM, attT, attM) & ~sm.vigilant; r != 0; r &= r - 1) {
                final long tryM = attM & ~(1L << Long.numberOfTrailingZeros(r));
                final int[] k = defendedClock(mOnT, sm, tryM, tryM, homeT, homeT, lo, !theyNext);
                if (k[0] == cM[0]) {
                    attM = tryM;
                    cM = k;
                }
            }
            attT = notEaten(attT, tOnM, aliveM & (~attM | sm.vigilant));
        }
        final long homeM = aliveM & (~attM | sm.vigilant);
        final long homeM1 = theyNext ? homeM & ~tm : homeM;
        final long attT1 = notEaten(attT, tOnM, homeM1);
        final int[] cT = racerClock(tOnM, so, attT1, attT, homeM1, homeM, lm, BLOCK_TRADES,
                theyNext);
        return new int[]{cT[0], cM[0], cT[1], cM[1]};
    }

    /** The clocks when WE lose the race and defend; they race. Same layout as {@link #clocks}. */
    private int[] weDefend(long aliveM, long aliveT, long tm, int lm, int lo, boolean theyNext) {
        final long theirAll = aliveT & so.attacks;
        final long blockersM = canBlockAny(tOnM, theirAll, aliveM);
        long attM = aliveM & sm.attacks & (~blockersM | sm.vigilant);
        long attT = theirAll;
        while (true) {
            final long homeM = aliveM & (~attM | sm.vigilant);
            final long homeT = aliveT & (~attT | so.vigilant);
            final long nT = notEaten(attT, tOnM, homeM);
            final long nM = notEaten(attM, mOnT, homeT);
            if (nM == attM && nT == attT) {
                break;
            }
            attM = nM;
            attT = nT;
        }
        final long homeM = aliveM & (~attM | sm.vigilant);
        final long homeM1 = theyNext ? homeM & ~tm : homeM;
        long attT1 = notEaten(attT, tOnM, homeM1);
        int[] cT = defendedClock(tOnM, so, attT1, attT, homeM1, homeM, lm, theyNext);
        if (attM != 0) {
            // theirs that could block one of our spare attackers stay home while their clock keeps its turns
            for (long r = canBlockAny(mOnT, attM, attT) & ~so.vigilant; r != 0; r &= r - 1) {
                final long bit = 1L << Long.numberOfTrailingZeros(r);
                final long tryT = attT & ~bit;
                final long tryT1 = attT1 & ~bit;
                final int[] k = defendedClock(tOnM, so, tryT1, tryT, homeM1, homeM, lm, theyNext);
                if (k[0] == cT[0]) {
                    attT = tryT;
                    attT1 = tryT1;
                    cT = k;
                }
            }
            attM = notEaten(attM, mOnT, aliveT & (~attT | so.vigilant));
        }
        final long homeT = aliveT & (~attT | so.vigilant);
        final int[] cM = racerClock(mOnT, sm, attM, attM, homeT, homeT, lo, BLOCK_TRADES,
                !theyNext);
        return new int[]{cT[0], cM[0], cT[1], cM[1]};
    }

    /**
     * {turns, overkill} until {@code A}'s attack kills a DEFENDING side at {@code life} (the side losing the race): it
     * blocks every turn with everything at home -- the most damage stopped, then blocks its blocker survives, then
     * trades, then chumps -- and the deaths on both sides carry into the next turns.
     */
    private static int[] defendedClock(Pair P, Side A, long s1, long s, long h1, long h, int life, boolean sick1) {
        final int[] single = defended(P, A, s1, s, h1, h, life, false, sick1);
        return mayGang(P, s1 | s, h1 | h)
                ? forDefender(single, defended(P, A, s1, s, h1, h, life, true, sick1)) : single;
    }

    /**
     * Could a double block ever form: is there an attacker that two of the creatures at home could block together?
     * Without one, both policies are the same clock, and the second run is skipped.
     */
    private static boolean mayGang(Pair P, long att, long home) {
        if (Long.bitCount(home) < 2) {
            return false;
        }
        for (long r = att; r != 0; r &= r - 1) {
            final int x = Long.numberOfTrailingZeros(r);
            if (P.A.survives[x] || P.A.first[x] || P.A.menace[x]) {
                continue;
            }
            int can = 0;
            for (long q = home; q != 0; q &= q - 1) {
                if (P.stop[x][Long.numberOfTrailingZeros(q)] >= 0 && ++can >= 2) {
                    return true;
                }
            }
        }
        return false;
    }

    /** The clock the defender prefers: more turns before it dies, then less overkill. */
    private static int[] forDefender(int[] a, int[] b) {
        return b[0] > a[0] || (b[0] == a[0] && b[1] < a[1]) ? b : a;
    }

    /** {@code sick1}: the first attack comes before the defender's next turn, so its hosts sick now do not act. */
    private static int[] defended(Pair P, Side A, long s1, long s, long h1, long h, int life, boolean gangs,
                                  boolean sick1) {
        if (life <= 0) {
            return new int[]{0, -life};
        }
        long deadA = 0;
        long deadB = 0;
        for (int t = 1; t <= RACE_TURNS; t++) {
            final long att0 = (t == 1 ? s1 : s) & ~deadA;
            final long home = (t == 1 ? h1 : h) & ~deadB;
            if (att0 == 0) {
                return new int[]{NO_CLOCK, 0};
            }
            // the defender's board removal takes its attackers before blocks
            final long sniped = snipe(P, att0, home, deadB, sick1 && t == 1);
            deadA |= sniped;
            final long att = att0 & ~sniped;
            if (att == 0) {
                continue;
            }
            int total = 0;
            for (long r = att; r != 0; r &= r - 1) {
                total += A.damage(Long.numberOfTrailingZeros(r));
            }
            final long[] b = blockTurn(P, att, home, BLOCK_ALL, gangs);
            final int through = total - (int) b[0];
            final boolean died = b[1] != 0 || b[2] != 0 || sniped != 0;
            deadA |= b[1];
            deadB |= b[2];
            if (through >= life) {
                return new int[]{t, through - life};
            }
            if (through <= 0 && !died && t > 1) {
                return new int[]{NO_CLOCK, 0};
            }
            life -= Math.max(0, through);
        }
        return new int[]{NO_CLOCK, 0};
    }

    static final int BLOCK_WALLS = 0;
    static final int BLOCK_TRADES = 1;
    static final int BLOCK_ALL = 2;

    /**
     * {turns, overkill} until a RACING side's attack kills the other at {@code life}: the defender blocks with walls
     * ({@code mode} BLOCK_WALLS) or walls, eats and trades (BLOCK_TRADES) every turn, and with everything -- chumps
     * too -- only against a lethal hit. Run with and without double blocks; the defender keeps the better.
     */
    private static int[] racerClock(Pair P, Side A, long s1, long s, long h1, long h, int life, int mode,
                                    boolean sick1) {
        final int[] single = racer(P, A, s1, s, h1, h, life, mode, false, sick1);
        return mayGang(P, s1 | s, h1 | h)
                ? forDefender(single, racer(P, A, s1, s, h1, h, life, mode, true, sick1)) : single;
    }

    /** {@code sick1}: the first attack comes before the defender's next turn, so its hosts sick now do not act. */
    private static int[] racer(Pair P, Side A, long s1, long s, long h1, long h, int life, int mode, boolean gangs,
                               boolean sick1) {
        if (life <= 0) {
            return new int[]{0, -life};
        }
        long deadA = 0;
        long deadB = 0;
        for (int t = 1; t <= RACE_TURNS; t++) {
            final long att0 = (t == 1 ? s1 : s) & ~deadA;
            final long home = (t == 1 ? h1 : h) & ~deadB;
            if (att0 == 0) {
                return new int[]{NO_CLOCK, 0};
            }
            // the defender's board removal takes its attackers before blocks
            final long sniped = snipe(P, att0, home, deadB, sick1 && t == 1);
            deadA |= sniped;
            final long att = att0 & ~sniped;
            if (att == 0) {
                continue;
            }
            int total = 0;
            for (long r = att; r != 0; r &= r - 1) {
                total += A.damage(Long.numberOfTrailingZeros(r));
            }
            long[] b = blockTurn(P, att, home, mode, gangs);
            int through = total - (int) b[0];
            if (through >= life) {
                // a lethal hit: everything at home blocks, chumps and trades too, for the most damage stopped
                b = blockTurn(P, att, home, BLOCK_ALL, gangs);
                through = total - (int) b[0];
                if (through >= life) {
                    return new int[]{t, through - life};
                }
            }
            deadA |= b[1];
            deadB |= b[2];
            if (through <= 0 && t > 1 && b[1] == 0 && b[2] == 0 && sniped == 0) {
                return new int[]{NO_CLOCK, 0};
            }
            life -= Math.max(0, through);
        }
        return new int[]{NO_CLOCK, 0};
    }

    /**
     * One turn of blocks: {damage stopped, attackers that die, blockers that die}. One blocker per attacker first
     * (walls; walls, eats and trades; or everything -- by {@code mode}), then, with {@code gangs}, a creature left
     * at home joins the block of an attacker that lives through it, hardest hitter first, when the pair kills it
     * and loses at most one blocker -- an eat before a trade (double blocks in the race).
     */
    record TurnKey(long att, long home, int mode, boolean gangs) {
    }

    /**
     * One turn's blocks, memoised per pairing. A pure function of the pairing table, fixed once
     * a race board is built, and of these four values; a race simulates several turns per clock and different
     * clocks revisit the same turns. Callers only read the array.
     */
    private static long[] blockTurn(Pair P, long att, long home, int mode, boolean gangs) {
        // the solve is cubic in the larger side: on a small one it costs less than building and hashing the key
        if (Math.max(Long.bitCount(att), Long.bitCount(home)) < RACE_TURN_MEMO_MIN) {
            return blockTurn0(P, att, home, mode, gangs);
        }
        final TurnKey k = new TurnKey(att, home, mode, gangs);
        final long[] hit = P.turns.get(k);
        if (hit != null) {
            return hit;
        }
        final long[] r = blockTurn0(P, att, home, mode, gangs);
        P.turns.put(k, r);
        return r;
    }

    private static long[] blockTurn0(Pair P, long att, long home, int mode, boolean gangs) {
        final int[] m = mode == BLOCK_WALLS ? match(P, att, home, true)
                : mode == BLOCK_ALL ? matchDefend(P, att, home) : matchTrades(P, att, home);
        long stopped = m[0];
        long deadA = 0;
        long deadB = 0;
        long used = 0;
        final int[] blockerOf = new int[P.A.n];
        java.util.Arrays.fill(blockerOf, -1);
        for (int i = 1; i + 1 < m.length; i += 2) {
            final int x = m[i];
            final int y = m[i + 1];
            blockerOf[x] = y;
            used |= 1L << y;
            if (P.attackerDies[x][y]) {
                deadA |= 1L << x;
            }
            if (P.blockerDies[x][y]) {
                deadB |= 1L << y;
            }
        }
        if (!gangs || mode == BLOCK_WALLS) {
            return new long[]{stopped, deadA, deadB};
        }
        long free = home & ~used;
        final int[] xs = bits(att & ~deadA);
        final Integer[] order = new Integer[xs.length];
        for (int i = 0; i < xs.length; i++) {
            order[i] = xs[i];
        }
        java.util.Arrays.sort(order, (p, q) -> Integer.compare(P.A.damage(q), P.A.damage(p)));
        for (int x : order) {
            if (free == 0) {
                break;
            }
            if (P.A.survives[x] || P.A.first[x] || P.A.menace[x]) {
                continue;                                   // first strike and menace: not modelled in a gang
            }
            final int y = blockerOf[x];
            long bestDead = -1;
            long bestUse = 0;
            if (y >= 0) {
                for (long r = free; r != 0; r &= r - 1) {
                    final int z = Long.numberOfTrailingZeros(r);
                    if (P.stop[x][z] < 0) {
                        continue;
                    }
                    final long d = gangDeaths(P, x, y, z);
                    if (d >= 0 && Long.bitCount(d) <= 1 && (bestDead < 0 || Long.bitCount(d) < Long.bitCount(bestDead))) {
                        bestDead = d;
                        bestUse = 1L << z;
                    }
                }
            } else {
                for (long r = free; r != 0; r &= r - 1) {
                    final int z1 = Long.numberOfTrailingZeros(r);
                    if (P.stop[x][z1] < 0) {
                        continue;
                    }
                    for (long q = r & (r - 1); q != 0; q &= q - 1) {
                        final int z2 = Long.numberOfTrailingZeros(q);
                        if (P.stop[x][z2] < 0) {
                            continue;
                        }
                        final long d = gangDeaths(P, x, z1, z2);
                        if (d >= 0 && Long.bitCount(d) <= 1
                                && (bestDead < 0 || Long.bitCount(d) < Long.bitCount(bestDead))) {
                            bestDead = d;
                            bestUse = (1L << z1) | (1L << z2);
                        }
                    }
                }
            }
            if (bestDead < 0) {
                continue;
            }
            deadA |= 1L << x;
            if (y >= 0) {
                deadB &= ~(1L << y);                        // its fate is the gang's now
            } else {
                final int d = P.A.damage(x);
                int tough = 0;
                for (long r = bestUse; r != 0; r &= r - 1) {
                    tough += Math.max(0, P.B.tough[Long.numberOfTrailingZeros(r)]);
                }
                stopped += P.A.trample[x] ? Math.min(d, tough) : d;
            }
            deadB |= bestDead;
            used |= bestUse;
            free &= ~bestUse;
        }
        return new long[]{stopped, deadA, deadB};
    }

    /**
     * Two blockers {@code y1}, {@code y2} on attacker {@code x}: -1 when the attacker survives, else the blockers
     * that die -- the attacker spends its damage killing as many as it can, the least toughness first.
     */
    private static long gangDeaths(Pair P, int x, int y1, int y2) {
        final Side A = P.A;
        final Side B = P.B;
        final int dmg = B.damage(y1) + B.damage(y2);
        final boolean dt = (B.deathtouch[y1] && B.damage(y1) > 0) || (B.deathtouch[y2] && B.damage(y2) > 0);
        if (A.survives[x] || !(dt || dmg >= A.tough[x])) {
            return -1;
        }
        int d = A.damage(x);
        final int[] ys = B.tough[y1] <= B.tough[y2] ? new int[]{y1, y2} : new int[]{y2, y1};
        long dead = 0;
        for (int y : ys) {
            if (B.survives[y]) {
                continue;
            }
            final int need = A.deathtouch[x] ? 1 : Math.max(1, B.tough[y]);
            if (d >= need) {
                dead |= 1L << y;
                d -= need;
            }
        }
        return dead;
    }

    /**
     * One blocker per attacker, chumps excluded: the most damage stopped, then blocks whose blocker survives, then
     * trades ({@link #racerClock} under BLOCK_TRADES). Returns {damage stopped, then attacker, blocker pairs}.
     */
    private static int[] matchTrades(Pair P, long att, long home) {
        final int[] xs = bits(att);
        final int[] ys = bits(home);
        if (xs.length == 0 || ys.length == 0) {
            return new int[]{0};
        }
        final int n = Math.max(xs.length, ys.length);
        final int scale = 3 * n + 1;
        final int[][] w = new int[n][n];
        boolean any = false;
        for (int i = 0; i < xs.length; i++) {
            for (int j = 0; j < ys.length; j++) {
                final int st = P.stop[xs[i]][ys[j]];
                final boolean chump = P.blockerDies[xs[i]][ys[j]] && !P.attackerDies[xs[i]][ys[j]];
                if (st > 0 && !chump) {
                    w[i][j] = st * scale + (!P.blockerDies[xs[i]][ys[j]] ? 3 : 2);
                    any = true;
                }
            }
        }
        if (!any) {
            return new int[]{0};
        }
        final int[] rowOf = hungarianMax(w, n);
        int sum = 0;
        final List<Integer> pairs = new ArrayList<>();
        for (int j = 0; j < n; j++) {
            final int i = rowOf[j];
            if (i >= 0 && i < xs.length && j < ys.length && w[i][j] > 0) {
                sum += P.stop[xs[i]][ys[j]];
                pairs.add(xs[i]);
                pairs.add(ys[j]);
            }
        }
        final int[] out = new int[1 + pairs.size()];
        out[0] = sum;
        for (int k = 0; k < pairs.size(); k++) {
            out[k + 1] = pairs.get(k);
        }
        return out;
    }

    /**
     * A defending side's blocks ({@link #defendedClock}): the most damage stopped, and among those, blocks whose
     * blocker survives, then trades, then chumps -- one exact maximum-weight matching, the damage weighted past
     * any sum of preferences. Returns {damage stopped, then attacker, blocker pairs}.
     */
    private static int[] matchDefend(Pair P, long att, long home) {
        final int[] xs = bits(att);
        final int[] ys = bits(home);
        if (xs.length == 0 || ys.length == 0) {
            return new int[]{0};
        }
        final int n = Math.max(xs.length, ys.length);
        final int scale = 3 * n + 1;                    // one point of damage outweighs every preference together
        final int[][] w = new int[n][n];
        boolean any = false;
        for (int i = 0; i < xs.length; i++) {
            for (int j = 0; j < ys.length; j++) {
                final int st = P.stop[xs[i]][ys[j]];
                if (st > 0) {
                    final int pref = !P.blockerDies[xs[i]][ys[j]] ? 3 : (P.attackerDies[xs[i]][ys[j]] ? 2 : 1);
                    w[i][j] = st * scale + pref;
                    any = true;
                }
            }
        }
        if (!any) {
            return new int[]{0};
        }
        final int[] rowOf = hungarianMax(w, n);
        int sum = 0;
        final List<Integer> pairs = new ArrayList<>();
        for (int j = 0; j < n; j++) {
            final int i = rowOf[j];
            if (i >= 0 && i < xs.length && j < ys.length && w[i][j] > 0) {
                sum += P.stop[xs[i]][ys[j]];
                pairs.add(xs[i]);
                pairs.add(ys[j]);
            }
        }
        final int[] out = new int[1 + pairs.size()];
        out[0] = sum;
        for (int k = 0; k < pairs.size(); k++) {
            out[k + 1] = pairs.get(k);
        }
        return out;
    }

    /**
     * Turns until {@code A}'s attack kills a defender at {@code life}: attackers {@code s1} and creatures at home
     * {@code h1} on the first turn, {@code s} and {@code h} after. {@link #NO_CLOCK} when nothing gets through.
     */
    private static int clock(Pair P, Side A, long s1, long s, long h1, long h, int life) {
        return clockM(P, A, s1, s, h1, h, life)[0];
    }

    /** {@link #clock} with its overkill: {turns, damage the killing turn deals beyond the defender's life}. */
    private static int[] clockM(Pair P, Side A, long s1, long s, long h1, long h, int life) {
        if (life <= 0) {
            return new int[]{0, -life};
        }
        long deadA = 0;
        long deadB = 0;
        for (int t = 1; t <= RACE_TURNS; t++) {
            final long att = (t == 1 ? s1 : s) & ~deadA;
            final long home = (t == 1 ? h1 : h) & ~deadB;
            if (att == 0) {
                return new int[]{NO_CLOCK, 0};
            }
            int total = 0;
            for (long r = att; r != 0; r &= r - 1) {
                total += A.damage(Long.numberOfTrailingZeros(r));
            }
            final int[] walls = match(P, att, home, true);
            int through = total - walls[0];
            if (through >= life) {
                // a lethal hit: everything at home blocks, chumps and trades too, for the most damage stopped
                final int[] all = match(P, att, home, false);
                through = total - all[0];
                if (through >= life) {
                    return new int[]{t, through - life};
                }
                for (int i = 1; i + 1 < all.length; i += 2) {
                    final int x = all[i];
                    final int y = all[i + 1];
                    if (P.attackerDies[x][y]) {
                        deadA |= 1L << x;
                    }
                    if (P.blockerDies[x][y]) {
                        deadB |= 1L << y;
                    }
                }
            }
            if (through <= 0 && t > 1) {
                return new int[]{NO_CLOCK, 0};
            }
            life -= Math.max(0, through);
        }
        return new int[]{NO_CLOCK, 0};
    }

    /**
     * The blocks among {@code att} and {@code home} that stop the most damage, one blocker per attacker, exactly
     * (a maximum-weight matching): only blocks with neither creature dying when {@code wallsOnly}. Returns
     * {damage stopped, then attacker, blocker pairs}.
     */
    private static int[] match(Pair P, long att, long home, boolean wallsOnly) {
        final int[] xs = bits(att);
        final int[] ys = bits(home);
        if (xs.length == 0 || ys.length == 0) {
            return new int[]{0};
        }
        final int n = Math.max(xs.length, ys.length);
        final int[][] w = new int[n][n];
        boolean any = false;
        for (int i = 0; i < xs.length; i++) {
            for (int j = 0; j < ys.length; j++) {
                final int x = xs[i];
                final int y = ys[j];
                final int st = P.stop[x][y];
                if (st > 0 && (!wallsOnly || (!P.attackerDies[x][y] && !P.blockerDies[x][y]))) {
                    w[i][j] = st;
                    any = true;
                }
            }
        }
        if (!any) {
            return new int[]{0};
        }
        final int[] rowOf = hungarianMax(w, n);
        int sum = 0;
        final List<Integer> pairs = new ArrayList<>();
        for (int j = 0; j < n; j++) {
            final int i = rowOf[j];
            if (i >= 0 && i < xs.length && j < ys.length && w[i][j] > 0) {
                sum += w[i][j];
                pairs.add(xs[i]);
                pairs.add(ys[j]);
            }
        }
        final int[] out = new int[1 + pairs.size()];
        out[0] = sum;
        for (int k = 0; k < pairs.size(); k++) {
            out[k + 1] = pairs.get(k);
        }
        return out;
    }

    private static int[] bits(long m) {
        final int[] out = new int[Long.bitCount(m)];
        int k = 0;
        for (long r = m; r != 0; r &= r - 1) {
            out[k++] = Long.numberOfTrailingZeros(r);
        }
        return out;
    }

    /**
     * A maximum-weight perfect matching on an n x n matrix of non-negative weights (the Hungarian method with
     * potentials, on cost = -weight). Returns, per column, its row.
     */
    private static int[] hungarianMax(int[][] w, int n) {
        final long INF = Long.MAX_VALUE / 4;
        final long[] u = new long[n + 1];
        final long[] v = new long[n + 1];
        final int[] p = new int[n + 1];
        final int[] way = new int[n + 1];
        for (int i = 1; i <= n; i++) {
            p[0] = i;
            int j0 = 0;
            final long[] minv = new long[n + 1];
            java.util.Arrays.fill(minv, INF);
            final boolean[] used = new boolean[n + 1];
            do {
                used[j0] = true;
                final int i0 = p[j0];
                long delta = INF;
                int j1 = 0;
                for (int j = 1; j <= n; j++) {
                    if (!used[j]) {
                        final long cur = -(long) w[i0 - 1][j - 1] - u[i0] - v[j];
                        if (cur < minv[j]) {
                            minv[j] = cur;
                            way[j] = j0;
                        }
                        if (minv[j] < delta) {
                            delta = minv[j];
                            j1 = j;
                        }
                    }
                }
                for (int j = 0; j <= n; j++) {
                    if (used[j]) {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    } else {
                        minv[j] -= delta;
                    }
                }
                j0 = j1;
            } while (p[j0] != 0);
            do {
                final int j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
            } while (j0 != 0);
        }
        final int[] rowOf = new int[n];
        for (int j = 1; j <= n; j++) {
            rowOf[j - 1] = p[j] - 1;
        }
        return rowOf;
    }
}
