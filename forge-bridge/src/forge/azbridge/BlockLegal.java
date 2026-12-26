package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.staticability.StaticAbility;
import forge.game.staticability.StaticAbilityMode;
import forge.game.zone.ZoneType;

import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.LongAdder;
import java.util.function.BooleanSupplier;

/**
 * Forge's two block-legality checks -- can this creature block at all (CombatUtil.canBlock(blocker,
 * nextTurn)) and can it block that attacker (canBlock(attacker, blocker, nextTurn)) -- kept as ONE TABLE PER STATE of the
 * game and carried from state to state for every card that did not change. Every other form of the question (with a
 * live combat, per player; the solver's, the encoder's, Forge's predictions') funnels into these two, in CombatUtil.
 *
 * <h2>The table</h2>
 * Per thread (a game runs on one; no lookup takes a lock), for the current state of the game (its mutation epoch,
 * sweep and silent-change generations, which every change to a live card moves): each battlefield creature asked
 * about gets an index, and its answers live in arrays -- can it block at all, this turn and a turn to come, and for
 * each pair can it block that attacker. A question is an identity lookup per card and an array read; the race
 * features read the arrays by index ({@link #matrix}) and ask nothing per pair.
 *
 * <p>*** A PAIR ROW EXISTS ONLY ONCE AN ATTACKER HAS BEEN ASKED ABOUT. *** The per-card arrays grow with the board, the
 * pair arrays would grow with its square: a token engine (Fungal Sprouting off a doubled Primordial Hydra) puts more
 * creatures on a board, a copy's included, than a dense square table can be allocated for, and a question that asks
 * only "can it block at all" (the fizzle veto's snapshot of every creature) would pay for every pair anyway. A missing
 * row or cell reads 0, "not asked", exactly as an unfilled cell of the dense table did.
 *
 * <h2>Incremental</h2>
 * When the state moves, a card whose stored-input fingerprint ({@link Card#azLkiSourceFp}, and detention) is unchanged
 * carries its answers from the previous table, and so does each pair of two such cards, provided the board's blocking
 * environment is unchanged and neither card's answer reads the board. What cannot be carried comes from the per-game
 * answer map, keyed on the two fingerprints and the environment -- the answers outlive any one state -- and only then
 * from Forge.
 *
 * <h2>What the key covers</h2>
 * <ul>
 *   <li>each card's STORED inputs, never computed getters (power, keyword list, colour), which re-run the layers;</li>
 *   <li>the blocking statics that reach other cards (CantBlock, CantBlockBy, BlockTapped, CanBlockIfReach,
 *       IgnoreLandwalk not scoped to their own card), by their hosts' {@link Card#azEffectsFp};</li>
 *   <li>the whole board only where a blocking static reads past its two cards (a condition, a ValidDefender test such
 *       as landwalk, a comparison with a variable); such answers are never carried by card alone.</li>
 * </ul>
 * A card off the battlefield (an LKI or hypothetical copy) takes the uncached path; an answer that read its
 * controller's creature count (a blocker that can't block alone) is not kept. A miss records its draw count and a hit
 * replays it (MyRandom.burn). -Daz.blocklegalaudit recomputes every reused answer and compares answer and draw count.
 */
public final class BlockLegal {
    public static final boolean AUDIT = AzFlags.on("blocklegalaudit");
    public static final LongAdder TABLE_HITS = new LongAdder(), CARRIED = new LongAdder(), MAP_HITS = new LongAdder(),
            COMPUTED = new LongAdder(), AUDITED = new LongAdder(), MISMATCH = new LongAdder(),
            BYPASS_UNTRACKED = new LongAdder(), BYPASS_OFFBOARD = new LongAdder(), NOT_KEPT = new LongAdder(),
            BOARD_KEYED = new LongAdder(), STATES = new LongAdder(), FPS = new LongAdder();

    private static final int CAP = 1 << 20;
    private static final long OFF = 0x7FF0_0000_0000_0001L;              // a card off the battlefield: uncached
    private static final ThreadLocal<Boolean> AUDITING = ThreadLocal.withInitial(() -> false);


    private static final StaticAbilityMode[] MODES = {StaticAbilityMode.CantBlock, StaticAbilityMode.CantBlockBy,
            StaticAbilityMode.BlockTapped, StaticAbilityMode.CanBlockIfReach, StaticAbilityMode.IgnoreLandwalk};
    private static final String[] SCOPE_PARAMS = {"ValidCard", "ValidAttacker", "ValidBlocker"};
    private static final java.util.regex.Pattern VARIABLE_COMPARE = java.util.regex.Pattern.compile("(LT|LE|GT|GE|EQ|NE)[A-Za-z]");

    /**
     * Per GAME (on Game.azBlockLegal; a game runs on one thread, and a lookahead copy is its own game, so visiting one
     * never discards the live game's table): the current state's table, the answer map, each static's classification.
     */
    private static final class Local {
        Table table;
        final LongObjMap<long[]> answers = new LongObjMap<>(1 << 12);
        final IdentityHashMap<StaticAbility, Byte> kinds = new IdentityHashMap<>();
    }

    /** One state's answers. A cell holds 0 (not asked) or 1 + answer + 2 * draws. */
    private static final class Table {
        final Game g;
        final long epoch, sweep, silent;
        /** Inside a solver declaration: its legality scope and generation, which a combat assignment does not move. */
        final Object scope;
        final long gen;
        final Env env;
        Table prev;                                  // dropped once this table is replaced: no chain of states
        final IdentityHashMap<Card, Integer> idx = new IdentityHashMap<>();
        Card[] cards = new Card[32];
        long[] fps = new long[32];
        int[] prevAt = new int[32];                  // the card's index in prev when its answers carry, else -1
        boolean[] reads = new boolean[32];           // an answer about this card can read the board
        int[][] blocks = new int[2][32];             // [nextTurn][card]
        int[][][] pairs = new int[][][]{new int[32][], new int[32][]};   // [nextTurn][attacker][blocker]; rows on first write
        int rows;                                    // pair rows allocated, both nextTurn layers
        int n;

        Table(Game g, Env env, Table prev) {
            this.g = g;
            this.epoch = g.azEpoch;
            this.sweep = g.azSweepGen;
            this.silent = g.azSilentGen;
            this.scope = LiveMemo.scopeOf(g);
            this.gen = scope == null ? 0 : LiveMemo.genOf(scope);
            this.env = env;
            this.prev = prev != null && prev.g == g && prev.env.globals == env.globals && !env.globalReadsBoard
                    && !prev.env.globalReadsBoard ? prev : null;
        }

        /**
         * Inside a solver declaration the table lasts while no live card changes: the solver declares each candidate attack
         * on the live combat, which moves the epoch but no answer here (the combat-dependent parts of a block are asked
         * around these). Outside one, while the game's state is the one it was filled at.
         */
        boolean current(Game game) {
            if (g != game) {
                return false;
            }
            final Object sc = LiveMemo.scopeOf(game);
            if (sc != null || scope != null) {
                return sc == scope && LiveMemo.genOf(sc) == gen;
            }
            return epoch == game.azEpoch && sweep == game.azSweepGen && silent == game.azSilentGen;
        }

        /** A pair cell; 0 (not asked) where its row or cell was never written. */
        int pair(int l, int a, int b) {
            final int[] r = pairs[l][a];
            return r == null || b >= r.length ? 0 : r[b];
        }

        void setPair(int l, int a, int b, int v) {
            int[] r = pairs[l][a];
            if (r == null) {
                r = new int[cards.length];
                rows++;
                pairs[l][a] = r;
            } else if (b >= r.length) {
                r = java.util.Arrays.copyOf(r, cards.length);
                pairs[l][a] = r;
            }
            r[b] = v;
        }

        /** The card's index, assigned at its first question in this state; -1 for a card off the battlefield. */
        int index(Card c) {
            final Integer i = idx.get(c);
            if (i != null) {
                return i;
            }
            final long fp = g.getCardState(c, null) == c && c.isInZone(ZoneType.Battlefield)
                    ? mix(c.azLkiSourceFp(1), c.isDetained() ? 1 : 0) : OFF;
            FPS.increment();
            if (fp == OFF) {
                idx.put(c, -1);
                return -1;
            }
            if (n == cards.length) {
                grow();
            }
            final int k = n++;
            cards[k] = c;
            fps[k] = fp;
            reads[k] = env.boardReaders.contains(c.getId());
            idx.put(c, k);
            int p = -1;
            if (prev != null && !reads[k]) {
                final Integer j = prev.idx.get(c);
                if (j != null && j >= 0 && prev.fps[j] == fp && !prev.reads[j]) {
                    p = j;
                }
            }
            prevAt[k] = p;
            if (p >= 0) {
                CARRIED.increment();
                for (int t = 0; t < 2; t++) {
                    blocks[t][k] = prev.blocks[t][p];
                    if (prev.rows == 0) {
                        continue;                            // no pair was asked in the previous state: nothing carries
                    }
                    for (int o = 0; o < k; o++) {
                        final int q = prevAt[o];
                        if (q >= 0) {
                            final int fw = prev.pair(t, p, q);
                            if (fw != 0) {
                                setPair(t, k, o, fw);
                            }
                            final int bw = prev.pair(t, q, p);
                            if (bw != 0) {
                                setPair(t, o, k, bw);
                            }
                        }
                    }
                }
            }
            return k;
        }

        private void grow() {
            final int c = cards.length * 2;
            cards = java.util.Arrays.copyOf(cards, c);
            fps = java.util.Arrays.copyOf(fps, c);
            prevAt = java.util.Arrays.copyOf(prevAt, c);
            reads = java.util.Arrays.copyOf(reads, c);
            for (int t = 0; t < 2; t++) {
                blocks[t] = java.util.Arrays.copyOf(blocks[t], c);
                pairs[t] = java.util.Arrays.copyOf(pairs[t], c);   // rows kept as they are; setPair widens one when written
            }
        }
    }

    private BlockLegal() {
    }

    private static long mix(long h, long v) {
        return (h ^ v) * 1099511628211L;
    }

    /** CombatUtil.canBlock(blocker, nextTurn). */
    public static boolean blocks(Card b, boolean nextTurn, BooleanSupplier upstream) {
        final Table t = b == null || AUDITING.get() ? null : table(b.getGame());
        final int i = t == null ? -1 : t.index(b);
        if (i < 0) {
            if (t != null) {
                BYPASS_OFFBOARD.increment();
            }
            return upstream.getAsBoolean();
        }
        final int l = nextTurn ? 1 : 0;
        int code = t.blocks[l][i];
        if (code == 0) {
            code = resolve(t, 0, null, b, nextTurn, upstream, -1, i);
            if (code > 0) {
                t.blocks[l][i] = code;
            }
            return (Math.abs(code) - 1 & 1) == 1;
        }
        return reuse(code, upstream, 0, null, b, nextTurn);
    }

    /** CombatUtil.canBlock(attacker, blocker, nextTurn). */
    public static boolean pair(Card a, Card b, boolean nextTurn, BooleanSupplier upstream) {
        final Table t = a == null || b == null || AUDITING.get() ? null : table(b.getGame());
        final int ia = t == null ? -1 : t.index(a);
        final int ib = ia < 0 ? -1 : t.index(b);
        if (ib < 0) {
            if (t != null) {
                BYPASS_OFFBOARD.increment();
            }
            return upstream.getAsBoolean();
        }
        return pairAt(t, ia, ib, a, b, nextTurn, upstream);
    }

    private static boolean pairAt(Table t, int ia, int ib, Card a, Card b, boolean nextTurn, BooleanSupplier upstream) {
        final int l = nextTurn ? 1 : 0;
        int code = t.pair(l, ia, ib);
        if (code == 0) {
            code = resolve(t, 1, a, b, nextTurn, upstream, ia, ib);
            if (code > 0) {
                t.setPair(l, ia, ib, code);
            }
            return (Math.abs(code) - 1 & 1) == 1;
        }
        return reuse(code, upstream, 1, a, b, nextTurn);
    }

    /**
     * The race features' legality, a turn to come: mBy[j][i] = can T[i] block M[j], tBy[i][j] = can M[j] block T[i] --
     * read from the table by index, in the order the per-pair loop asked (so a cell filled here draws where the loop's
     * call drew). A cell not yet filled, a card off the battlefield and an audit run go through CombatUtil as before.
     */
    public static void fillRace(List<Card> M, List<Card> T, boolean[][] mBy, boolean[][] tBy) {
        final Game g = !M.isEmpty() ? M.get(0).getGame() : !T.isEmpty() ? T.get(0).getGame() : null;
        final Table t = AUDIT || AUDITING.get() ? null : table(g);
        final int[] im = new int[M.size()];
        final int[] it = new int[T.size()];
        for (int j = 0; j < im.length; j++) {
            im[j] = t == null ? -1 : t.index(M.get(j));
        }
        for (int i = 0; i < it.length; i++) {
            it[i] = t == null ? -1 : t.index(T.get(i));
        }
        for (int j = 0; j < im.length; j++) {
            for (int i = 0; i < it.length; i++) {
                mBy[j][i] = laterBlocks(t, it[i], T.get(i)) && laterPair(t, im[j], it[i], M.get(j), T.get(i));
                tBy[i][j] = laterBlocks(t, im[j], M.get(j)) && laterPair(t, it[i], im[j], T.get(i), M.get(j));
            }
        }
    }

    private static boolean laterBlocks(Table t, int i, Card b) {
        final int code = t == null || i < 0 ? 0 : t.blocks[1][i];
        if (code == 0) {
            return forge.game.combat.CombatUtil.canBlock(b, true);
        }
        return reuse(code, null, 0, null, b, true);
    }

    private static boolean laterPair(Table t, int ia, int ib, Card a, Card b) {
        final int code = t == null || ia < 0 || ib < 0 ? 0 : t.pair(1, ia, ib);
        if (code == 0) {
            return forge.game.combat.CombatUtil.canBlock(a, b, true);
        }
        return reuse(code, null, 1, a, b, true);
    }

    /** The current state's table for this thread's game, or null for a game no epoch tracks. */
    private static Table table(Game g) {
        if (g == null || !MutationEpoch.isTracked(g)) {
            BYPASS_UNTRACKED.increment();
            return null;
        }
        Local l = (Local) g.azBlockLegal;
        if (l == null) {
            l = new Local();
            g.azBlockLegal = l;
        }
        final Table t = l.table;
        if (t != null && t.current(g)) {
            return t;
        }
        final Table nt = new Table(g, env(l, g), t);
        if (t != null) {
            t.prev = null;
        }
        l.table = nt;
        STATES.increment();
        return nt;
    }

    /** A cell reused: replay its draws (or, auditing, recompute and compare). */
    private static boolean reuse(int code, BooleanSupplier upstream, int kind, Card a, Card b, boolean nextTurn) {
        TABLE_HITS.increment();
        final boolean ans = (code - 1 & 1) == 1;
        final long draws = (code - 1) >>> 1;
        if (AUDIT) {
            return audit(ans, draws, upstream, kind, a, b, nextTurn);
        }
        if (draws > 0) {
            forge.util.MyRandom.burn(draws);
        }
        return ans;
    }

    /**
     * A cell not yet filled in this state: the per-game map (keyed on the two fingerprints and the environment), else
     * Forge. Returns the cell's code; negative when it must not be kept (its answer read what the key does not hold).
     */
    private static int resolve(Table t, int kind, Card a, Card b, boolean nextTurn, BooleanSupplier upstream, int ia, int ib) {
        final Local l = (Local) t.g.azBlockLegal;
        long h = mix(1469598103934665603L, kind * 2L + (nextTurn ? 1 : 0));
        h = mix(h, t.fps[ib]);
        h = mix(h, ia < 0 ? 0L : t.fps[ia]);
        h = mix(h, t.env.globals);
        if (t.env.globalReadsBoard || t.reads[ib] || (ia >= 0 && t.reads[ia])) {
            h = mix(h, t.env.board());
            BOARD_KEYED.increment();
        }
        final long[] e = l.answers.get(h);
        if (e != null) {
            MAP_HITS.increment();
            if (AUDIT) {
                audit(e[0] == 1, e[1], upstream, kind, a, b, nextTurn);
            } else if (e[1] > 0) {
                forge.util.MyRandom.burn(e[1]);
            }
            return (int) (1 + e[0] + 2 * e[1]);
        }
        COMPUTED.increment();
        final long d0 = forge.util.MyRandom.draws();
        final boolean r = upstream.getAsBoolean();
        final long drawn = forge.util.MyRandom.draws() - d0;
        final int code = (int) (1 + (r ? 1 : 0) + 2 * Math.max(0, drawn));
        if (d0 < 0 || b.hasKeyword("CARDNAME can't attack or block alone.") || b.hasKeyword("CARDNAME can't block alone.")) {
            NOT_KEPT.increment();                    // an uncounted generator; or the controller's creature count read
            return -code;
        }
        if (l.answers.size() > CAP) {
            l.answers.clear();
        }
        l.answers.put(h, new long[]{r ? 1 : 0, drawn});
        return code;
    }

    private static boolean audit(boolean ans, long draws, BooleanSupplier upstream, int kind, Card a, Card b, boolean nextTurn) {
        AUDITED.increment();
        AUDITING.set(true);
        final long d0 = forge.util.MyRandom.draws();
        final boolean fresh;
        try {
            fresh = upstream.getAsBoolean();
        } finally {
            AUDITING.set(false);
        }
        final long drawn = d0 < 0 ? 0L : forge.util.MyRandom.draws() - d0;
        if (fresh != ans || drawn != draws) {
            MISMATCH.increment();
            if (MISMATCH.sum() <= 20) {
                final Game g = b.getGame();
                System.out.println("[blocklegal] MISMATCH " + (kind == 0 ? "blocks " + b : "pair " + a + " <- " + b)
                        + " nextTurn=" + nextTurn + " kept=" + ans + "/" + draws + " fresh=" + fresh + "/" + drawn
                        + " turn=" + g.getPhaseHandler().getTurn() + " phase=" + g.getPhaseHandler().getPhase());
                System.out.flush();
            }
        }
        return fresh;
    }

    /** One state of the game's blocking environment. */
    private static final class Env {
        final Game g;
        long globals;
        boolean globalReadsBoard;
        final java.util.Set<Integer> boardReaders = new java.util.HashSet<>();
        private long board;
        private boolean boardBuilt;

        Env(Game g) {
            this.g = g;
        }

        /** Everything a condition, a defender test or a variable can read: built at the first question that needs it. */
        long board() {
            if (!boardBuilt) {
                long h = mix(PairMemo.entityKey(g.getPhaseHandler().getPlayerTurn()),
                        g.getPhaseHandler().getPhase() == null ? -1 : g.getPhaseHandler().getPhase().ordinal());
                h = mix(h, g.getPhaseHandler().getTurn());
                for (final Player p : g.getPlayers()) {
                    h = mix(mix(h, p.getLife()), p.getCardsIn(ZoneType.Hand).size());
                    long gy = 0L;
                    for (final Card c : p.getCardsIn(ZoneType.Graveyard)) {
                        gy += c.getId() * 0xC2B2AE3D27D4EB4FL;
                    }
                    long bf = 0L;
                    for (final Card c : p.getCardsIn(ZoneType.Battlefield)) {
                        bf += c.azLkiSourceFp(1) * 0x165667B19E3779F9L;
                    }
                    h = mix(mix(h, gy), bf);
                }
                board = h;
                boardBuilt = true;
            }
            return board;
        }
    }

    private static final byte NONE = 0, GLOBAL = 1, GLOBAL_READS = 2, SELF = 3, SELF_READS = 4;

    private static Env env(Local l, Game g) {
        final Env e = new Env(g);
        long globals = 0L;
        for (final Player p : g.getPlayers()) {
            for (final ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Command}) {
                // the zone index's static carriers: a card with no static adds nothing here (the sum and the reader set do
                // not depend on order); a phased-out card is not in the battlefield's view
                for (final Card c : Game.azCarriersIn(p.getZone(z), forge.azbridge.ZoneCarriers.STATICS)) {
                    if (z == ZoneType.Battlefield && c.isPhasedOut()) {
                        continue;
                    }
                    boolean global = false;
                    for (final StaticAbility st : c.getStaticAbilities()) {
                        Byte k = l.kinds.get(st);
                        if (k == null) {
                            k = classify(st);
                            l.kinds.put(st, k);
                        }
                        if (k == GLOBAL || k == GLOBAL_READS) {
                            global = true;
                            e.globalReadsBoard |= k == GLOBAL_READS;
                        } else if (k == SELF_READS) {
                            e.boardReaders.add(c.getId());
                        }
                    }
                    if (global) {
                        globals += c.azEffectsFp() * 0x9E3779B97F4A7C15L;
                    }
                }
            }
        }
        e.globals = globals;
        return e;
    }

    /** A static ability's text is fixed for the object: classified once. */
    private static byte classify(StaticAbility st) {
        boolean blocking = false;
        for (final StaticAbilityMode m : MODES) {
            blocking |= st.checkMode(m);
        }
        if (!blocking) {
            return NONE;
        }
        boolean self = false;
        for (final String k : SCOPE_PARAMS) {
            final String v = st.getParam(k);
            self |= v != null && (v.equals("Creature.Self") || v.equals("Card.Self"));
        }
        boolean reads = false;
        for (final Map.Entry<String, String> en : st.getMapParams().entrySet()) {
            reads |= PairMemo.isConditionKey(en.getKey()) || en.getKey().equals("ValidDefender");
            final String v = en.getValue();
            reads |= v != null && (VARIABLE_COMPARE.matcher(v).find() || v.contains("Count$"));
        }
        return self ? (reads ? SELF_READS : SELF) : (reads ? GLOBAL_READS : GLOBAL);
    }

    public static String report() {
        return String.format("BLOCK LEGALITY (a table per state, carried by card): %,d read from the table,"
                        + " %,d carried into a new state's table, %,d from the per-game map, %,d computed (%,d keyed on the"
                        + " board); %,d states, %,d card fingerprints; uncached: %,d untracked game, %,d off the battlefield;"
                        + " %,d not kept%s",
                TABLE_HITS.sum(), CARRIED.sum(), MAP_HITS.sum(), COMPUTED.sum(), BOARD_KEYED.sum(), STATES.sum(),
                FPS.sum(), BYPASS_UNTRACKED.sum(), BYPASS_OFFBOARD.sum(), NOT_KEPT.sum(),
                AUDIT ? String.format(" | AUDIT: %,d compared, %,d MISMATCHED", AUDITED.sum(), MISMATCH.sum()) : "");
    }
}
