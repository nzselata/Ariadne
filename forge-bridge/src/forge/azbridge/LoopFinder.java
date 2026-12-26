package forge.azbridge;

import forge.StaticData;
import forge.ai.ComputerUtil;
import forge.ai.PlayerControllerAi;
import forge.ai.simulation.GameCopier;
import forge.card.MagicColor;
import forge.card.mana.ManaAtom;
import forge.deck.Deck;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.GameState;
import forge.game.ability.effects.CharmEffect;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.card.CounterEnumType;
import forge.game.card.CounterType;
import forge.game.cost.CostPayment;
import forge.game.player.Player;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;
import forge.game.trigger.WrappedAbility;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;
import forge.LobbyPlayer;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/**
 * Does this board hold an infinite loop for its active player, within one main phase?
 *
 * <p>Each case is a list of cards: permanents start untapped on seat 0's battlefield, everything else (instants,
 * sorceries, auras) in its hand, with a floating mana pool of every colour and a basic-land library for both seats; seat
 * 1 has an empty board. The search plays seat 0's own actions only (spells, activated abilities, nonland mana abilities)
 * and lets the stack resolve after each, the opponent never responding. Every choice the search makes -- the action,
 * an X, a mode, a target, a "may", an entity or a card to choose, for a spell or for a trigger -- is one entry of a
 * TAPE, and every run replays its tape on a fresh exact copy of the applied board. The tree is walked by altering
 * tapes, never by copying a copy (a copy's copy takes Forge's paper-card path, not the snapshot every lookahead here is
 * built on).
 *
 * <p>*** A LOOP IS A STATE THAT COVERS AN EARLIER STATE ON ITS OWN PATH. *** The stamp is a multiset of card signatures
 * (zone, controller, name, token, tapped, sick, face-down, attachment, damage, -1/-1 counters: everything about a card
 * that can disable an action) plus resources (life, floating mana by colour, counters, power and toughness, storm, the
 * opponent's life negated, the opponent's library and graveyard). State B covers A when their skeletons (phase, turn,
 * stack, the opponent's board and hand) are equal, every count and resource of B is at least A's, and one is larger:
 * then the actions from A to B are enabled again at B and leave it larger again (Karp-Miller), which is what makes the
 * loop unbounded. Our library may shrink along a loop; such a loop is reported as bounded by the library.
 *
 * <p>*** EVERY COVERING IS VERIFIED BY REPEATING IT. *** The covering argument assumes more never disables an action,
 * which Magic breaks (a once-per-turn ability, the legend rule, a token that dies to its own count). So the segment is
 * replayed {@code --repeats} more times, each choice found again by its LABEL (a card's signature, not its id or
 * its position, both of which move as tokens accumulate), and each repetition must cover the one before it.
 *
 * <p>Flags: --cases=FILE (one case per line: {@code name<TAB>card;card;...}), --out=FILE (results, one
 * TSV row per case, appended and flushed; a case already in it is skipped, so a killed run resumes), --depth
 * (actions per run), --runs (runs per case), --repeats, --pool (floating mana of each colour), --res (stack
 * resolutions after one action before it counts as a mandatory loop); -Daz.trace=looptrace. These are the tool's own
 * program arguments (ToolArgs, printed at start), not -D properties. The loop draw's count is raised far above --res here.
 */
public final class LoopFinder {

    static int DEPTH = 6;
    /**
     * The depths searched in turn (--depths=1,2,3,6). Shallow first finds the short loops in a few runs; but a
     * NONE must exhaust the tree anyway, and every pass re-searches all the shallower ones, so past the depths where
     * loops are found the schedule jumps to DEPTH -- measured slower, since the shallow passes are what keep the deep
     * ones small. Default: every depth from 2 to DEPTH.
     */
    static int[] DEPTHS = depthSchedule("");

    static int[] depthSchedule(String spec) {
        if (spec.isBlank()) {
            // from 2: each pass discards its pruning tables, so the one-action pass was redone in full by the
            // two-action pass (a quarter of all runs); a one-action loop is found in the two-action pass's first runs
            final int[] all = new int[Math.max(1, DEPTH - 1)];
            for (int i = 0; i < all.length; i++) {
                all[i] = Math.min(DEPTH, i + 2);
            }
            return all;
        }
        return java.util.Arrays.stream(spec.split(",")).mapToInt(s -> Integer.parseInt(s.trim()))
                .filter(x -> x >= 1 && x <= DEPTH).toArray();
    }
    static int RUNS = 4000;
    /**
     * Confirming passes after a covering (--repeats). Off by default: the stamp carries what is used up this turn
     * (appendUseLimits), and with it the pass changed no verdict on the 130-case benchmark (2026-10-28); it only picked a
     * later segment as the loop (Mikaeus and Triskelion's second trip around instead of its first).
     */
    static int REPEATS = 0;
    /** A fixed pool of this much of every colour; 0 (the default) sizes it from the case's costs (poolFor). */
    static int POOL = 0;
    /** A case's whole search, every setup together, stops here and reports UNKNOWN for what it had not finished. */
    static long BUDGET_MS = 1000L;
    static int RES_CAP = 400;
    static final int RESPONSES = 2;
    static int THREADS = 8;
    /**
     * The NUDGES: one copy each of a few one-shot cards, tried only when a case's own setups find nothing. A loop that
     * needs something to happen once before it can run (Sanguine Bond and Exquisite Blood need a first life gain) is
     * started by one; none can be part of the repeated segment, since the copy is gone once cast. *** AT MOST ONE IS
     * CAST PER RUN *** (see actions): a nudge starts a loop, it does not build one, and letting the search interleave
     * them in every order, mode and target spent a non-combo's whole budget on orderings of one-shot cards. They are
     * chosen to offer as few choices as possible: Sacred Nectar ("you gain 4 life", no target), not Healing Salve (two
     * modes, any target).
     */
    static final String DEFAULT_NUDGES = "Sacred Nectar;Flame Rift;Village Rites;Raise the Alarm;Opt;Battlegrowth";
    static List<String> NUDGES = nudges(DEFAULT_NUDGES);                // --nudges= (empty): no nudge pass
    static Set<String> NUDGE_NAMES = Set.copyOf(NUDGES);

    static List<String> nudges(String spec) {
        return java.util.Arrays.stream(spec.split(";")).map(String::trim).filter(s -> !s.isEmpty()).toList();
    }

    /** Whether seat 0 has cast one of its nudges already in this run. */
    static boolean nudgeCast(Player me) {
        for (Card c : me.getGame().getCardsIn(ZoneType.listValueOf("Stack,Graveyard,Exile"))) {
            if (NUDGE_NAMES.contains(c.getName()) && me.equals(c.getOwner())) {
                return true;
            }
        }
        return false;
    }

    /** How many placements to try (1 = the plain board only): a debugging limit. */
    static final int PLACEMENTS = Integer.MAX_VALUE;
    static long SEED = 1L;
    static final boolean TRACE = AzFlags.on("looptrace");
    /** -Daz.trace=looptiming: one line per setup, how its time divides (board, pool, search). */
    static final boolean TIMING = AzFlags.on("looptiming");
    /** Nanoseconds per phase of a run, this thread: copy, list, cast, resolve, state+triggers, stamp, compare, prune. */
    static final ThreadLocal<long[]> PHASES = ThreadLocal.withInitial(() -> new long[13]);
    static final String[] PHASE_NAMES = {"copy", "list actions", "cast/activate", "resolve", "state+triggers", "stamp",
            "compare", "prune", "steps", "replayed steps", "verify ms", "verifies", "max depth"};
    static long CASE_MS = 120_000L;
    /** CPU time the hosts' threads spent searching (not waiting, not building games): the benchmark's measure. */
    static final java.util.concurrent.atomic.AtomicLong SEARCH_CPU_NS = new java.util.concurrent.atomic.AtomicLong();
    static final int SNAP_CAP = 64;
    /**
     * -Daz.trace=loopsample: a profiler that cannot miss the search thread. JFR sampled it a fraction of the time it ran;
     * this grabs the host thread's whole stack every millisecond (whatever its state) while a search is on it, and
     * prints per-method inclusive and self counts at the end. Safepoint-biased like any getStackTrace sampler, but it
     * sees every millisecond the search spends.
     */
    static final boolean SAMPLE = AzFlags.on("loopsample");
    static volatile Thread SAMPLED;
    static final Map<String, Long> SAMPLE_INCL = new java.util.concurrent.ConcurrentHashMap<>();
    static final Map<String, Long> SAMPLE_SELF = new java.util.concurrent.ConcurrentHashMap<>();
    static final java.util.concurrent.atomic.AtomicLong SAMPLE_N = new java.util.concurrent.atomic.AtomicLong();
    /** --samplewho=Class.method,...: for these methods, also who called them (the first one on the stack wins). */
    static Set<String> SAMPLE_WHO = Set.of("");
    static final Map<String, Long> SAMPLE_CHAINS = new java.util.concurrent.ConcurrentHashMap<>();

    static void startSampler() {
        final Thread s = new Thread(() -> {
            while (true) {
                final Thread x = SAMPLED;
                if (x != null) {
                    final StackTraceElement[] st = x.getStackTrace();
                    boolean searching = false;
                    for (StackTraceElement e : st) {
                        if (e.getMethodName().equals("search") && e.getClassName().endsWith("LoopFinder")) {
                            searching = true;
                            break;
                        }
                    }
                    if (searching && st.length > 0) {
                        for (int k = 0; k < st.length; k++) {
                            if (SAMPLE_WHO.contains(frame(st[k]))) {
                                final StringBuilder chain = new StringBuilder(frame(st[k]));
                                for (int q = k + 1; q < Math.min(st.length, k + 9); q++) {
                                    chain.append(" <- ").append(frame(st[q])).append(':').append(st[q].getLineNumber());
                                }
                                SAMPLE_CHAINS.merge(chain.toString(), 1L, Long::sum);
                                break;
                            }
                        }
                        SAMPLE_N.incrementAndGet();
                        SAMPLE_SELF.merge(frame(st[0]), 1L, Long::sum);
                        final Set<String> seenHere = new HashSet<>();
                        for (StackTraceElement e : st) {
                            final String f = frame(e);
                            if (seenHere.add(f)) {
                                SAMPLE_INCL.merge(f, 1L, Long::sum);
                            }
                        }
                    }
                }
                try {
                    Thread.sleep(1);
                } catch (InterruptedException ex) {
                    return;
                }
            }
        }, "loopfinder-sampler");
        s.setDaemon(true);
        s.start();
    }

    private static String frame(StackTraceElement e) {
        final String c = e.getClassName();
        return c.substring(c.lastIndexOf('.') + 1) + "." + e.getMethodName();
    }

    static void printSamples() {
        final long n = Math.max(1, SAMPLE_N.get());
        System.out.println("SAMPLES " + n + " (1 ms apart, search only)");
        System.out.println("SAMPLES inclusive (on the stack):");
        SAMPLE_INCL.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue(), a.getValue())).limit(70)
                .forEach(e -> System.out.printf("SAMPLES   %5.1f%%  %s%n", 100.0 * e.getValue() / n, e.getKey()));
        if (!SAMPLE_CHAINS.isEmpty()) {
            System.out.println("SAMPLES callers of the watched methods:");
            SAMPLE_CHAINS.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue(), a.getValue())).limit(25)
                    .forEach(e -> System.out.printf("SAMPLES   %5.1f%%  %s%n", 100.0 * e.getValue() / n, e.getKey()));
        }
        System.out.println("SAMPLES self (top of the stack):");
        SAMPLE_SELF.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue(), a.getValue())).limit(30)
                .forEach(e -> System.out.printf("SAMPLES   %5.1f%%  %s%n", 100.0 * e.getValue() / n, e.getKey()));
    }

    /** -Daz.audit=loopsnapcheck: every snapshot is copied once more and must stamp exactly as the state it froze. */
    static final boolean SNAP_CHECK = AzFlags.on("loopsnapcheck");
    static final java.util.concurrent.atomic.AtomicLong SNAP_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    // ---------------------------------------------------------------------------------------------------- the tape

    /** One recorded choice: replayed by index while exploring, by label while verifying a loop. */
    record Choice(int idx, String label, boolean byLabel) { }

    /** Thrown when a replayed choice is not on offer: the run is discarded. */
    static final class Abort extends RuntimeException {
        Abort(String why) {
            super(why, null, false, false);
        }
    }

    static final class Tape {
        final List<Choice> script;
        int pos;
        final List<int[]> taken = new ArrayList<>();          // {index, options}
        final List<String> labels = new ArrayList<>();
        final List<String> kinds = new ArrayList<>();
        String invalid;

        Tape(List<Choice> script) {
            this.script = script;
        }

        /** The option to take among {@code opts}: the script's, else the first (a new branch point). */
        int choose(String kind, List<String> opts) {
            final int n = opts.size();
            int c = 0;
            if (pos < script.size()) {
                final Choice ch = script.get(pos);
                c = ch.byLabel ? opts.indexOf(ch.label) : ch.idx;
                if (c < 0 || c >= n) {
                    // Forge may catch this and carry on; the flag still discards the run
                    invalid = kind + ": " + (ch.byLabel ? "'" + ch.label + "' not offered" : ch.idx + " of " + n);
                    throw new Abort(invalid);
                }
            }
            pos++;
            taken.add(new int[]{c, n});
            labels.add(opts.get(c));
            kinds.add(kind);
            if (TRACE) {
                System.out.println("      choose " + kind + " [" + c + "/" + n + "] " + opts.get(c));
            }
            return c;
        }

        /** Continue from a snapshot: its choices so far, as if this tape had made them. */
        void restore(Snap s) {
            pos = s.pos;
            taken.addAll(s.taken);
            labels.addAll(s.labels);
            kinds.addAll(s.kinds);
        }

        String prefixKey(int upTo) {
            final StringBuilder sb = new StringBuilder();
            for (int i = 0; i < upTo; i++) {
                sb.append(taken.get(i)[0]).append(',');
            }
            return sb.toString();
        }
    }

    static final ThreadLocal<Tape> TAPE = new ThreadLocal<>();

    static int choose(String kind, List<String> opts) {
        final Tape t = TAPE.get();
        return t == null ? 0 : t.choose(kind, opts);
    }

    /**
     * True while a finder run plays on this thread for {@code p}'s seat: its costs are the tape's (LoopCostDecision)
     * and its mana is paid from the pool alone (ComputerUtilMana), since a mana ability is one of the search's actions.
     */
    public static boolean pays(Player p) {
        return TAPE.get() != null && p != null && p.getController() instanceof LoopController lc && lc.ours;
    }

    /** As {@link #pays}, for mana: the pool alone pays. */
    public static boolean poolOnly(Player p) {
        return TAPE.get() != null && p != null && p.getController() instanceof LoopController lc && lc.ours;
    }

    static final java.util.concurrent.atomic.AtomicLong COST_SETS_CUT = new java.util.concurrent.atomic.AtomicLong();
    private static final int MAX_COST_SETS = 128;

    /**
     * {@code k} of {@code valid}, chosen on the tape: every distinct k-subset is an option (identical cards make one
     * option, by label), so the search branches over which cards pay. Null when fewer than k are legal (unpayable).
     */
    static List<Card> chooseSubset(String kind, List<Card> valid, int k, Player me) {
        if (k <= 0) {
            return new ArrayList<>();
        }
        if (valid.size() < k) {
            return null;
        }
        final List<Card> sorted = new ArrayList<>(valid);
        final Map<Card, String> lb = new java.util.IdentityHashMap<>();
        for (Card c : sorted) {
            lb.put(c, sig(c, me));
        }
        sorted.sort(java.util.Comparator.comparing(lb::get));
        final int n = sorted.size();
        final LinkedHashMap<String, int[]> sets = new LinkedHashMap<>();
        final int[] idx = new int[k];
        for (int i = 0; i < k; i++) {
            idx[i] = i;
        }
        while (true) {
            final StringBuilder sb = new StringBuilder();
            for (int j : idx) {
                sb.append(sb.length() == 0 ? "" : " + ").append(lb.get(sorted.get(j)));
            }
            sets.putIfAbsent(sb.toString(), idx.clone());
            if (sets.size() >= MAX_COST_SETS) {
                COST_SETS_CUT.incrementAndGet();         // reported: options past the cap were not searched
                break;
            }
            int i = k - 1;
            while (i >= 0 && idx[i] == n - k + i) {
                i--;
            }
            if (i < 0) {
                break;
            }
            idx[i]++;
            for (int j = i + 1; j < k; j++) {
                idx[j] = idx[j - 1] + 1;
            }
        }
        final List<String> labels = new ArrayList<>(sets.keySet());
        final int[] pick = sets.get(labels.get(labels.size() > 1 ? choose(kind, labels) : 0));
        final List<Card> out = new ArrayList<>(k);
        for (int j : pick) {
            out.add(sorted.get(j));
        }
        return out;
    }

    // ---------------------------------------------------------------------------------------------------- labels

    /**
     * What a card IS for the loop: everything that can disable one of its actions. Not its id (a token made by the
     * next repetition has a new one), not its counters other than -1/-1 (resources), not its power (a resource).
     */
    static String sig(Card c, Player me) {
        final ZoneType z = c.getZone() == null ? null : c.getZone().getZoneType();
        final StringBuilder sb = new StringBuilder();
        sb.append(z == null ? "?" : z.name().substring(0, 2)).append('|')
                .append(c.getController() != null && c.getController().equals(me) ? "me" : "op").append('|')
                .append(c.getName());
        if (c.isToken()) {
            sb.append("|tok");
        }
        if (z != ZoneType.Battlefield) {
            return sb.toString();
        }
        if (c.isTapped()) {
            sb.append("|T");
        }
        if (c.isSick()) {
            sb.append("|sick");
        }
        if (c.isFaceDown()) {
            sb.append("|fd");
        }
        if (c.isPhasedOut()) {
            sb.append("|ph");
        }
        final GameEntity on = c.getEntityAttachedTo();
        if (on != null) {
            sb.append("|on:").append(on instanceof Player p ? (p.equals(me) ? "P:me" : "P:op") : on.getName());
        }
        if (c.getDamage() > 0) {
            sb.append("|dmg").append(c.getDamage());
        }
        final int m1 = c.getCounters(CounterEnumType.M1M1);
        if (m1 > 0) {
            sb.append("|m1m1x").append(m1);
        }
        // *** WHAT IT IS NOW, NOT WHAT IT WAS PRINTED: colours, types, keywords. *** Dominance pruning reads a state with
        // less mana as "nothing new", so a paid change of characteristics must be part of the card: Heliod giving
        // Walking Ballista lifelink, Grand Architect turning Pili-Pala blue. Without them those states were pruned as
        // the same board with less mana, and the loops behind them were never reached.
        sb.append("|col:").append(c.getColor()).append("|type:").append(c.getType());
        final java.util.TreeSet<String> kws = new java.util.TreeSet<>();
        for (forge.game.keyword.KeywordInterface k : c.getKeywords()) {
            kws.add(k.getOriginal());
        }
        if (!kws.isEmpty()) {
            sb.append("|kw:").append(String.join(",", kws));
        }
        appendUseLimits(sb, c);
        return sb.toString();
    }

    /**
     * *** WHAT IS USED UP THIS TURN IS PART OF THE CARD. *** A planeswalker that has activated a loyalty ability, an
     * ability or trigger with a per-turn or per-game limit that has been used: the same card with the use left is a
     * different state, not a smaller one. Without this, Nissa, Voice of Zendikar's +1 (more loyalty, one more Plant)
     * covered the state before it, and only the confirming pass found the +1 was no longer offered. Uses of abilities
     * WITHOUT a limit stay out: Kiki-Jiki's activations count nothing that matters, and counting them would stop its
     * loop from ever covering.
     */
    static void appendUseLimits(StringBuilder sb, Card c) {
        if (c.getPlaneswalkerAbilityActivated() > 0) {
            sb.append("|pw").append(c.getPlaneswalkerAbilityActivated());
            if (c.planeswalkerActivationLimitUsed()) {
                sb.append('+');
            }
        }
        if (c.azHasTurnActivations() || !c.getAbilityActivatedThisGame().isEmpty()) {
            int i = 0;
            for (SpellAbility sa : c.getSpellAbilities()) {
                i++;
                final forge.game.spellability.SpellAbilityRestriction res = sa.getRestrictions();
                if (res == null || sa.isPwAbility()) {
                    continue;
                }
                final int turn = res.getLimitToCheck() != null ? c.getAbilityActivatedThisTurn(sa) : 0;
                final int game = res.getGameLimitToCheck() != null ? c.getAbilityActivatedThisGame(sa) : 0;
                if (turn > 0 || game > 0) {
                    sb.append("|used").append(i).append(':').append(turn).append('/').append(game);
                }
            }
        }
        int i = 0;
        for (forge.game.trigger.Trigger t : c.getTriggers()) {
            i++;
            if (t.hasParam("ActivationLimit") || t.hasParam("GameActivationLimit")) {
                final int turn = t.hasParam("ActivationLimit") ? t.getActivationsThisTurn() : 0;
                final int game = t.hasParam("GameActivationLimit") ? t.getActivationsThisGame() : 0;
                if (turn > 0 || game > 0) {
                    sb.append("|fired").append(i).append(':').append(turn).append('/').append(game);
                }
            }
        }
    }

    static String lab(Object o, Player me) {
        if (o instanceof Player p) {
            return p.equals(me) ? "P:me" : "P:op";
        }
        if (o instanceof Card c) {
            return sig(c, me);
        }
        if (o instanceof SpellAbility sa) {
            return (sa.getHostCard() == null ? "?" : sig(sa.getHostCard(), me)) + " :: " + sa.getDescription();
        }
        return String.valueOf(o);
    }

    /** Distinct labels in a stable order, each with the first option that carries it: identical cards are one choice. */
    static <T> List<T> dedupeSorted(List<T> opts, Player me, List<String> outLabels) {
        // *** BEST FOR US FIRST: the opponent, then the opponent's things, then ours. *** Dominance prunes a state only
        // when one at least as good was reached BEFORE it, so the order decides what is pruned: pinging the opponent
        // tried first makes "ping myself" a dominated sibling; alphabetical order put "P:me" first, and every
        // self-harming subtree was searched in full (Triskelion's four targets per ping)
        final TreeMap<String, T> byLabel = new TreeMap<>(java.util.Comparator
                .comparingInt((String l) -> l.equals("P:op") ? 0 : l.contains("|op|") ? 1 : 2)
                .thenComparing(java.util.Comparator.naturalOrder()));
        for (T o : opts) {
            byLabel.putIfAbsent(lab(o, me), o);
        }
        outLabels.addAll(byLabel.keySet());
        return new ArrayList<>(byLabel.values());
    }

    // ---------------------------------------------------------------------------------------------------- the stamp

    /**
     * {@code board}: the exact composition (every "n:" count), the key dominance files a state under, so a state is only
     * ever compared with states of the same cards; {@code exact}: the whole state, built once.
     */
    record Stamp(String skeleton, TreeMap<String, Long> res, String board, String exact) {
        Stamp(String skeleton, TreeMap<String, Long> res) {
            this(skeleton, res, boardOf(res), skeleton + res);
        }
    }

    static String boardOf(TreeMap<String, Long> res) {
        final StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Long> e : res.entrySet()) {
            if (e.getKey().startsWith("n:")) {
                sb.append(e.getKey()).append('=').append(e.getValue()).append(';');
            }
        }
        return sb.toString();
    }

    /** One key of a merged walk over two resource maps (absent = 0); return false to stop the walk. */
    interface KeyDiff {
        boolean visit(String key, long a, long b);
    }

    /** Walks the union of two sorted resource maps in order, without building the union. */
    static void walk(TreeMap<String, Long> a, TreeMap<String, Long> b, KeyDiff f) {
        final java.util.Iterator<Map.Entry<String, Long>> ia = a.entrySet().iterator();
        final java.util.Iterator<Map.Entry<String, Long>> ib = b.entrySet().iterator();
        Map.Entry<String, Long> ea = ia.hasNext() ? ia.next() : null;
        Map.Entry<String, Long> eb = ib.hasNext() ? ib.next() : null;
        while (ea != null || eb != null) {
            final int c = ea == null ? 1 : eb == null ? -1 : ea.getKey().compareTo(eb.getKey());
            final boolean go;
            if (c == 0) {
                go = f.visit(ea.getKey(), ea.getValue(), eb.getValue());
                ea = ia.hasNext() ? ia.next() : null;
                eb = ib.hasNext() ? ib.next() : null;
            } else if (c < 0) {
                go = f.visit(ea.getKey(), ea.getValue(), 0L);
                ea = ia.hasNext() ? ia.next() : null;
            } else {
                go = f.visit(eb.getKey(), 0L, eb.getValue());
                eb = ib.hasNext() ? ib.next() : null;
            }
            if (!go) {
                return;
            }
        }
    }

    static Stamp stamp(Game g, Player me) {
        final TreeMap<String, Long> res = new TreeMap<>();
        final List<String> skel = new ArrayList<>();
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        // the stack bottom to top: a loop that never empties it covers only at the same stack
        final StringBuilder stack = new StringBuilder();
        for (forge.game.spellability.SpellAbilityStackInstance si : g.getStack()) {
            stack.insert(0, stackItem(si.getSpellAbility(), me) + " | ");
        }
        skel.add("turn " + ph.getTurn() + " " + ph.getPhase() + " " + (me.equals(ph.getPlayerTurn()) ? "me" : "op")
                + (g.isGameOver() ? " OVER" : "") + " stack [" + stack + "]");
        // registered, not getPlayers(): a player who has lost leaves that list, and with it the stamp's evidence of the win
        for (Player p : g.getRegisteredPlayers()) {
            final boolean mine = p.equals(me);
            if (mine) {
                res.put("life:me", (long) p.getLife());
                for (byte c : ManaAtom.MANATYPES) {
                    final int n = p.getManaPool().getAmountOfColor(c);
                    if (n > 0) {
                        res.put("mana:" + MagicColor.toShortString(c), (long) n);
                    }
                }
                // the zone's own size, never getCardsIn: that builds every unbuilt library card of the copy just to count
                res.put("lib:me", (long) p.getZone(ZoneType.Library).size());
                res.put("storm", (long) p.getSpellsCastThisTurn());
            } else {
                res.put("life:op", (long) -p.getLife());
                res.put("lib:op", (long) -p.getZone(ZoneType.Library).size());
                skel.add("op lost " + p.hasLost());
            }
            for (com.google.common.collect.Multiset.Entry<CounterType> e : p.getCounters().entrySet()) {
                final String k = (mine ? "pc:me:" : "pc:op:") + e.getElement();
                if (mine || e.getElement().is(CounterEnumType.POISON)) {
                    res.put(k, (long) e.getCount());
                } else {
                    skel.add(k + "=" + e.getCount());
                }
            }
            for (ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Hand, ZoneType.Graveyard, ZoneType.Exile,
                    ZoneType.Command}) {
                for (Card c : p.getCardsIn(z)) {
                    final String s = sig(c, me);
                    if (!mine && (z == ZoneType.Battlefield || z == ZoneType.Hand)) {
                        skel.add(s + (c.isCreature() ? " " + c.getNetPower() + "/" + c.getNetToughness() : "")
                                + " " + c.getCounters());
                        continue;
                    }
                    res.merge("n:" + s, 1L, Long::sum);
                    if (z == ZoneType.Battlefield) {
                        for (com.google.common.collect.Multiset.Entry<CounterType> e : c.getCounters().entrySet()) {
                            if (!e.getElement().is(CounterEnumType.M1M1)) {
                                res.merge("c:" + s + ":" + e.getElement(), (long) e.getCount(), Long::sum);
                            }
                        }
                        if (c.isCreature()) {
                            res.merge("pow:" + s, (long) c.getNetPower(), Long::sum);
                            res.merge("tou:" + s, (long) c.getNetToughness(), Long::sum);
                        }
                    }
                }
            }
        }
        java.util.Collections.sort(skel);
        return new Stamp(String.join(" ; ", skel), res);
    }

    /** B covers A: same skeleton, nothing smaller, something larger. Our library alone may shrink (a bounded loop). */
    static boolean covers(Stamp b, Stamp a) {
        if (!b.skeleton.equals(a.skeleton)) {
            return false;
        }
        final boolean[] st = {false, true};                 // {something larger, nothing smaller}
        walk(a.res, b.res, (k, av, bv) -> {
            if (k.equals("lib:me")) {
                return true;
            }
            if (bv < av) {
                st[1] = false;
                return false;
            }
            st[0] |= bv > av;
            return true;
        });
        return st[1] && st[0];
    }

    /** What one pass of the loop changes, key by key. */
    static String delta(Stamp from, Stamp to) {
        final TreeMap<String, Long> d = new TreeMap<>();
        final Set<String> keys = new HashSet<>(from.res.keySet());
        keys.addAll(to.res.keySet());
        for (String k : keys) {
            final long x = to.res.getOrDefault(k, 0L) - from.res.getOrDefault(k, 0L);
            if (x != 0) {
                d.put(k, x);
            }
        }
        final StringBuilder sb = new StringBuilder();
        d.forEach((k, v) -> sb.append(sb.length() == 0 ? "" : ", ").append(k).append(v > 0 ? " +" : " ").append(v));
        return sb.toString();
    }

    // ---------------------------------------------------------------------------------------------------- the controller

    /**
     * Seat 0's controller on a search copy: every choice Forge asks of it goes to the tape. Seat 1 is answered by
     * Forge's AI (it never acts on its own: the search passes nothing to it, and it only answers effects).
     */
    static final class LoopController extends PlayerControllerAi {
        private final boolean ours;

        LoopController(Game game, Player p, LobbyPlayer lp, boolean ours) {
            super(game, p, lp);
            this.ours = ours;
        }

        /** Targets for every targeted part of {@code sa}, one each, from the tape; false when a part has none. */
        static boolean chooseTargetsOurs(SpellAbility sa, Player me) {
            for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                if (!x.usesTargeting()) {
                    continue;
                }
                final TargetRestrictions tr = x.getTargetRestrictions();
                x.resetTargets();
                final int min = x.getMinTargets();
                final int max = x.getMaxTargets();
                if (max <= 0) {
                    continue;
                }
                final List<String> labels = new ArrayList<>();
                final List<GameEntity> cands = dedupeSorted(ExternalDecisionSupport.filterTargetCandidates(x, tr), me,
                        labels);
                if (min == 0) {
                    labels.add("(no target)");
                }
                if (labels.isEmpty() || min > 1) {
                    return false;       // several mandatory targets: outside this finder for now
                }
                final int k = choose("target", labels);
                if (k < cands.size() && !ExternalController.applyBundledTarget(x, ExternalController.targetKey(cands.get(k)))) {
                    return false;
                }
            }
            return true;
        }

        private boolean prepare(SpellAbility sa) {
            if (sa.getApi() == forge.game.ability.ApiType.Charm && !CharmEffect.makeChoices(sa)) {
                return false;
            }
            return chooseTargetsOurs(sa, getPlayer());
        }

        @Override
        public void orderAndPlaySimultaneousSa(List<SpellAbility> sas) {
            if (!ours) {
                super.orderAndPlaySimultaneousSa(sas);
                return;
            }
            for (final SpellAbility sa : sas) {
                if (sa.isTrigger() && !sa.isCopied()) {
                    if (prepare(sa)) {
                        ComputerUtil.playStack(sa, getPlayer(), getGame());
                    }
                } else if (sa.isCopied() && sa.isMayChooseNewTargets()) {
                    // a copy that may choose new targets (Dualcaster Mage's): keep them or choose again, from the
                    // tape; the rest is PlayerControllerAi's own path for a copy
                    if (sa.isSpell()) {
                        if (!sa.getHostCard().isInZone(ZoneType.Stack)) {
                            sa.setHostCard(getGame().getAction().moveToStack(sa.getHostCard(), sa));
                        } else {
                            getGame().getStackZone().add(sa.getHostCard());
                        }
                    }
                    final forge.game.spellability.TargetChoices kept = sa.getTargets();
                    if (choose("retarget " + sa.getHostCard().getName(), List.of("keep targets", "new targets")) == 1
                            && !chooseTargetsOurs(sa, getPlayer())) {
                        sa.setTargets(kept);
                    }
                    getGame().getStack().add(sa);
                } else {
                    super.orderAndPlaySimultaneousSa(List.of(sa));
                }
            }
        }

        @Override
        public boolean playTrigger(Card host, WrappedAbility wrapperAbility, boolean isMandatory) {
            if (!ours) {
                return super.playTrigger(host, wrapperAbility, isMandatory);
            }
            return prepare(wrapperAbility)
                    && ComputerUtil.playNoStack(wrapperAbility.getActivatingPlayer(), wrapperAbility, getGame(), true);
        }

        @Override
        public boolean chooseTargetsFor(SpellAbility currentAbility) {
            return ours ? chooseTargetsOurs(currentAbility, getPlayer()) : super.chooseTargetsFor(currentAbility);
        }

        @Override
        public boolean confirmTrigger(WrappedAbility wrapper) {
            if (!ours || wrapper.isMandatory()) {
                return ours || super.confirmTrigger(wrapper);
            }
            return choose("may " + wrapper.getHostCard().getName(), List.of("yes", "no")) == 0;
        }

        @Override
        public boolean confirmAction(SpellAbility sa, forge.game.player.PlayerActionConfirmMode mode, String message,
                                     List<String> options, Card cardToShow, Map<String, Object> params) {
            if (!ours) {
                return super.confirmAction(sa, mode, message, options, cardToShow, params);
            }
            return choose("confirm " + (sa == null || sa.getHostCard() == null ? "?" : sa.getHostCard().getName()),
                    List.of("yes", "no")) == 0;
        }

        @Override
        public List<AbilitySub> chooseModeForAbility(SpellAbility sa, List<AbilitySub> possible, int min, int num,
                                                     boolean allowRepeat) {
            if (!ours || num != 1 || possible.isEmpty()) {
                return super.chooseModeForAbility(sa, possible, min, num, allowRepeat);
            }
            final List<String> labels = new ArrayList<>();
            for (AbilitySub s : possible) {
                labels.add(s.getDescription());
            }
            if (min == 0) {
                labels.add("(no mode)");
            }
            final int k = choose("mode", labels);
            return k < possible.size() ? new ArrayList<>(List.of(possible.get(k))) : new ArrayList<>();
        }

        @Override
        public <T extends GameEntity> T chooseSingleEntityForEffect(forge.util.collect.FCollectionView<T> optionList,
                forge.game.player.DelayedReveal delayedReveal, SpellAbility sa, String title, boolean isOptional,
                Player targetedPlayer, Map<String, Object> params) {
            if (!ours || optionList.isEmpty()) {
                return super.chooseSingleEntityForEffect(optionList, delayedReveal, sa, title, isOptional,
                        targetedPlayer, params);
            }
            if (optionList.size() == 1 && !isOptional) {
                return optionList.get(0);
            }
            final List<String> labels = new ArrayList<>();
            final List<T> opts = dedupeSorted(new ArrayList<>(optionList), getPlayer(), labels);
            if (isOptional) {
                labels.add("(none)");
            }
            final int k = choose("entity", labels);
            return k < opts.size() ? opts.get(k) : null;
        }

        @Override
        public CardCollectionView chooseCardsForEffect(CardCollectionView sourceList, SpellAbility sa, String title,
                                                       int min, int max, boolean isOptional, Map<String, Object> params) {
            if (!ours || max != 1 || sourceList.isEmpty()) {
                return super.chooseCardsForEffect(sourceList, sa, title, min, max, isOptional, params);
            }
            final List<String> labels = new ArrayList<>();
            final List<Card> opts = dedupeSorted(new ArrayList<>(sourceList), getPlayer(), labels);
            if (min == 0 || isOptional) {
                labels.add("(none)");
            }
            final int k = choose("card", labels);
            return k < opts.size() ? new CardCollection(opts.get(k)) : new CardCollection();
        }

        /** Which permanents an effect sacrifices ("sacrifice a creature"): the tape's, as a cost's (LoopCostDecision). */
        @Override
        public CardCollectionView choosePermanentsToSacrifice(SpellAbility sa, int min, int max,
                                                              CardCollectionView validTargets, String message) {
            if (!ours || min != max) {
                return super.choosePermanentsToSacrifice(sa, min, max, validTargets, message);
            }
            final List<Card> chosen = chooseSubset("sacrifice", new ArrayList<>(validTargets), min, getPlayer());
            return chosen == null ? super.choosePermanentsToSacrifice(sa, min, max, validTargets, message)
                    : new CardCollection(chosen);
        }

        /** Which cards an effect makes us discard: the tape's. */
        @Override
        public CardCollection chooseCardsToDiscardFrom(Player p, SpellAbility sa, CardCollection validCards, int min,
                                                           int max, CardCollectionView source) {
            if (!ours || min != max || !getPlayer().equals(p)) {
                return super.chooseCardsToDiscardFrom(p, sa, validCards, min, max, source);
            }
            final List<Card> chosen = chooseSubset("discard", new ArrayList<>(validCards), min, getPlayer());
            return chosen == null ? super.chooseCardsToDiscardFrom(p, sa, validCards, min, max, source)
                    : new CardCollection(chosen);
        }

        @Override
        public boolean chooseBinary(SpellAbility sa, String question, forge.game.player.PlayerController.BinaryChoiceType kind,
                                    Boolean defaultVal) {
            if (!ours) {
                return super.chooseBinary(sa, question, kind, defaultVal);
            }
            return choose("binary " + kind, List.of(kind + ":first", kind + ":second")) == 0;
        }

        @Override
        public boolean chooseBinary(SpellAbility sa, String question, forge.game.player.PlayerController.BinaryChoiceType kind,
                                    Map<String, Object> params) {
            if (!ours) {
                return super.chooseBinary(sa, question, kind, params);
            }
            return choose("binary " + kind, List.of(kind + ":first", kind + ":second")) == 0;
        }

        /** A number: its least values and its greatest, not every value between (a loop takes one or two of them). */
        private int number(int min, int max) {
            final List<Integer> vals = new ArrayList<>();
            for (int v = min; v <= max && vals.size() < 3; v++) {
                vals.add(v);
            }
            if (!vals.contains(max)) {
                vals.add(max);
            }
            final List<String> labels = new ArrayList<>();
            for (int v : vals) {
                labels.add(String.valueOf(v));
            }
            return vals.get(choose("number", labels));
        }

        @Override
        public int chooseNumber(SpellAbility sa, String title, int min, int max) {
            return ours && max > min ? number(min, max) : super.chooseNumber(sa, title, min, max);
        }

        @Override
        public int chooseNumber(SpellAbility sa, String title, int min, int max, Map<String, Object> params) {
            return ours && max > min ? number(min, max) : super.chooseNumber(sa, title, min, max, params);
        }

        /** As RolloutController: Forge's graveyard ordering would build every unbuilt library of the copy. */
        @Override
        public CardCollectionView orderMoveToZoneList(CardCollectionView cards, ZoneType destinationZone,
                                                      SpellAbility source) {
            if (destinationZone == ZoneType.Graveyard && !cards.isEmpty()
                    && !LazyLibrary.anyCardNamed(getGame(), "Volrath's Shapeshifter")) {
                return cards;
            }
            return super.orderMoveToZoneList(cards, destinationZone, source);
        }
    }

    static void runAsLoop(Game copy, Player me, Runnable r) {
        Runnable wrapped = r;
        for (Player p : copy.getPlayers()) {
            final Runnable inner = wrapped;
            final LoopController lc = new LoopController(copy, p, p.getLobbyPlayer(), p.equals(me));
            wrapped = () -> p.runWithController(inner, lc);
        }
        wrapped.run();
    }

    // ---------------------------------------------------------------------------------------------------- actions

    /** Seat 0's actions now: spells, activated abilities and land plays, plus nonland mana abilities. */
    static List<SpellAbility> actions(Game g, Player me, List<String> labels) {
        final List<SpellAbility> all = new ArrayList<>(LegalMoves.enumerateLegalFor(g, me));
        // no land plays: the library is filler, and a Wastes drawn by a nudge is not part of any case
        all.removeIf(SpellAbility::isLandAbility);
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (c.isLand()) {
                continue;
            }
            for (SpellAbility ma : c.getManaAbilities()) {
                ma.setActivatingPlayer(me);
                if (ma.canPlay() && !deferredMana(ma) && forge.ai.ComputerUtilCost.canPayCost(ma, me, false)) {
                    all.add(ma);
                }
            }
        }
        final List<String> raw = new ArrayList<>();
        final List<SpellAbility> out = dedupeSorted(all, me, raw);
        for (int i = 0; i < out.size(); i++) {
            labels.add(kindPrefix(out.get(i)) + raw.get(i));
        }
        return out;
    }

    static String kindPrefix(SpellAbility sa) {
        return sa.isManaAbility() ? "mana " : sa.isSpell() ? "cast " : sa.isLandAbility() ? "land " : "act ";
    }


    /**
     * *** AN INERT MANA SOURCE IS WORTH AT LEAST ITS MANA. *** A mana ability whose whole cost is tapping or sacrificing
     * its own host, which makes mana and nothing else, and which nothing in the game can hear (no trigger on that host
     * tapping, making mana or leaving, no untap effect anywhere for a tap source), is never a move of its own: the
     * state with the source unused can do everything the state with its mana floating can, by activating it later. It
     * is activated only while a cost is paid (ComputerUtilMana under LoopFinder.poolOnly), the search choosing which
     * source pays. An Eldrazi Scion sacrificed ahead of time, at every point of every line, was most of a non-combo's
     * runs. Devoted Druid, Basalt Monolith and Bloom Tender with Freed from the Real all have an untap effect in the game,
     * so their mana abilities stay moves. Anything that cannot be read keeps the ability a move.
     */
    public static boolean deferredMana(SpellAbility ma) {
        if (!ma.isManaAbility() || ma.getSubAbility() != null || ma.getPayCosts() == null) {
            return false;
        }
        try {
            final Card src = ma.getHostCard();
            boolean tap = false;
            boolean sac = false;
            for (forge.game.cost.CostPart p : ma.getPayCosts().getCostParts()) {
                if (p instanceof forge.game.cost.CostTap) {
                    tap = true;
                } else if (p instanceof forge.game.cost.CostSacrifice cs && cs.payCostFromSource()) {
                    sac = true;
                } else {
                    return false;                       // a mana cost, a counter, another card: not just the source
                }
            }
            final Listeners l = listeners(src.getGame());
            if (l.manaHeard || (tap && l.untap) || (sac && l.sacHeard)) {
                return false;
            }
            if (sac) {
                for (forge.game.trigger.Trigger t : l.leaves) {
                    if (t.matchesValidParam(t.getMode() == forge.game.trigger.TriggerType.ChangesZoneAll ? "ValidCards"
                            : "ValidCard", src)) {
                        return false;
                    }
                }
            }
            return true;
        } catch (RuntimeException ex) {
            Failures.fail("LoopFinder.deferredMana", ex);
            return false;
        }
    }

    /** What in a game can hear a mana source being used: read once per game state, not once per mana ability asked. */
    private static final class Listeners {
        Game game;
        long gen;
        boolean manaHeard;                               // a trigger on tapping, making mana, or activating at all
        boolean untap;                                   // an untap effect anywhere (a tapped source can be untapped)
        boolean sacHeard;                                // a trigger on sacrifice or destruction
        final List<forge.game.trigger.Trigger> leaves = new ArrayList<>();   // zone-change triggers on leaving play
    }

    /**
     * *** KEYED ON Game.azRepGen. *** It moves at every change to a card's trigger lists and to any zone's card list
     * (RepIndex), which is everything this summary reads.
     */
    private static final ThreadLocal<Listeners> LISTENERS = new ThreadLocal<>();

    private static Listeners listeners(Game g) {
        final Listeners old = LISTENERS.get();
        if (old != null && old.game == g && old.gen == g.azRepGen) {
            return old;
        }
        final Listeners l = new Listeners();
        l.game = g;
        l.gen = g.azRepGen;
        for (Card c : g.getCardsIn(ZoneType.listValueOf("Battlefield,Hand,Graveyard,Exile,Command,Stack"))) {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                switch (t.getMode()) {
                    case Taps, TapsForMana, ManaAdded, ManaExpend, AbilityCast, SpellAbilityCast, AbilityResolves ->
                            l.manaHeard = true;
                    case ChangesZone, ChangesZoneAll -> {
                        if (leavesBattlefield(t)) {
                            l.leaves.add(t);
                        }
                    }
                    case Sacrificed, SacrificedOnce, Exploited, Destroyed -> l.sacHeard = true;
                    default -> { }
                }
                l.untap |= untaps(t.getOverridingAbility());
            }
            if (!l.untap) {
                for (SpellAbility sa : c.getSpellAbilities()) {
                    if (untaps(sa)) {
                        l.untap = true;
                        break;
                    }
                }
            }
        }
        LISTENERS.set(l);
        return l;
    }

    private static boolean untaps(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() != null && x.getApi().name().contains("Untap")) {
                return true;
            }
        }
        return false;
    }

    /** Whether inert sources pay before the floating pool (ComputerUtilMana), on the tape. */
    public static boolean sourcesFirst() {
        return choose("pay first", List.of("pool", "sources")) == 1;
    }

    /** Which inert source pays the next shard, on the tape (identical sources are one option). */
    public static SpellAbility chooseManaSource(java.util.Collection<SpellAbility> sources, Player me) {
        final List<String> labels = new ArrayList<>();
        final List<SpellAbility> opts = new ArrayList<>();
        final Set<String> seenLabels = new HashSet<>();
        // *** ONLY SOURCES THAT CAN BE USED NOW. *** Forge's list is built once per payment and keeps a source after it
        // was tapped or sacrificed; offered again, a tapped source was paid with forever (an endless payment loop)
        final List<SpellAbility> sorted = new ArrayList<>();
        for (SpellAbility s : sources) {
            s.setActivatingPlayer(me);
            if (s.getHostCard().isInPlay() && s.canPlay() && forge.ai.ComputerUtilCost.canPayCost(s, me, false)) {
                sorted.add(s);
            }
        }
        sorted.sort(java.util.Comparator.comparing(s -> lab(s, me)));
        for (SpellAbility s : sorted) {
            if (seenLabels.add(lab(s, me))) {
                labels.add(lab(s, me));
                opts.add(s);
            }
        }
        return opts.isEmpty() ? null : opts.get(opts.size() > 1 ? choose("mana source", labels) : 0);
    }

    /**
     * *** COLOURS NO COST CAN TELL APART ARE ONE CHOICE. *** Of the colours a mana ability may make, keep those some cost
     * in the game needs as a coloured shard and that this mana may legally pay (Forge's own restriction check: Beastcaller
     * Savant's "only to cast a creature spell"), plus one other colour for generic costs: the rest are interchangeable
     * and were a five-way branch at every activation. A cost that cannot be read keeps every colour.
     */
    static List<String> usefulColours(SpellAbility mana, Player me, List<String> cols) {
        if (cols == null || cols.size() <= 1) {
            return cols;
        }
        final forge.game.spellability.AbilityManaPart mp = mana.getManaPart();
        final Set<String> need = new HashSet<>();
        try {
            for (Card c : me.getGame().getCardsIn(ZoneType.listValueOf("Battlefield,Hand,Graveyard,Exile,Command"))) {
                for (SpellAbility sa : c.getSpellAbilities()) {
                    if (sa == mana || sa.getPayCosts() == null || !mp.meetsManaRestrictions(sa)) {
                        continue;
                    }
                    for (forge.card.mana.ManaCostShard sh : sa.getPayCosts().getTotalMana()) {
                        for (String col : cols) {
                            final byte b = MagicColor.fromName(col);
                            if (sh != forge.card.mana.ManaCostShard.GENERIC && sh.isColor(b)) {
                                need.add(col);
                            }
                        }
                    }
                }
            }
        } catch (RuntimeException ex) {
            Failures.fail("LoopFinder.usefulColours", ex);
            return cols;
        }
        final List<String> out = new ArrayList<>();
        boolean other = false;
        for (String col : cols) {
            if (need.contains(col)) {
                out.add(col);
            } else if (!other) {
                out.add(col);                            // one representative for generic mana
                other = true;
            }
        }
        return out;
    }

    static boolean execute(Game g, Player me, SpellAbility sa) {
        sa.setActivatingPlayer(me);
        if (sa.isManaAbility()) {
            for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                if (x.getManaPart() == null) {
                    continue;
                }
                final List<String> cols = usefulColours(x, me, x.getManaPart().isAnyMana() ? List.of("W", "U", "B", "R", "G")
                        : x.getManaPart().isComboMana() ? List.of(x.getManaPart().getComboColors(x).split(" ")) : null);
                if (cols != null && cols.size() > 1) {
                    x.getManaPart().setExpressChoice(cols.get(choose("colour", cols)));
                }
            }
            final CostPayment pay = new CostPayment(sa.getPayCosts(), sa);
            if (!pay.payComputerCosts(CostSolver.forPayment(me, sa, false, true))) {
                return false;
            }
            g.getStack().addAndUnfreeze(sa);
            return true;
        }
        if (sa.isLandAbility()) {
            if (!sa.canPlay()) {
                return false;
            }
            sa.resolve();
            return true;
        }
        if (sa.costHasManaX()) {
            sa.setXManaCostPaid(choose("X", List.of("0", "1", "2", "3")));
        }
        final boolean[] targeted = {true};
        final boolean cast = ComputerUtil.handlePlayingSpellAbility(me, sa,
                () -> targeted[0] = LoopController.chooseTargetsOurs(sa, me));
        return cast && targeted[0];
    }

    /**
     * Seat 0's responses while the stack is not empty: its instant-speed actions, less mana abilities (floating mana
     * now or after the item resolves is the same mana, and offering it would branch every resolution).
     */
    static List<SpellAbility> responses(Game g, Player me, List<String> labels) {
        // no card of ours that can touch the stack, no response: checked before the full legality enumeration, which
        // ran at every resolution of every run only to be filtered down to nothing
        boolean any = false;
        for (Card c : me.getCardsIn(ZoneType.listValueOf("Battlefield,Hand,Graveyard,Exile,Command"))) {
            if (touchesStack(c)) {
                any = true;
                break;
            }
        }
        if (!any) {
            return List.of();
        }
        final List<String> all = new ArrayList<>();
        final List<SpellAbility> acts = actions(g, me, all);
        final List<SpellAbility> out = new ArrayList<>();
        for (int i = 0; i < acts.size(); i++) {
            if (!acts.get(i).isManaAbility() && !acts.get(i).isLandAbility() && touchesStack(acts.get(i).getHostCard())) {
                out.add(acts.get(i));
                labels.add(all.get(i));
            }
        }
        return out;
    }

    /** Cards (by name) with an ability or trigger that can act on an object on the stack. */
    private static final Map<String, Boolean> STACK_CARDS = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * *** A RESPONSE IS OFFERED ONLY FROM A CARD THAT CAN TOUCH THE STACK. *** Read from Forge's own parse of the card:
     * an ability or trigger (sub-abilities included) that copies, counters, retargets or takes control of a spell or
     * ability, or that targets in the stack zone (Dualcaster Mage's enters trigger, which targets an instant or sorcery
     * spell). Responding with anything else does what letting the item resolve and acting afterwards does, and offering
     * it branched every resolution of every case.
     */
    static boolean touchesStack(Card c) {
        return c != null && STACK_CARDS.computeIfAbsent(c.getName(), k -> {
            for (SpellAbility sa : c.getAllSpellAbilities()) {
                if (stackAbility(sa)) {
                    return true;
                }
            }
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                if (stackAbility(t.ensureAbility())) {
                    return true;
                }
            }
            return false;
        });
    }

    private static boolean stackAbility(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final forge.game.ability.ApiType api = x.getApi();
            if (api == forge.game.ability.ApiType.CopySpellAbility || api == forge.game.ability.ApiType.Counter
                    || api == forge.game.ability.ApiType.ChangeTargets
                    || api == forge.game.ability.ApiType.ControlSpell) {
                return true;
            }
            if (x.usesTargeting() && x.getTargetRestrictions().getZone() != null
                    && x.getTargetRestrictions().getZone().contains(ZoneType.Stack)) {
                return true;
            }
        }
        return false;
    }

    /** X is budgeted at this much when the pool is sized from the cards' costs (Walking Ballista needs two counters). */
    static final int X_BUDGET = 2;

    /** One mana symbol per pip of a cost: its colour, or C for generic and colourless; X counted at X_BUDGET. */
    static void manaFor(forge.card.mana.ManaCost cost, List<String> out) {
        if (cost == null) {
            return;
        }
        for (forge.card.mana.ManaCostShard s : cost) {
            if (s == forge.card.mana.ManaCostShard.X) {
                continue;
            }
            out.add(s.isWhite() ? "W" : s.isBlue() ? "U" : s.isBlack() ? "B" : s.isRed() ? "R" : s.isGreen() ? "G" : "C");
        }
        for (int i = 0; i < cost.getGenericCost() + cost.countX() * X_BUDGET; i++) {
            out.add("C");
        }
    }

    /**
     * *** THE FLOATING POOL IS WHAT THE CASE COSTS TO SET UP, NOT A RESERVOIR. *** Enough to cast every card in seat 0's
     * hand (the nudges included), plus one activation of each card's most expensive non-mana ability, plus one spare,
     * in the colours those costs name. A loop must then pay for itself, a pump runs out within a pass or two, and the
     * search is not handed thousands of affordable orderings of the same few actions.
     */
    static String poolFor(Player me) {
        final List<String> mana = new ArrayList<>();
        final List<Card> mine = new ArrayList<>(me.getCardsIn(ZoneType.Hand));
        for (Card c : mine) {
            manaFor(c.getManaCost(), mana);
        }
        mine.addAll(me.getCardsIn(ZoneType.Battlefield));
        for (Card c : mine) {
            forge.card.mana.ManaCost best = null;
            for (SpellAbility sa : c.getAllSpellAbilities()) {
                if (sa.isSpell() || sa.isManaAbility() || sa.getPayCosts() == null) {
                    continue;
                }
                final forge.card.mana.ManaCost m = sa.getPayCosts().getTotalMana();
                if (m != null && (best == null || m.getCMC() + m.countX() * X_BUDGET
                        > best.getCMC() + best.countX() * X_BUDGET)) {
                    best = m;
                }
            }
            manaFor(best, mana);
        }
        mana.add("C");
        return String.join(" ", mana);
    }

    /** Empties seat 0's pool and fills it with {@code def}, as Forge's own game-state loader does. */
    static void setPool(Game g, Player p, String def) {
        p.getManaPool().clearPool(false);
        if (def.isBlank()) {
            return;
        }
        final Card dummy = new Card(-777777, g);
        dummy.setOwner(p);
        final Map<String, String> produced = new HashMap<>();
        produced.put("Produced", def);
        final forge.game.spellability.AbilityManaPart ab = new forge.game.spellability.AbilityManaPart(dummy, produced);
        // *** DIRECTLY, NOT THROUGH GameAction.invoke. *** Forge's loader wraps this in invoke, which hands the work to
        // Forge's own game thread when the caller is not one -- and our case threads are not -- so the mana landed
        // asynchronously: under eight parallel cases a search sometimes started with an empty pool and reported NONE.
        ab.produceMana(null);
        if (p.getManaPool().totalMana() != def.split(" ").length) {
            throw new IllegalStateException("pool not set: wanted " + def + ", have " + p.getManaPool().totalMana());
        }
    }

    /** A stack item as the stamp sees it: who controls it, its source, what it does and what it targets. */
    static String stackItem(SpellAbility sa, Player me) {
        if (sa == null) {
            return "?";
        }
        final StringBuilder sb = new StringBuilder();
        sb.append(me.equals(sa.getActivatingPlayer()) ? "me:" : "op:")
                .append(sa.getHostCard() == null ? "?" : sa.getHostCard().getName())
                .append(sa.isCopied() ? " (copy)" : "")
                .append(sa.isSpell() ? " spell" : sa.isTrigger() ? " trigger" : " ability")
                .append(" ").append(sa.getApi());
        // the X it was cast with: a Walking Ballista for 3 on the stack is not a Walking Ballista for 0 with more mana,
        // and dominance pruning would otherwise take it for one
        final Integer xPaid = sa.getXManaCostPaid();
        if (xPaid != null && xPaid != 0) {
            sb.append(" X=").append(xPaid);
        }
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            for (forge.game.GameObject t : x.getTargets()) {
                sb.append(" @").append(t instanceof Card c ? c.getName() + (c.isToken() ? "|tok" : "")
                        : t instanceof Player p ? lab(p, me) : t instanceof SpellAbility ts ? "spell "
                        + (ts.getHostCard() == null ? "?" : ts.getHostCard().getName())   // a name: an id differs per copy
                        : String.valueOf(t));
            }
        }
        return sb.toString();
    }

    // ---------------------------------------------------------------------------------------------------- the search

    static final class Run {
        final List<Stamp> stamps = new ArrayList<>();
        final List<Integer> tapeAt = new ArrayList<>();      // tape position at each action boundary
        final List<String> acts = new ArrayList<>();
        Tape tape;
        int loopFrom = -1;
        int loopTo = -1;
        boolean pruned;
        boolean cycle;
        boolean pump;
        boolean depthCut;
        String why;                                     // looptree trace: why a pruned run stopped
        int startPos;                                   // looptree trace: tape position its snapshot (if any) froze
        boolean gameOver;
        boolean mandatory;
        String error;
    }

    private final Game live;
    private final Player liveMe;
    /** The tape prefix that reached a state with the fewest actions, and how many it used. */
    private record Seen(String prefix, int actions) { }

    private final Map<String, Seen> seen = new HashMap<>();   // exact stamp -> its shortest known path

    /**
     * A frozen copy of a run's game at an empty-stack point, with everything the run had recorded up to it. Never
     * advanced itself: a run that starts from it advances a copy of it.
     */
    static final class Snap {
        final Game game;
        final Player me;
        final int pos;
        final List<int[]> taken;
        final List<String> labels;
        final List<String> kinds;
        final List<Stamp> stamps;
        final List<Integer> tapeAt;
        final List<String> acts;
        final Map<String, List<Integer>> bySkel;
        final int actions;

        Snap(Game game, Player me, Tape t, Run r, Map<String, List<Integer>> bySkel, int actions) {
            this.game = game;
            this.me = me;
            this.pos = t.pos;
            this.taken = new ArrayList<>(t.taken);
            this.labels = new ArrayList<>(t.labels);
            this.kinds = new ArrayList<>(t.kinds);
            this.stamps = new ArrayList<>(r.stamps);
            this.tapeAt = new ArrayList<>(r.tapeAt);
            this.acts = new ArrayList<>(r.acts);
            this.bySkel = new HashMap<>();
            bySkel.forEach((k, v) -> this.bySkel.put(k, new ArrayList<>(v)));
            this.actions = actions;
        }
    }

    /** Snapshots by the tape prefix that reached them; the least recently used is dropped past SNAP_CAP. */
    private final LinkedHashMap<String, Snap> snaps = new LinkedHashMap<>(64, 0.75f, true) {
        @Override
        protected boolean removeEldestEntry(Map.Entry<String, Snap> e) {
            return size() > SNAP_CAP;
        }
    };

    /**
     * *** A COVERING THAT FAILED ITS REPETITION DOES NOT STOP A RUN AGAIN. *** A run stops at the first covering on its
     * path, and nothing past that point is ever explored on it; if that covering does not repeat, the real loop one
     * pass later is unreachable. Mikaeus and Triskelion: Triskelion enters with three counters and comes back through
     * undying with four, which "covers" the three -- not repeatable -- and every path to the loop from four counters
     * runs through it. A failed pair (ancestor state, state) is remembered, and the run is searched again past it.
     */
    private final Set<String> failed = new HashSet<>();

    static String pairKey(Stamp a, Stamp b) {
        return a.exact() + "\u0000" + b.exact();
    }

    /** Tape prefixes whose snapshot could not be copied: never snapshotted again in this search. */
    private final Set<String> unsnappable = new HashSet<>();

    static final java.util.concurrent.atomic.AtomicLong SNAP_FALLBACKS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SNAPS_TAKEN = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLongArray RUNS_AT_DEPTH = new java.util.concurrent.atomic.AtomicLongArray(16);
    static final java.util.concurrent.atomic.AtomicLong SNAP_STARTS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong ROOT_STARTS = new java.util.concurrent.atomic.AtomicLong();
    /** Snapshots that ever started a run (by identity), for the "taken but never used" count. */
    static final Set<Object> SNAPS_USED = java.util.Collections.newSetFromMap(new java.util.concurrent.ConcurrentHashMap<>());

    /** The tape prefix a snapshot was filed under. */
    private static String prefixOf(Snap s) {
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.pos; i++) {
            sb.append(s.taken.get(i)[0]).append(',');
        }
        return sb.toString();
    }

    /**
     * The snapshot at the longest prefix of {@code script} that has one, or null -- *** STRICTLY SHORTER THAN THE SCRIPT.
     * *** Every step a run skips by starting from a snapshot must be a replay of its parent's path (recorded by the
     * parent in this depth's pruning tables). A snapshot at the script's full length would also skip the new steps
     * between the run's last scripted choice and that point, which a replay records; snapshots outlive a depth while
     * the tables do not, so the two then pruned differently.
     */
    private Snap deepestSnap(List<Choice> script) {
        if (snaps.isEmpty()) {
            return null;
        }
        final String[] keys = new String[script.size() + 1];
        final StringBuilder sb = new StringBuilder();
        keys[0] = "";
        for (int i = 0; i < script.size(); i++) {
            sb.append(script.get(i).idx).append(',');
            keys[i + 1] = sb.toString();
        }
        for (int p = script.size() - 1; p >= 1; p--) {
            final Snap s = snaps.get(keys[p]);
            if (s != null) {
                return s;
            }
        }
        return null;
    }

    /** A state the search has reached: its resources, the actions it had used, and the tape that reached it. */
    private record Reached(TreeMap<String, Long> res, int actions, String prefix) { }

    private final Map<String, List<Reached>> reached = new HashMap<>();   // skeleton -> states reached with it

    /**
     * *** DOMINANCE: NO LARGER THAN A STATE ALREADY REACHED, WITH AT LEAST AS MANY ACTIONS LEFT, IS NOTHING NEW. ***
     * Under the same monotonicity the covering test assumes (more never disables an action), every line from s is open
     * from such a state too, with more to spend, and that state's subtree is searched (or is being searched, when it is
     * an ancestor of s). This is what removes the near-duplicates exact matching cannot: Sword of the Meek moved from
     * one Thopter to another for {2} is the same board with less mana. The state is recorded either way.
     */
    private boolean dominated(Stamp s, int actions, String prefix) {
        // filed by skeleton AND board composition: a state is compared only with states of the very same cards, which
        // keeps each list short (a state with an extra token is never found to dominate; that pruning is given up)
        final List<Reached> same = reached.computeIfAbsent(s.skeleton + "#" + s.board, k -> new ArrayList<>());
        for (Reached t : same) {
            if (t.actions <= actions && !t.prefix.equals(prefix) && lessOrEqual(s.res, t.res)) {
                return true;
            }
        }
        // *** KEEP ONLY THE MAXIMAL STATES. *** A state that s dominates (with no more actions left than s) can never
        // be the only witness for a later prune, so it is dropped: the bucket stays an antichain instead of every
        // state ever reached, which the profile showed as most of a case's time. The cap trades a little pruning for
        // a bounded scan.
        same.removeIf(t -> t.actions >= actions && lessOrEqual(t.res, s.res));
        if (same.size() >= DOMINANCE_CAP) {
            same.remove(0);
        }
        same.add(new Reached(s.res, actions, prefix));
        return false;
    }

    static final int DOMINANCE_CAP = 64;

    /** a <= b in every resource (our library too: fewer cards left is less). */
    static boolean lessOrEqual(TreeMap<String, Long> a, TreeMap<String, Long> b) {
        final boolean[] ok = {true};
        walk(a, b, (k, av, bv) -> {
            if (av > bv) {
                ok[0] = false;
                return false;
            }
            return true;
        });
        return ok[0];
    }

    /**
     * What a pass can SPEND: floating mana, our life, counters on a card, our library. Everything else (a card's place,
     * whether it is tapped, how many of it there are) is the board's shape, which a pump must leave no smaller.
     */
    static boolean spendable(String key) {
        return key.startsWith("mana:") || key.equals("life:me") || key.startsWith("c:") || key.equals("lib:me");
    }

    /**
     * b PUMPS from a: same skeleton, b would cover a if the spendable resources were ignored (something else grew, nothing
     * else shrank), and a spendable resource shrank. Casting a card is not one: the card leaving the hand is no spend.
     */
    static boolean pumps(Stamp b, Stamp a) {
        if (!b.skeleton.equals(a.skeleton)) {
            return false;
        }
        final boolean[] st = {false, false, true};          // {grew, spent, nothing else shrank}
        walk(a.res, b.res, (k, av, bv) -> {
            final long d = bv - av;
            if (spendable(k)) {
                st[1] |= d < 0 && !k.equals("lib:me");
            } else if (d < 0) {
                st[2] = false;
                return false;
            } else {
                st[0] |= d > 0;
            }
            return true;
        });
        return st[0] && st[1] && st[2];
    }

    /** When this search stops and reports UNKNOWN for whatever it has not finished (epoch milliseconds). */
    private final long deadline;

    LoopFinder(Game live, Player liveMe, long deadline) {
        this.live = live;
        this.liveMe = liveMe;
        this.deadline = deadline;
    }

    /**
     * One run: a fresh exact copy, the tape's choices, then the first option at every new choice point.
     *
     * <p>A run is a sequence of STEPS, and the state is stamped after every one. With the stack empty a step is one
     * of seat 0's actions (at most {@code maxActions} of them); with something on the stack it is a choice between
     * resolving the top item (option 0, so an unexplored tape lets everything resolve) and RESPONDING with an
     * instant-speed action (at most RESPONSES per stretch of non-empty stack): Dualcaster Mage flashed in over
     * Twinflame. The stack's contents are part of the stamp's skeleton, so a loop that never empties the stack (a
     * mandatory trigger loop, a spell copied over and over above the original) is a covering like any other.
     * {@code maxSteps} bounds the whole run (the verifier's repetitions are counted in steps).
     */
    Run run(Tape tape, int maxActions, int maxSteps, boolean explore, boolean stopAtCover) {
        final Run r = new Run();
        r.tape = tape;
        final java.util.Random prior = forge.util.MyRandom.getRandom();
        forge.util.MyRandom.setRandom(forge.util.MyRandom.seeded(SEED));
        TAPE.set(tape);
        final long[] ph = PHASES.get();
        try {
            long tq = System.nanoTime();
            // start from the deepest snapshot on this tape's path when there is one, else from the board
            // snapshots are read-only, so a verification (explore off) may start from one too: it replays its loop's
            // prefix by index, which is exactly what a snapshot along it froze
            Snap start0 = deepestSnap(tape.script);
            Game copy0;
            Player me0;
            try {
                final Game src = start0 != null ? start0.game : live;
                final GameCopier copier = new GameCopier(src);
                copy0 = copier.makeCopy();
                me0 = (Player) copier.find(start0 != null ? start0.me : liveMe);
            } catch (RuntimeException ex) {
                if (start0 == null) {
                    throw ex;
                }
                Failures.fail("LoopFinder.snapshotReplay", ex);
                // *** A COPY OF A COPY CAN FAIL WHERE A COPY OF THE BOARD DOES NOT (Forge threw on some token states).
                // *** The run replays from the board instead, and that snapshot is dropped and never taken again
                SNAP_FALLBACKS.incrementAndGet();
                snaps.values().remove(start0);
                unsnappable.add(prefixOf(start0));
                start0 = null;
                final GameCopier copier = new GameCopier(live);
                copy0 = copier.makeCopy();
                me0 = (Player) copier.find(liveMe);
            }
            final Snap start = start0;
            r.startPos = start != null ? start.pos : 0;
            (start != null ? SNAP_STARTS : ROOT_STARTS).incrementAndGet();
            if (start != null) {
                SNAPS_USED.add(start);
            }
            final Game copy = copy0;
            final Player me = me0;
            // a copy is copied again for a snapshot, and only this flag makes GameCopier take the snapshot path for it
            copy.EXPERIMENTAL_RESTORE_SNAPSHOT = true;
            ph[0] += System.nanoTime() - tq;
            final Map<String, List<Integer>> bySkel = new HashMap<>();   // skeleton -> its steps on this path
            if (start != null) {
                tape.restore(start);
                r.stamps.addAll(start.stamps);
                r.tapeAt.addAll(start.tapeAt);
                r.acts.addAll(start.acts);
                start.bySkel.forEach((k, v) -> bySkel.put(k, new ArrayList<>(v)));
            } else {
                r.stamps.add(stamp(copy, me));
                r.tapeAt.add(0);
                bySkel.computeIfAbsent(r.stamps.get(0).skeleton, k -> new ArrayList<>()).add(0);
            }
            final int actions0 = start != null ? start.actions : 0;
            runAsLoop(copy, me, () -> {
                final Set<Card> affected = new HashSet<>();
                int actionsTaken = actions0;
                int sinceEmpty = 0;
                int responses = 0;
                for (int step = 0; step < maxSteps; step++) {
                    GameSession.haltCheck();
                    ph[8]++;
                    if (tape.pos < tape.script.size()) {
                        ph[9]++;                         // a step the tape replays: the parent run did it already
                    }
                    if (copy.isGameOver()) {
                        r.gameOver = true;
                        return;
                    }
                    final String did;
                    if (copy.getStack().isEmpty()) {
                        sinceEmpty = 0;
                        responses = 0;
                        // *** A NUDGE IS A RUN'S LAST ACTION. *** It starts a trigger chain (a first life gain for
                        // Sanguine Bond and Exquisite Blood, a first instant for Niv-Mizzet, Parun), which plays out as
                        // the stack resolves; nothing is chosen after it. Searching on past it re-explored the whole
                        // tree once per nudge, which is most of what a non-combo's nudge pass cost
                        if (nudgeCast(me)) {
                            return;
                        }
                        if (actionsTaken >= maxActions) {
                            r.depthCut = true;           // a deeper search could go on from here
                            return;
                        }
                        // *** RANDOMNESS IS A FUNCTION OF THE PATH, RESEEDED AT EVERY EMPTY-STACK POINT. *** What
                        // follows (Forge's AI breaking a tie, paying a cost) must not depend on how the run got
                        // here, or a run started from this point's snapshot would play differently from one that
                        // replayed its way here
                        final String key = tape.prefixKey(tape.pos);
                        forge.util.MyRandom.setRandom(forge.util.MyRandom.seeded(SEED * 1_000_003L + key.hashCode()));
                        final List<String> labels = new ArrayList<>();
                        long t = System.nanoTime();
                        final List<SpellAbility> acts = actions(copy, me, labels);
                        ph[1] += System.nanoTime() - t;
                        if (acts.isEmpty()) {
                            return;
                        }
                        // *** A SNAPSHOT ONLY WHERE THE SEARCH BRANCHES. *** Most snapshots were never started from (a
                        // copy each); one where this action choice has alternatives is what those alternatives start
                        // from. A branch further on, past a point with one action, replays a little from an earlier one.
                        // Listing the actions first is a pure query, so the state frozen is the same either way.
                        if (explore && acts.size() > 1 && !snaps.containsKey(key) && !unsnappable.contains(key)) {
                            final long ts = System.nanoTime();
                            final GameCopier sc = new GameCopier(copy);
                            final Game frozen = sc.makeCopy();
                            frozen.EXPERIMENTAL_RESTORE_SNAPSHOT = true;
                            final Player frozenMe = (Player) sc.find(me);
                            snaps.put(key, new Snap(frozen, frozenMe, tape, r, bySkel, actionsTaken));
                            SNAPS_TAKEN.incrementAndGet();
                            if (SNAP_CHECK) {
                                // what a child run would start from: a copy of the snapshot, stamped like the state it froze
                                final GameCopier pc = new GameCopier(frozen);
                                final Game probe = pc.makeCopy();
                                final Stamp want = stamp(copy, me);
                                final Stamp got = stamp(probe, (Player) pc.find(frozenMe));
                                if (!want.exact().equals(got.exact())) {
                                    SNAP_MISMATCH.incrementAndGet();
                                    if (SNAP_MISMATCH.get() <= 10) {
                                        System.out.println("SNAPCHECK mismatch at " + key + ": skeleton "
                                                + (want.skeleton().equals(got.skeleton()) ? "same" : want.skeleton() + " VS "
                                                + got.skeleton()) + " | resources: " + delta(want, got));
                                    }
                                }
                            }
                            ph[0] += System.nanoTime() - ts;
                        }
                        final int k = tape.choose("action", labels);
                        if (TRACE) {
                            System.out.println("    action " + labels.get(k));
                        }
                        t = System.nanoTime();
                        final boolean ok = execute(copy, me, acts.get(k));
                        ph[2] += System.nanoTime() - t;
                        if (!ok) {
                            tape.invalid = "action failed: " + labels.get(k);
                            return;
                        }
                        actionsTaken++;
                        did = labels.get(k);
                    } else {
                        if (++sinceEmpty > RES_CAP) {
                            r.mandatory = true;          // no covering within the cap: report it as it stands
                            return;
                        }
                        final List<String> labels = new ArrayList<>();
                        labels.add("resolve");
                        List<SpellAbility> resp = List.of();
                        if (responses < RESPONSES) {
                            final List<String> rl = new ArrayList<>();
                            final long t = System.nanoTime();
                            resp = responses(copy, me, rl);
                            ph[1] += System.nanoTime() - t;
                            labels.addAll(rl);
                        }
                        final int k = labels.size() > 1 ? tape.choose("respond", labels) : 0;
                        if (k == 0) {
                            final String top = stackItem(copy.getStack().peekAbility(), me);
                            final long t = System.nanoTime();
                            copy.getStack().resolveStack();
                            ph[3] += System.nanoTime() - t;
                            did = "resolve " + top;
                        } else {
                            if (TRACE) {
                                System.out.println("    respond " + labels.get(k));
                            }
                            if (!execute(copy, me, resp.get(k - 1))) {
                                tape.invalid = "response failed: " + labels.get(k);
                                return;
                            }
                            responses++;
                            did = "respond " + labels.get(k);
                        }
                    }
                    long t = System.nanoTime();
                    copy.getAction().checkStateEffects(false, affected);
                    copy.getStack().addAllTriggeredAbilitiesToStack();
                    ph[4] += System.nanoTime() - t;
                    t = System.nanoTime();
                    final Stamp s = stamp(copy, me);
                    ph[5] += System.nanoTime() - t;
                    t = System.nanoTime();
                    r.stamps.add(s);
                    r.tapeAt.add(tape.pos);
                    r.acts.add(did);
                    if (copy.isGameOver()) {
                        r.gameOver = true;
                        return;
                    }
                    final int j = r.stamps.size() - 1;
                    // only states with this skeleton can repeat, cover or pump to it: a trigger chain thousands of
                    // steps long compares each step with a handful, not with every step before it
                    final List<Integer> sameSkel = bySkel.computeIfAbsent(s.skeleton, k -> new ArrayList<>());
                    final List<Integer> earlier = new ArrayList<>(sameSkel);
                    sameSkel.add(j);
                    // *** ONLY NEW TERRITORY IS CHECKED OR RECORDED. *** A step still inside the replayed prefix (the
                    // tape has scripted choices left) is a state the parent run reached, checked and recorded against
                    // the same ancestors; re-recording it would make a replay and a snapshot start prune differently
                    final boolean fresh = tape.pos >= tape.script.size();
                    for (int i : earlier) {
                        if (!stopAtCover || !fresh) {
                            break;
                        }
                        // an EXACT repeat of an ancestor is a cycle (Wispweaver Angel and Felidar Guardian blinking each
                        // other: unbounded enters-the-battlefield triggers, nothing larger); checked here, before the
                        // transposition prune below, which would otherwise take the repeat for an already-seen state
                        final boolean same = s.exact().equals(r.stamps.get(i).exact());
                        if ((same || covers(s, r.stamps.get(i))) && !failed.contains(pairKey(r.stamps.get(i), s))) {
                            r.loopFrom = i;
                            r.loopTo = j;
                            r.cycle = same;
                            return;
                        }
                    }
                    // *** A PUMP: A LOOP THAT PAYS. *** It would cover an ancestor but for what it spends (Thopter Foundry
                    // and Sword of the Meek: a Thopter and a life for each mana). It repeats only while what it spends
                    // lasts, so it is bounded; it is reported and not extended
                    for (int i : earlier) {
                        if (stopAtCover && fresh && pumps(s, r.stamps.get(i)) && !failed.contains(pairKey(r.stamps.get(i), s))) {
                            r.loopFrom = i;
                            r.loopTo = j;
                            r.pump = true;
                            return;
                        }
                    }
                    ph[6] += System.nanoTime() - t;
                    t = System.nanoTime();
                    if (explore && fresh) {
                        final String prefix = tape.prefixKey(tape.pos);
                        // *** A TRANSPOSITION ONLY WHEN THE OTHER PATH USED NO MORE ACTIONS. *** The same state reached
                        // with fewer actions has more left to do: it replaces the record and is searched, instead of
                        // being pruned in favour of a longer path that got there first
                        final Seen prev = seen.get(s.exact());
                        if (prev != null && !prev.prefix().equals(prefix) && prev.actions() <= actionsTaken) {
                            r.pruned = true;            // reached before by another order of the same choices
                            r.why = "transposition";
                            return;
                        }
                        if (prev == null || prev.actions() > actionsTaken) {
                            seen.put(s.exact(), new Seen(prefix, actionsTaken));
                        }
                        final boolean dom = dominated(s, actionsTaken, prefix);
                        ph[7] += System.nanoTime() - t;
                        if (dom) {
                            r.pruned = true;            // no larger than a state already reached with as much left to do
                            r.why = "dominated";
                            return;
                        }
                    }
                }
            });
        } catch (Abort e) {
            // tape.invalid says why
        } catch (GameSession.Halted e) {
            throw e;                                     // the case timed out: stop the whole search
        } catch (RuntimeException e) {
            Failures.fail("LoopFinder.run", e);
            r.error = e.getClass().getSimpleName() + ": " + e.getMessage();
        } finally {
            TAPE.remove();
            forge.util.MyRandom.setRandom(prior);
        }
        return r;
    }

    /** {@code lead}: the steps from the board to the loop's first state (what set it up, a nudge included). */
    record Verdict(String kind, String loop, String delta, boolean bounded, boolean verified, int runs, String note,
                   String lead) {
        Verdict(String kind, String loop, String delta, boolean bounded, boolean verified, int runs, String note) {
            this(kind, loop, delta, bounded, verified, runs, note, "");
        }
    }

    /** Replays run r's loop REPEATS more times by label; true when every repetition covers the one before it. */
    boolean verify(Run r) {
        final long t = System.nanoTime();
        try {
            return verifyInner(r);
        } finally {
            final long[] ph = PHASES.get();
            ph[10] += System.nanoTime() - t;
            ph[11]++;
        }
    }

    private boolean verifyInner(Run r) {
        if (!r.pump && REPEATS == 0) {
            return true;                                 // no confirming pass: the covering is the finding
        }
        final int start = r.tapeAt.get(r.loopFrom);
        final int end = r.tapeAt.get(r.loopTo);
        final List<Choice> script = new ArrayList<>();
        for (int i = 0; i < end; i++) {
            script.add(new Choice(r.tape.taken.get(i)[0], r.tape.labels.get(i), false));
        }
        // a pump spends something every pass and runs out by definition (the pool is sized to the case): one more pass
        // in the same shape is the proof it repeats; a loop or cycle must survive REPEATS more
        final int reps = r.pump ? 1 : REPEATS;
        for (int rep = 0; rep < reps; rep++) {
            for (int i = start; i < end; i++) {
                script.add(new Choice(-1, r.tape.labels.get(i), true));
            }
        }
        final int segActs = r.loopTo - r.loopFrom;
        final Run v = run(new Tape(script), Integer.MAX_VALUE, r.loopTo + reps * segActs, false, false);
        if (v.tape.invalid != null || v.error != null || v.mandatory) {
            if (TRACE) {
                System.out.println("    verify failed: " + (v.tape.invalid != null ? v.tape.invalid
                        : v.error != null ? v.error : "a mandatory loop"));
            }
            return false;
        }
        // each repetition must cover the one before it; a repetition that ends the game (the opponent dead) is the
        // loop's point, so the check stops there
        for (int k = 1; k <= reps; k++) {
            final int at = r.loopTo + k * segActs;
            if (at >= v.stamps.size()) {
                return v.gameOver && v.stamps.get(v.stamps.size() - 1).skeleton.contains("op lost true");
            }
            final Stamp now = v.stamps.get(at);
            final Stamp before = v.stamps.get(at - segActs);
            final boolean held = r.cycle ? now.exact().equals(before.exact())
                    : r.pump ? pumps(now, before)
                    : covers(now, before);
            if (!held) {
                if (TRACE) {
                    System.out.println("    verify failed: repetition " + k + " does not cover the one before: "
                            + delta(v.stamps.get(at - segActs), v.stamps.get(at)));
                }
                return false;
            }
        }
        return true;
    }

    /**
     * *** A CYCLE COUNTS ONLY IF EACH PASS RESOLVES A TRIGGERED ABILITY. *** A cycle grows nothing, so what it is worth
     * is the events it repeats: Wispweaver Angel and Felidar Guardian fire enters-the-battlefield triggers without end,
     * which a payoff turns into a win. A pass made only of activations and their resolution (Wandering Fumarole
     * switching its power and toughness back, Basalt Monolith untapping for the mana it made) fires nothing and nets
     * nothing, so it is not a find. Read from the segment's own step labels (stackItem writes " trigger ").
     */
    static boolean eventful(Run r) {
        for (String step : r.acts.subList(r.loopFrom, r.loopTo)) {
            if (step.startsWith("resolve ") && step.contains(" trigger ")) {
                return true;
            }
        }
        return false;
    }

    /** What a pump's pass costs: the resources that shrank. */
    static String spent(Stamp a, Stamp b) {
        final List<String> out = new ArrayList<>();
        for (String k : new java.util.TreeSet<>(a.res.keySet())) {
            final long d = b.res.getOrDefault(k, 0L) - a.res.get(k);
            if (d < 0 && !k.equals("lib:me")) {
                out.add(k + " " + d);
            }
        }
        return String.join(", ", out);
    }

    static boolean opponentLost(Run r) {
        return !r.stamps.isEmpty() && r.stamps.get(r.stamps.size() - 1).skeleton.contains("op lost true");
    }

    /**
     * *** SHALLOW FIRST. *** Every line of one action is searched, then every line of two, and so on to DEPTH: the loops
     * known are short (one to three actions), so they are found in a handful of runs instead of after a dive down the
     * first branch to the full depth. *** A DEEPER PASS CONTINUES THE LAST ONE; IT DOES NOT START OVER. *** Only the
     * runs the previous pass cut at its action limit (its frontier) are taken further, and the pruning tables carry
     * across passes: both compare the actions USED to reach a state, which a higher limit raises for every state alike,
     * so what one pass pruned stays pruned. Restarting from the board each pass re-derived the same tree and the same
     * prunes every time. It stops early when no run of a pass was cut by the limit (the tree is exhausted), and it never
     * reports NONE for a search the deadline or the run budget cut short: that is UNKNOWN.
     */
    Verdict search() {
        int runs = 0;
        int errors = 0;
        String firstError = null;
        String unverified = null;
        Verdict cycle = null;
        int pumps = 0;
        boolean exhausted = false;
        boolean cutShort = false;
        int depthDone = 0;
        List<List<Choice>> frontier = List.of(List.of());   // the first pass starts from the board
        for (int di = 0; di < DEPTHS.length && !exhausted && !cutShort; di++) {
            final int d = DEPTHS[di];
            PHASES.get()[12] = Math.max(PHASES.get()[12], d);
            final Deque<List<Choice>> work = new ArrayDeque<>();
            for (int q = frontier.size() - 1; q >= 0; q--) {
                work.push(frontier.get(q));                 // popped in the order the last pass cut them
            }
            final List<List<Choice>> nextFrontier = new ArrayList<>();
            boolean depthCut = false;
            while (!work.isEmpty()) {
                if (runs >= RUNS || System.currentTimeMillis() > deadline || Thread.currentThread().isInterrupted()) {
                    cutShort = true;
                    break;
                }
            final List<Choice> pre = work.pop();
            final Run r = run(new Tape(pre), d, d * (RES_CAP + RESPONSES + 2), true, true);
            runs++;
            RUNS_AT_DEPTH.incrementAndGet(Math.min(d, RUNS_AT_DEPTH.length() - 1));
            if (!TREE_FILE.isEmpty()) {
                treeLine(d, runs, pre.size(), r);
            }
            if (SNAP_CHECK && r.tape.invalid == null && r.error == null) {
                // the same choices replayed from the board, touching no pruning table: every step must stamp the same
                final List<Choice> all = new ArrayList<>();
                for (int[] c : r.tape.taken) {
                    all.add(new Choice(c[0], null, false));
                }
                final Run v = run(new Tape(all), Integer.MAX_VALUE, r.stamps.size() - 1, false, false);
                for (int q = 0; q < Math.min(r.stamps.size(), v.stamps.size()); q++) {
                    if (!r.stamps.get(q).exact().equals(v.stamps.get(q).exact())) {
                        SNAP_MISMATCH.incrementAndGet();
                        if (SNAP_MISMATCH.get() <= 6) {
                            System.out.println("STEPCHECK run " + runs + " step " + q + " after '"
                                    + (q > 0 ? r.acts.get(q - 1) : "start") + "': snapshot vs replay: skeleton "
                                    + (r.stamps.get(q).skeleton().equals(v.stamps.get(q).skeleton()) ? "same"
                                    : r.stamps.get(q).skeleton() + " VS " + v.stamps.get(q).skeleton())
                                    + " | resources: " + delta(v.stamps.get(q), r.stamps.get(q)));
                        }
                        break;
                    }
                }
            }
            depthCut |= r.depthCut;
            if (r.depthCut && r.tape.invalid == null) {
                // the next pass picks this line up where the limit stopped it
                final List<Choice> whole = new ArrayList<>(r.tape.taken.size());
                for (int q = 0; q < r.tape.taken.size(); q++) {
                    whole.add(new Choice(r.tape.taken.get(q)[0], r.tape.labels.get(q), false));
                }
                nextFrontier.add(whole);
            }
            if (r.error != null) {
                errors++;
                if (firstError == null) {
                    firstError = r.error;
                }
            }
            if (TRACE) {
                System.out.println("  run " + runs + " " + r.acts + (r.loopTo >= 0 ? " COVERS step " + r.loopFrom + " at step "
                        + r.loopTo + " (" + delta(r.stamps.get(r.loopFrom), r.stamps.get(r.loopTo)) + ")\n      from: "
                        + r.stamps.get(r.loopFrom).exact() + "\n      to:   " + r.stamps.get(r.loopTo).exact() : "")
                        + (r.pruned ? " pruned" : "") + (r.tape.invalid != null ? " invalid: " + r.tape.invalid : "")
                        + (r.error != null ? " ERROR " + r.error : ""));
            }
            if (r.tape.invalid == null) {
                for (int i = pre.size(); i < r.tape.taken.size(); i++) {
                    final int n = r.tape.taken.get(i)[1];
                    for (int alt = n - 1; alt >= 1; alt--) {
                        final List<Choice> child = new ArrayList<>(pre.size() + 1);
                        for (int q = 0; q < i; q++) {
                            child.add(new Choice(r.tape.taken.get(q)[0], r.tape.labels.get(q), false));
                        }
                        child.add(new Choice(alt, null, false));
                        work.push(child);
                    }
                }
            }
            if (r.gameOver && opponentLost(r)) {
                return new Verdict("WIN", String.join(" > ", r.acts), "", false, true, runs,
                        "the opponent lost from 20 life within " + r.acts.size() + " actions");
            }
            if (r.mandatory) {
                return new Verdict("MANDATORY", String.join(" > ", r.acts), "", false, true, runs,
                        "the stack did not empty within " + RES_CAP + " resolutions");
            }
            if (r.loopTo >= 0 && r.cycle && !eventful(r)) {
                continue;            // a pass that changes nothing and fires nothing (Fumarole's free switches) is no find
            }
            if (r.pump) {
                // *** A PUMP IS PRUNED, NOT REPORTED. *** Everything open past it was open at the state it repeats,
                // with more mana: that state's subtree (which includes doing the pump again) is searched anyway. It is
                // no find either -- every pump seen in a pool sample was one card's repeatable paid ability (Immobilizer
                // Eldrazi's), and Sword of the Meek with Thopter Foundry is an engine, not a loop
                pumps++;
                continue;
            }
            if (r.loopTo >= 0) {
                final Stamp a = r.stamps.get(r.loopFrom);
                final Stamp b = r.stamps.get(r.loopTo);
                final String loop = String.join(" > ", r.acts.subList(r.loopFrom, r.loopTo));
                final String lead = String.join(" > ", r.acts.subList(0, r.loopFrom));
                final boolean bounded = b.res.getOrDefault("lib:me", 0L) < a.res.getOrDefault("lib:me", 0L);
                if (verify(r)) {
                    if (!r.cycle) {
                        return new Verdict("LOOP", loop, delta(a, b), bounded, true, runs, "", lead);
                    }
                    // a cycle is kept and the search goes on: a net-zero line (a lifelinked Ballista pinging its own
                    // controller, Heliod's trigger putting the counter back) is often found before the line that grows
                    if (cycle == null) {
                        cycle = new Verdict("CYCLE", loop, "", bounded, true, runs,
                                "returns to the same state firing triggers, nothing grows: needs a payoff (3 cards)", lead);
                    }
                    continue;
                }
                if (unverified == null) {
                    unverified = "a covering did not repeat: " + loop + " (" + delta(a, b) + ")";
                }
                // search this line again, past the covering that did not repeat (see `failed`)
                failed.add(pairKey(a, b));
                work.push(pre);
            }
            }
            if (!cutShort) {
                depthDone = d;
                exhausted = !depthCut;
            }
            frontier = nextFrontier;
        }
        if (cycle != null) {
            return new Verdict(cycle.kind, cycle.loop, cycle.delta, cycle.bounded, true, runs,
                    cycle.note + " (no growing loop within the search)", cycle.lead);
        }
        final String errs = errors > 0 ? "; " + errors + " runs threw, first: " + firstError : "";
        // what NONE or UNKNOWN saw on the way, for the reader: bounded engines pruned, a covering that did not repeat
        final String seenOnTheWay = (pumps > 0 ? "; " + pumps + " pump lines pruned (bounded engines)" : "")
                + (unverified != null ? "; " + unverified : "");
        if (cutShort) {
            return new Verdict("UNKNOWN", "", "", false, false, runs, (runs >= RUNS ? "run budget" : "time budget")
                    + " spent after searching depth " + depthDone + " completely" + errs + seenOnTheWay);
        }
        return new Verdict("NONE", "", "", false, false, runs, (exhausted ? "tree exhausted at depth " + depthDone
                : "no loop within " + DEPTH + " actions") + errs + seenOnTheWay);
    }

    // ---------------------------------------------------------------------------------------------------- cases

    /** The cards a case could start in hand instead of on the battlefield: one setup variant each. */
    static List<String> placedPermanents(List<String> cards) {
        final List<String> out = new ArrayList<>();
        for (String name : cards) {
            final List<String> one = boardFor(List.of(name), Set.of());
            if (one.stream().anyMatch(l -> l.startsWith("p0battlefield=") && l.length() > "p0battlefield=".length())) {
                out.add(name);
            }
        }
        return out;
    }

    /**
     * The board a case's cards make: permanents on seat 0's battlefield, the rest in its hand, and every card named in
     * {@code inHand} in its hand too -- an enters-the-battlefield loop (Wispweaver Angel and Felidar Guardian) starts
     * only when one of its cards is cast.
     */
    static List<String> boardFor(List<String> cards, Set<String> inHand) {
        return boardFor(cards, inHand, List.of());
    }

    /** A placement entry that starts the named card in the graveyard, or in exile, instead of hand or battlefield. */
    static final String IN_GRAVE = "graveyard:";
    static final String IN_EXILE = "exile:";

    /** A setup's placement, as people read it. */
    static String placementText(Set<String> placed) {
        if (placed.isEmpty()) {
            return "board";
        }
        final List<String> parts = new ArrayList<>();
        for (String p : placed) {
            parts.add(p.startsWith(IN_GRAVE) ? "in graveyard: " + p.substring(IN_GRAVE.length())
                    : p.startsWith(IN_EXILE) ? "in exile: " + p.substring(IN_EXILE.length()) : "in hand: " + p);
        }
        return String.join(", ", parts);
    }

    /** As above, with each NUDGE card in hand too (one copy each). */
    static List<String> boardFor(List<String> cards, Set<String> inHand, List<String> nudges) {
        final List<String> bf = new ArrayList<>();
        final List<String> hand = new ArrayList<>(nudges);
        final List<String> grave = new ArrayList<>();
        final List<String> exile = new ArrayList<>();
        for (String name : cards) {
            final PaperCard pc = StaticData.instance().getCommonCards().getCard(name);
            if (pc == null) {
                throw new IllegalArgumentException("unknown card: " + name);
            }
            // a placement may start a card in the graveyard or exile instead (see Gate: only when something can use it there)
            if (inHand.contains(IN_GRAVE + name)) {
                grave.add(name);
                continue;
            }
            if (inHand.contains(IN_EXILE + name)) {
                exile.add(name);
                continue;
            }
            final forge.card.CardType t = pc.getRules().getType();
            // a 0-toughness creature (Walking Ballista) would die as it is placed: it is cast, with its X, instead
            final boolean zeroToughness = t.isCreature() && pc.getRules().getIntToughness() == 0;
            // placing skips "enters with counters" (Triskelion would sit on the battlefield with none): cast it
            final String text = pc.getRules().getOracleText() == null ? "" : pc.getRules().getOracleText().toLowerCase();
            final boolean entersWith = text.contains("enters with") || text.contains("enters the battlefield with");
            if (t.isPermanent() && !t.hasSubtype("Aura") && !t.isPlaneswalker() && !zeroToughness && !entersWith
                    && !inHand.contains(name)) {
                bf.add(name);
            } else {
                hand.add(name);
            }
        }
        final StringBuilder pool = new StringBuilder();
        for (String c : new String[]{"W", "U", "B", "R", "G", "C"}) {
            for (int i = 0; i < POOL; i++) {
                pool.append(pool.length() == 0 ? "" : " ").append(c);
            }
        }
        final List<String> lines = new ArrayList<>();
        lines.add("turn=3");
        lines.add("activeplayer=p0");
        lines.add("activephase=MAIN1");
        lines.add("p0life=20");
        lines.add("p1life=20");
        lines.add("p0battlefield=" + String.join(";", bf));
        lines.add("p0hand=" + String.join(";", hand));
        if (!grave.isEmpty()) {
            lines.add("p0graveyard=" + String.join(";", grave));
        }
        if (!exile.isEmpty()) {
            lines.add("p0exile=" + String.join(";", exile));
        }
        lines.add("p0manapool=" + pool);
        // *** SHORT LIBRARIES. *** Every copy builds its libraries whenever anything reads one, and Forge's legal-action
        // listing reads each library's top card through a call that builds the whole zone. Ours needs one draw per pass
        // for a draw loop to show and REPEATS more to verify it; the opponent's needs enough to see a mill
        lines.add("p0library=" + String.join(";", java.util.Collections.nCopies(Math.max(REPEATS, 3) + 3, "Wastes")));
        lines.add("p1library=" + String.join(";", java.util.Collections.nCopies(3, "Wastes")));
        return lines;
    }

    private static final class Applier extends GameState {
        void applyNow(Game g) {
            applyGameOnThread(g);
        }
    }

    /** The case's cards plus basics: a deck scan (Forge's or ours) then sees every card the board will hold. */
    static Deck deckFor(List<String> cards, List<String> nudges) {
        final Deck d = new Deck("loopfinder");
        final List<String> all = new ArrayList<>(cards);
        all.addAll(nudges);
        for (String c : all) {
            d.getMain().add(StaticData.instance().getCommonCards().getCard(c), 1);
        }
        d.getMain().add(StaticData.instance().getCommonCards().getCard("Wastes"), 40);
        return d;
    }

    static final String HEADER = "case\tcards\tverdict\tverified\tbounded\truns\tms\tloop\tdelta\tnote\tsetup";

    public static void main(String[] args) throws Exception {
        System.out.println(AzFlags.describe());   // what this run resolved every switch to
        final ToolArgs ta = ToolArgs.parse("loopfinder", args, "cases", "out", "depth", "depths", "runs", "repeats",
                "pool", "budgetms", "res", "threads", "nudges", "seed", "casems", "samplewho", "carddump", "active",
                "activeout", "partners", "partnersuniverse", "partnersout");
        DEPTH = ta.i("depth", DEPTH);
        DEPTHS = depthSchedule(ta.str("depths", ""));
        RUNS = ta.i("runs", RUNS);
        REPEATS = ta.i("repeats", REPEATS);
        POOL = ta.i("pool", POOL);
        BUDGET_MS = ta.l("budgetms", BUDGET_MS);
        RES_CAP = ta.i("res", RES_CAP);
        NetAgent.LOOP_FORCED = Math.max(1_000_000, RES_CAP * 10);
        THREADS = ta.i("threads", THREADS);
        NUDGES = nudges(ta.str("nudges", DEFAULT_NUDGES));
        NUDGE_NAMES = Set.copyOf(NUDGES);
        SEED = ta.l("seed", SEED);
        CASE_MS = ta.l("casems", CASE_MS);
        SAMPLE_WHO = Set.of(ta.str("samplewho", "").split(","));
        final String dumpOut = ta.str("carddump", "");
        final String activeIn = ta.str("active", "");
        final String activeOut = ta.str("activeout", "");
        final String partnersIn = ta.str("partners", "");
        final String partnersUniverse = ta.str("partnersuniverse", "");
        final String partnersOut = ta.str("partnersout", "");
        final String casesArg = ta.str("cases", "");
        final String outArg = ta.str("out", "");
        System.out.println(ta.describe());
        JvmCheck.require();
        ForgeRuntime.ensureForge();
        if (!dumpOut.isEmpty()) {
            // every card as Forge builds it (CardDump), on this host's game: no search
            final GameHost host = new GameHost();
            final Job job = new Job(null, new long[]{0}, new java.util.concurrent.CompletableFuture<>(), List.of(), null,
                    "carddump", (g, me) -> {
                        try {
                            CardDump.dump(g, me, Paths.get(dumpOut));
                        } catch (IOException ex) {
                            throw new java.io.UncheckedIOException(ex);
                        }
                    });
            host.jobs.put(job);
            final Verdict v = job.out.get();
            System.out.println("CARDDUMP exit: " + v.note());
            System.exit(0);
        }
        if (!activeIn.isEmpty()) {
            // classify card names as active or inert (LoopActive) and exit: no search
            final GameHost host = new GameHost();
            final Job job = new Job(null, new long[]{0}, new java.util.concurrent.CompletableFuture<>(), List.of(), null,
                    "active", (g, me) -> {
                        try {
                            LoopActive.classify(g, me, Paths.get(activeIn), Paths.get(activeOut));
                        } catch (IOException ex) {
                            throw new java.io.UncheckedIOException(ex);
                        }
                    });
            host.jobs.put(job);
            final Verdict v = job.out.get();
            System.out.println("LOOPACTIVE done: " + v.note());
            System.exit(0);
        }
        if (!partnersIn.isEmpty()) {
            // which universe cards each card's effect filters select, by Forge's matcher (PartnerClasses): no search
            final GameHost host = new GameHost();
            final Job job = new Job(null, new long[]{0}, new java.util.concurrent.CompletableFuture<>(), List.of(), null,
                    "partners", (g, me) -> {
                        try {
                            PartnerClasses.classify(g, me, Paths.get(partnersIn), Paths.get(partnersUniverse),
                                    Paths.get(partnersOut));
                        } catch (IOException ex) {
                            throw new java.io.UncheckedIOException(ex);
                        }
                    });
            host.jobs.put(job);
            final Verdict v = job.out.get();
            System.out.println("PARTNERS exit: " + v.note());
            System.exit(0);
        }
        final Path casesPath = Paths.get(casesArg);
        final Path outPath = Paths.get(outArg);
        final Set<String> done = new HashSet<>();
        if (Files.exists(outPath)) {
            for (String ln : Files.readAllLines(outPath, StandardCharsets.UTF_8)) {
                if (!ln.isBlank() && !ln.startsWith("case\t")) {
                    done.add(ln.split("\t", 2)[0]);
                }
            }
        }
        System.out.printf("LOOPFINDER threads %d, depth %d (shallow first), budget %d ms per case, runs %d, repeats %d, "
                        + "pool %s, X budget %d, res cap %d, responses %d (stack-touching cards only), nudges %s, seed %d, "
                        + "loopforced %s; %d cases done before%n", THREADS, DEPTH, BUDGET_MS,
                RUNS, REPEATS, POOL == 0 ? "from the case's costs" : POOL + " of each colour", X_BUDGET, RES_CAP,
                RESPONSES, NUDGES, SEED,
                NetAgent.LOOP_FORCED, done.size());
        for (String nd : NUDGES) {
            if (StaticData.instance().getCommonCards().getCard(nd) == null) {
                throw new IllegalArgumentException("nudge card not in Forge: " + nd);
            }
        }
        final LinkedHashMap<String, List<String>> cases = new LinkedHashMap<>();
        for (String raw : Files.readAllLines(casesPath, StandardCharsets.UTF_8)) {
            final String ln = raw.replace("﻿", "");      // a byte-order mark (PowerShell writes one) hid a comment
            if (ln.isBlank() || ln.startsWith("#")) {
                continue;
            }
            final String[] f = ln.split("\t");
            if (f.length < 2) {
                System.out.println("SKIPPED malformed case line (want name<TAB>cards): " + ln);
                continue;
            }
            cases.put(f[0].trim(), List.of(f[1].split(";")).stream().map(String::trim).toList());
        }
        final boolean fresh = !Files.exists(outPath) || Files.size(outPath) == 0;
        try (BufferedWriter out = Files.newBufferedWriter(outPath, StandardCharsets.UTF_8, StandardOpenOption.CREATE,
                StandardOpenOption.APPEND)) {
            if (fresh) {
                out.write(HEADER);
                out.newLine();
                out.flush();
            }
            // cases run THREADS at a time, each on its own games (threads, not JVMs: the engine scales to about a dozen
            // game threads in one JVM); a row is written, flushed, as each case finishes, so the file is in finishing
            // order and a killed run resumes from whatever finished
            // one untimed case first, on every thread at once, so the budgets that follow time a warm JIT and not class
            // loading: the first cases of a run otherwise spent their budget warming up and came back UNKNOWN
            final java.util.concurrent.ExecutorService warm = java.util.concurrent.Executors.newFixedThreadPool(THREADS);
            final List<java.util.concurrent.Future<String>> warmups = new ArrayList<>();
            for (int w = 0; w < THREADS; w++) {
                warmups.add(warm.submit(() -> runCase("warmup", List.of("Kiki-Jiki, Mirror Breaker", "Pestermite"))));
            }
            for (java.util.concurrent.Future<String> f : warmups) {
                try {
                    f.get();
                } catch (java.util.concurrent.ExecutionException ex) {
                    Failures.fail("LoopFinder.warmup", ex);
                    System.out.println("WARMUP failed: " + ex.getCause());
                }
            }
            warm.shutdownNow();
            SEARCH_CPU_NS.set(0);
            System.out.println("WARMUP done");
            if (SAMPLE) {
                startSampler();
            }
            final java.util.concurrent.ExecutorService pool = java.util.concurrent.Executors.newFixedThreadPool(THREADS);
            final java.util.concurrent.ExecutorCompletionService<String> ecs =
                    new java.util.concurrent.ExecutorCompletionService<>(pool);
            int submitted = 0;
            for (Map.Entry<String, List<String>> e : cases.entrySet()) {
                if (done.contains(e.getKey())) {
                    continue;
                }
                ecs.submit(() -> runCase(e.getKey(), e.getValue()));
                submitted++;
            }
            for (int n = 1; n <= submitted; n++) {
                String row;
                try {
                    row = ecs.take().get();
                } catch (java.util.concurrent.ExecutionException ex) {
                    Failures.fail("LoopFinder.case", ex);
                    row = "?\t\tERROR\t\t\t0\t0\t\t\t" + String.valueOf(ex.getCause()).replace('\t', ' ') + "\t";
                }
                out.write(row);
                out.newLine();
                out.flush();
                System.out.println("[" + (done.size() + n) + "/" + cases.size() + "] " + row);
                System.out.flush();
            }
            pool.shutdownNow();
            System.out.println("LOOPFINDER snapshots: " + SNAP_FALLBACKS.get() + " runs fell back to a full replay because"
                    + " a snapshot could not be copied");
            System.out.printf("LOOPFINDER search CPU %.0f ms (warm-up excluded)%n", SEARCH_CPU_NS.get() / 1e6);
            System.out.println("LOOPFINDER " + forge.game.card.CardCopyService.azLkiCacheReport());
            System.out.println("LOOPFINDER cost choices with more than " + MAX_COST_SETS + " distinct payments (the rest not"
                    + " searched): " + COST_SETS_CUT.get());
            for (String rep : new String[] {MutationEpoch.report(), RepIndex.report()}) {
                if (!rep.isEmpty()) {
                    System.out.println("LOOPFINDER " + rep);
                }
            }
            System.out.printf("LOOPFINDER statics sweep: %,d outermost calls, %.0f ms%n",
                    forge.game.GameAction.AZ_STATIC_CALLS.get(), forge.game.GameAction.AZ_STATIC_NANOS.get() / 1e6);
            System.out.printf("LOOPFINDER copies: %d runs from a snapshot, %d from the board; %d snapshots taken, %d of them"
                    + " ever used%n", SNAP_STARTS.get(), ROOT_STARTS.get(), SNAPS_TAKEN.get(), SNAPS_USED.size());
            final StringBuilder rd = new StringBuilder("LOOPFINDER runs per depth pass:");
            for (int q = 1; q < RUNS_AT_DEPTH.length(); q++) {
                if (RUNS_AT_DEPTH.get(q) > 0) {
                    rd.append(" d").append(q).append('=').append(RUNS_AT_DEPTH.get(q));
                }
            }
            System.out.println(rd);
            if (SAMPLE) {
                printSamples();
            }
        }
        System.exit(0);
    }

    /**
     * One case on its own game, built from Forge's own AI lobby players rather than a bridge session: a session's
     * seats wait for an external driver even at the mulligan, and nothing here plays the game past the board. The
     * search runs in Forge's start-game hook (after the mulligans, on the game's thread, where puzzle mode applies its
     * state), and the hook then halts the game.
     */
    /** Card name -> why it is active, or "" when inert (LoopActive.why on Forge's parse); read once per name. */
    private static final Map<String, String> ACTIVE = new java.util.concurrent.ConcurrentHashMap<>();

    /** The cards of {@code cards} that are inert, classified on this worker's game host. */
    static List<String> inertCards(List<String> cards) throws Exception {
        final List<String> todo = cards.stream().filter(c -> !ACTIVE.containsKey(c)).toList();
        if (!todo.isEmpty()) {
            GameHost host = HOST.get();
            if (host == null || host.dead) {
                host = new GameHost();
                HOST.set(host);
            }
            final Job job = new Job(null, new long[]{0}, new java.util.concurrent.CompletableFuture<>(), todo, null,
                    "active", (g, me) -> {
                        for (String n : todo) {
                            final PaperCard pc = StaticData.instance().getCommonCards().getCard(n);
                            String w;
                            try {
                                w = pc == null ? "not in Forge" : LoopActive.why(forge.game.card.CardFactory.getCard(pc, me, g));
                            } catch (RuntimeException ex) {
                                Failures.fail("LoopFinder.inertCards", ex);
                                w = "unreadable";                // counted active: never skip what could not be read
                            }
                            ACTIVE.put(n, w == null ? "" : w);
                        }
                    });
            host.jobs.put(job);
            job.out.get(CASE_MS, TimeUnit.MILLISECONDS);
        }
        return cards.stream().filter(c -> ACTIVE.getOrDefault(c, "?").isEmpty()).toList();
    }

    static String runCase(String name, List<String> cards) throws Exception {
        final long t0 = System.currentTimeMillis();
        // *** ONLY PAIRS OF TWO ACTIVE CARDS ARE SEARCHED. *** An inert card can take part only as an object the other
        // card acts on, so a pair with one is the other card's combo with "any card like this", which this sweep leaves
        // out on purpose; two inert cards cannot loop at all. Reported INERT, never NONE: nothing was searched.
        if (cards.size() == 2) {
            final List<String> inert = inertCards(cards);
            if (!inert.isEmpty()) {
                return String.join("\t", name, String.join(";", cards), "INERT", "false", "false", "0",
                        String.valueOf(System.currentTimeMillis() - t0), "", "",
                        "not searched: " + String.join(", ", inert) + " cannot repeat anything or change another card", "");
            }
        }
        // the default board first; then, while nothing is found, the same cards with one placed permanent in hand;
        // then all of those again with the nudges in hand
        final List<Set<String>> placements = new ArrayList<>();
        placements.add(Set.of());
        final List<String> placeable;
        try {
            placeable = placedPermanents(cards);
        } catch (RuntimeException ex) {
            Failures.fail("LoopFinder.runCase", ex);
            return String.join("\t", name, String.join(";", cards), "ERROR", "", "", "0", "0", "", "",
                    "setup: " + ex.getMessage(), "");
        }
        // the trigger gate (see gate) is read from the board setup's game, which runs first; the text gate is the fallback
        final Gate[] gate = {null};
        List<String> nudges = relevantNudges(cards);
        // the budget is SEARCH time, shared by the setups in turn: building a setup's game is not counted (the first
        // games of a run were spending the whole budget being created and warming up the JIT, and reported UNKNOWN)
        final long[] budgetLeft = {BUDGET_MS};
        Verdict best = null;
        Set<String> bestHand = Set.of();
        boolean bestNudged = false;
        int runs = 0;
        // any setup cut short, or never reached, leaves the case UNKNOWN unless something was found: a search that did
        // not finish is never reported as "no loop"
        String unfinished = null;
        outer:
        for (int pass = 0; pass < 2; pass++) {
            final boolean nudged = pass == 1;
            if (nudged && nudges.isEmpty()) {
                break;
            }
            for (int pi = 0; pi < placements.size(); pi++) {
                final Set<String> inHand = placements.get(pi);
                final String which = placementText(inHand)
                        + (nudged ? " + nudges" : "");
                if (budgetLeft[0] <= 0) {
                    unfinished = unfinished == null ? "not reached within the budget: " + which : unfinished;
                    break outer;
                }
                final boolean first = !nudged && pi == 0;
                final Verdict v = runSetup(name, cards, inHand, nudged ? nudges : List.of(), budgetLeft,
                        first ? gate : null);
                if (first) {
                    // a card starts in hand only when entering or casting can matter to the pair: otherwise casting it
                    // just rebuilds the plain board (with summoning sickness), a whole setup searched for nothing
                    final boolean textEnters = textOf(cards).contains("enters") || textOf(cards).contains("cast");
                    for (String c : placeable) {
                        if (placements.size() < PLACEMENTS && (gate[0] != null ? gate[0].castable().contains(c) : textEnters)) {
                            placements.add(Set.of(c));
                        }
                    }
                    if (gate[0] != null) {
                        nudges = gate[0].nudges();
                        for (String c : cards) {
                            if (gate[0].grave().contains(c)) {
                                placements.add(Set.of(IN_GRAVE + c));
                            }
                            if (gate[0].exile().contains(c)) {
                                placements.add(Set.of(IN_EXILE + c));
                            }
                        }
                    }
                }
                runs += v.runs();
                if ((v.kind().equals("UNKNOWN") || v.kind().equals("ERROR")) && unfinished == null) {
                    unfinished = which + ": " + v.note();
                }
                if (best == null || rank(v) > rank(best)) {
                    best = v;
                    bestHand = inHand;
                    bestNudged = nudged;
                }
                // a combo ends the case; so does a verified cycle or pump: the setup that found it has already been
                // searched on for a growing loop behind it, and trying every other placement and nudge for one only
                // spent the rest of the budget (Wispweaver Angel and Felidar Guardian: nine setups for one cycle)
                if (rank(best) >= 4 || (rank(best) == 3 && best.verified())) {
                    break outer;
                }
            }
        }
        String setup = placementText(bestHand)
                + (bestNudged ? " + nudges " + nudges + " (cast before the loop: " + nudgesCast(best.lead()) + ")" : "");
        String kind = best.kind();
        String note = best.note();
        if (rank(best) <= 2 && unfinished != null) {
            kind = "UNKNOWN";
            note = unfinished;
        }
        // *** A PAIR'S CYCLE IS CREDITED ONLY IF NEITHER CARD CYCLES ALONE. *** A card whose own trigger repeats
        // without end would make every pair it is in a "cycle". So for a CYCLE each card is searched alone on the
        // same setup, and a pair whose cycle a single card already has is reported SINGLE. A growing LOOP is not
        // baselined: a single card that grows without end is not what the cycle check exists to catch, and the
        // baseline of a card with a large tree (Walking Ballista alone) costs the whole run budget.
        if (best.kind().equals("CYCLE") && cards.size() > 1) {
            for (String c : cards) {
                final Verdict alone = single(c, bestHand.contains(c), bestNudged ? nudges : List.of());
                runs += alone.runs();
                if (strength(alone) >= strength(best)) {
                    kind = "SINGLE";
                    note = c + " alone: " + alone.kind() + " (" + alone.loop().replace('\t', ' ') + "); pair: "
                            + best.kind();
                    break;
                }
            }
        }
        final long ms = System.currentTimeMillis() - t0;
        return String.join("\t", name, String.join(";", cards), kind, String.valueOf(best.verified()),
                String.valueOf(best.bounded()), String.valueOf(runs), String.valueOf(ms),
                best.loop().replace('\t', ' '), best.delta(), note.replace('\t', ' '), setup);
    }

    /** Which event each default nudge makes happen, as words a card that reacts to it would print. */
    private static final Map<String, List<String>> NUDGE_WORDS = Map.of(
            "Sacred Nectar", List.of("gain life", "gains life", "lifelink", "life total"),
            "Flame Rift", List.of("damage", "lose life", "loses life"),
            "Village Rites", List.of("dies", "sacrific", "put into a graveyard", "leaves the battlefield"),
            "Raise the Alarm", List.of("enters", "creature token", "whenever a creature"),
            "Opt", List.of("draw", "whenever you cast", "instant or sorcery"),
            "Battlegrowth", List.of("counter"));

    /** The cards' rules text, lowercased, one per line. */
    static String textOf(List<String> cards) {
        final StringBuilder text = new StringBuilder();
        for (String c : cards) {
            final PaperCard pc = StaticData.instance().getCommonCards().getCard(c);
            if (pc != null && pc.getRules().getOracleText() != null) {
                text.append(pc.getRules().getOracleText().toLowerCase()).append('\n');
            }
        }
        return text.toString();
    }

    /**
     * The nudges a pair could react to: a nudge is offered only when one of the cards' rules text names the event it
     * makes happen (a pair that mentions no life gain is not handed Healing Salve). Without it, every non-combo pays
     * the whole nudged search in every placement. A nudge outside NUDGE_WORDS (a --nudges override) is always
     * offered.
     */
    static List<String> relevantNudges(List<String> cards) {
        final String text = textOf(cards);
        final List<String> out = new ArrayList<>();
        for (String n : NUDGES) {
            final List<String> words = NUDGE_WORDS.get(n);
            if (words == null || words.stream().anyMatch(text::contains)) {
                out.add(n);
            }
        }
        return out;
    }

    /** The nudge cards a loop's lead-in cast. */
    static String nudgesCast(String lead) {
        final List<String> used = new ArrayList<>();
        for (String n : NUDGES) {
            if (lead.contains("|" + n + " :: ")) {
                used.add(n);
            }
        }
        return used.isEmpty() ? "none" : String.join(";", used);
    }

    /** A finding's strength for the pair-versus-single comparison: a growing loop or a win over a cycle. */
    static int strength(Verdict v) {
        return switch (v.kind()) {
            case "LOOP", "WIN", "MANDATORY" -> 2;
            case "CYCLE" -> 1;
            default -> 0;
        };
    }

    /** Single-card searches, kept for the run: a pool sweep meets the same card in hundreds of pairs. */
    private static final Map<String, Verdict> SINGLES = new java.util.concurrent.ConcurrentHashMap<>();

    /** The card alone, with the PAIR's nudges (the same hand the pair's finding had), so the comparison is like for like. */
    static Verdict single(String card, boolean inHand, List<String> nudges) throws Exception {
        final String key = card + "|" + inHand + "|" + nudges;
        Verdict v = SINGLES.get(key);
        if (v == null) {
            v = runSetup("single-" + card, List.of(card), inHand ? Set.of(card) : Set.of(), nudges,
                    new long[]{BUDGET_MS});
            SINGLES.put(key, v);
        }
        return v;
    }

    /**
     * Which verdict a case reports when its setups disagree, and when the setups stop: only a LOOP or a WIN is a
     * two-card combo. *** A CYCLE IS NOT ONE. *** Unbounded enters-the-battlefield triggers (Wispweaver Angel and Felidar
     * Guardian) are a three-card combo until something harnesses them, so a cycle is reported, below any loop, and the
     * remaining setups (the nudges included) are still searched for a line that grows. MANDATORY (the stack never
     * emptied, and no state repeated or grew within the cap) shows no growth either and ranks with it.
     */
    static int rank(Verdict v) {
        return switch (v.kind()) {
            case "LOOP", "WIN" -> 4;
            case "CYCLE", "MANDATORY" -> 3;
            case "NONE" -> 1;
            default -> 0;
        };
    }

    /** {@code budgetLeft[0]}: search milliseconds this setup may use; what it used is taken off, for the next setup. */
    static Verdict runSetup(String name, List<String> cards, Set<String> inHand, List<String> nudges, long[] budgetLeft)
            throws Exception {
        return runSetup(name, cards, inHand, nudges, budgetLeft, null);
    }

    /** {@code gate}: when not null, the host also fills gate[0] from this setup's game (see {@link #gate}). */
    static Verdict runSetup(String name, List<String> cards, Set<String> inHand, List<String> nudges, long[] budgetLeft,
            Gate[] gate) throws Exception {
        final Applier state = new Applier();
        try {
            state.parse(boardFor(cards, inHand, nudges));
        } catch (RuntimeException ex) {
            Failures.fail("LoopFinder.runSetup", ex);
            return new Verdict("ERROR", "", "", false, false, 0, "setup: " + ex.getMessage());
        }
        GameHost host = HOST.get();
        if (host == null || host.dead) {
            host = new GameHost();
            HOST.set(host);
        }
        final String which = name + " | " + placementText(inHand)
                + (nudges.isEmpty() ? "" : " + nudges " + nudges);
        final Job job = new Job(state, budgetLeft, new java.util.concurrent.CompletableFuture<>(), cards, gate, which);
        host.jobs.put(job);
        try {
            return job.out.get(CASE_MS, TimeUnit.MILLISECONDS);
        } catch (java.util.concurrent.TimeoutException ex) {
            Failures.fail("LoopFinder.runSetup.timeout", ex);
            // a search that did not stop at its own deadline: the host is abandoned (interrupted, so the resolution
            // loop's halt check throws) and the next setup on this worker builds a new one
            host.dead = true;
            host.thread.interrupt();
            HOST.remove();
            return new Verdict("ERROR", "", "", false, false, 0, "timed out after " + CASE_MS + " ms");
        }
    }

    /** One setup's board for a host's live game, its search budget, and where its verdict goes. */
    record Job(Applier state, long[] budgetLeft, java.util.concurrent.CompletableFuture<Verdict> out, List<String> cards,
            Gate[] gate, String which, java.util.function.BiConsumer<Game, Player> task) {
        Job(Applier state, long[] budgetLeft, java.util.concurrent.CompletableFuture<Verdict> out, List<String> cards,
                Gate[] gate, String which) {
            this(state, budgetLeft, out, cards, gate, which, null);
        }
    }

    /**
     * -Daz.trace=looptree (<tracedir>/looptree.tsv): one JSON line per search run (setup, depth pass, every choice it made with its options and
     * label, where its own exploring began, how it ended), for rendering the search tree. Diagnostic only.
     */
    static final String TREE_FILE = AzFlags.tracePath("looptree");
    private static final ThreadLocal<String> SETUP = ThreadLocal.withInitial(() -> "");
    private static final Object TREE_LOCK = new Object();

    private static String js(String s) {
        final StringBuilder sb = new StringBuilder("\"");
        for (char ch : (s == null ? "" : s).toCharArray()) {
            switch (ch) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                case '\r', '\t' -> sb.append(' ');
                default -> sb.append(ch < 0x20 ? ' ' : ch);
            }
        }
        return sb.append('"').toString();
    }

    static void treeLine(int depth, int run, int preLen, Run r) {
        final StringBuilder sb = new StringBuilder("{\"setup\":").append(js(SETUP.get())).append(",\"depth\":").append(depth)
                .append(",\"run\":").append(run).append(",\"pre\":").append(preLen).append(",\"snap\":").append(r.startPos)
                .append(",\"tape\":[");
        for (int i = 0; i < r.tape.taken.size(); i++) {
            sb.append(i == 0 ? "" : ",").append("[").append(js(r.tape.kinds.get(i))).append(',')
                    .append(r.tape.taken.get(i)[0]).append(',').append(r.tape.taken.get(i)[1]).append(',')
                    .append(js(r.tape.labels.get(i))).append(']');
        }
        sb.append("],\"acts\":[");
        for (int i = 0; i < r.acts.size(); i++) {
            sb.append(i == 0 ? "" : ",").append(js(r.acts.get(i)));
        }
        final String end = r.tape.invalid != null ? "invalid: " + r.tape.invalid : r.error != null ? "error: " + r.error
                : r.gameOver ? "game over" : r.mandatory ? "mandatory" : r.pump ? "pump"
                : r.loopTo >= 0 ? (r.cycle ? "cycle" : "covers") : r.pruned ? r.why : r.depthCut ? "depth limit"
                : "no actions left";
        sb.append("],\"end\":").append(js(end));
        if (r.loopTo >= 0) {
            sb.append(",\"loop\":[").append(r.loopFrom).append(',').append(r.loopTo).append(']');
        }
        sb.append('}');
        synchronized (TREE_LOCK) {
            try {
                Files.writeString(Paths.get(TREE_FILE), sb.append('\n').toString(), StandardCharsets.UTF_8,
                        StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            } catch (IOException ex) {
                throw new java.io.UncheckedIOException(ex);
            }
        }
    }

    /** Which extra setups a pair gets: the cards worth starting in hand, and the nudges worth casting. */
    record Gate(Set<String> castable, List<String> nudges, Set<String> grave, Set<String> exile) { }

    /**
     * *** A CARD STARTS IN THE GRAVEYARD (OR EXILE) ONLY WHEN THE OTHER CARD CAN REACH IT THERE. *** Animate Dead returns
     * "target creature card in a graveyard", so Worldgorger Dragon gets a setup that starts it in the graveyard; Thopter
     * Foundry touches no graveyard, so Sword of the Meek does not (it gets there by being sacrificed). Read from the other
     * card's parsed effects: anything moving cards out of, playing from or targeting in that zone, matched against this
     * card by Forge's own ValidTgts / ChangeType check; a static letting cards be played from there counts too. Anything
     * unreadable counts as reaching it.
     */
    static boolean reaches(Card other, Card a, ZoneType z) {
        try {
            final List<SpellAbility> all = new ArrayList<>(other.getSpellAbilities());
            all.addAll(other.getManaAbilities());
            for (forge.game.trigger.Trigger t : other.getTriggers()) {
                if (t.getOverridingAbility() != null) {
                    all.add(t.getOverridingAbility());
                }
            }
            for (forge.game.replacement.ReplacementEffect re : other.getReplacementEffects()) {
                if (re.getOverridingAbility() != null) {
                    all.add(re.getOverridingAbility());
                }
            }
            for (SpellAbility sa : all) {
                for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                    final String zones = x.getParamOrDefault("Origin", "") + "," + x.getParamOrDefault("ValidZone", "")
                            + "," + x.getParamOrDefault("TgtZone", "");
                    if (!zones.contains(z.name())) {
                        continue;
                    }
                    final String[] valid = x.usesTargeting() && x.getTargetRestrictions() != null
                            ? x.getTargetRestrictions().getValidTgts()
                            : x.hasParam("ChangeType") ? x.getParam("ChangeType").split(",")
                            : x.hasParam("Valid") ? x.getParam("Valid").split(",") : null;
                    if (valid == null || a.isValid(valid, other.getController(), other, x)) {
                        return true;
                    }
                }
            }
            for (forge.game.staticability.StaticAbility s : other.getStaticAbilities()) {
                if (s.getParamOrDefault("AffectedZone", "").contains(z.name())
                        && (!s.hasParam("Affected") || a.isValid(s.getParam("Affected").split(","), other.getController(), other, s))) {
                    return true;
                }
            }
            return false;
        } catch (RuntimeException ex) {
            Failures.fail("LoopFinder.reaches", ex);
            return true;
        }
    }

    /**
     * *** WHAT FORGE PARSED, NOT WHAT THE TEXT SAYS. *** A card starts in hand only when casting it or its entering can
     * fire one of the pair's triggers (matched by Forge's own ValidCard against the real card) or it enters with
     * something (an ETB replacement, etbCounter). A nudge is cast only when one of the pair's triggers listens for what
     * it does. The text gate read "enters" in Territorial Baloth's landfall and searched a creature cast and a Raise the
     * Alarm for it: 24 of that pair's 25 runs. Anything the check cannot evaluate counts as relevant.
     */
    static Gate gate(Game game, Player me, List<String> cards) {
        final List<Card> pair = new ArrayList<>();
        for (String name : cards) {
            for (Card c : me.getCardsIn(java.util.EnumSet.of(ZoneType.Battlefield, ZoneType.Hand))) {
                if (c.getName().equals(name)) {
                    pair.add(c);
                    break;
                }
            }
        }
        final List<forge.game.trigger.Trigger> trigs = new ArrayList<>();
        for (Card c : pair) {
            for (forge.card.CardStateName s : c.getStates()) {
                trigs.addAll(c.getState(s).getTriggers());
            }
        }
        final Set<String> castable = new HashSet<>();
        for (Card x : pair) {
            if (castMatters(x, trigs)) {
                castable.add(x.getName());
            }
        }
        final List<String> nudges = new ArrayList<>();
        for (String n : NUDGES) {
            if (nudgeMatters(n, game, me, trigs)) {
                nudges.add(n);
            }
        }
        final Set<String> grave = new HashSet<>();
        final Set<String> exile = new HashSet<>();
        for (Card a : pair) {
            for (Card other : pair) {
                if (other == a) {
                    continue;
                }
                if (reaches(other, a, ZoneType.Graveyard)) {
                    grave.add(a.getName());
                }
                if (reaches(other, a, ZoneType.Exile)) {
                    exile.add(a.getName());
                }
            }
        }
        return new Gate(castable, nudges, grave, exile);
    }

    private static boolean castMatters(Card x, List<forge.game.trigger.Trigger> trigs) {
        if (x.getKeywords().stream().anyMatch(k -> k.getOriginal().startsWith("etbCounter"))) {
            return true;
        }
        for (forge.game.replacement.ReplacementEffect re : x.getReplacementEffects()) {
            if (re.getMode() == forge.game.replacement.ReplacementType.Moved) {
                return true;
            }
        }
        for (forge.game.trigger.Trigger t : trigs) {
            try {
                switch (t.getMode()) {
                    case ChangesZone -> {
                        if (toBattlefield(t) && t.matchesValidParam("ValidCard", x)) {
                            return true;
                        }
                    }
                    case ChangesZoneAll -> {
                        if (toBattlefield(t) && t.matchesValidParam("ValidCards", x)) {
                            return true;
                        }
                    }
                    case SpellCast, SpellCastOrCopy, SpellAbilityCast -> {
                        if (t.matchesValidParam("ValidCard", x)) {
                            return true;
                        }
                    }
                    default -> { }
                }
            } catch (RuntimeException ex) {
                Failures.fail("LoopFinder.castMatters", ex);
                return true;
            }
        }
        return false;
    }

    /**
     * A zone-change trigger that can hear a permanent LEAVING the battlefield. Brood Monitor's "when this enters" is
     * Origin$ Any, Destination$ Battlefield: an arrival, which a sacrifice never fires (it was read as a leave once).
     */
    static boolean leavesBattlefield(forge.game.trigger.Trigger t) {
        final String from = t.hasParam("Origin") ? t.getParam("Origin") : null;
        final String to = t.hasParam("Destination") ? t.getParam("Destination") : null;
        return (from == null || from.contains("Battlefield") || from.equals("Any"))
                && (to == null || !to.equals("Battlefield"));
    }

    private static boolean toBattlefield(forge.game.trigger.Trigger t) {
        return !t.hasParam("Destination") || t.getParam("Destination").contains("Battlefield")
                || t.getParam("Destination").equals("Any");
    }

    /** The trigger modes each default nudge's resolution makes happen, besides being a spell cast. */
    private static final Map<String, Set<forge.game.trigger.TriggerType>> NUDGE_MODES;
    static {
        final Map<String, Set<forge.game.trigger.TriggerType>> m = new HashMap<>();
        m.put("Sacred Nectar", java.util.EnumSet.of(forge.game.trigger.TriggerType.LifeGained));
        m.put("Flame Rift", java.util.EnumSet.of(forge.game.trigger.TriggerType.DamageDone,
                forge.game.trigger.TriggerType.DamageDoneOnce, forge.game.trigger.TriggerType.DamageAll,
                forge.game.trigger.TriggerType.DamageDealtOnce, forge.game.trigger.TriggerType.LifeLost,
                forge.game.trigger.TriggerType.LifeLostAll, forge.game.trigger.TriggerType.ExcessDamage,
                forge.game.trigger.TriggerType.ExcessDamageAll));
        m.put("Village Rites", java.util.EnumSet.of(forge.game.trigger.TriggerType.Sacrificed,
                forge.game.trigger.TriggerType.SacrificedOnce, forge.game.trigger.TriggerType.Exploited,
                forge.game.trigger.TriggerType.Destroyed, forge.game.trigger.TriggerType.ChangesZone,
                forge.game.trigger.TriggerType.ChangesZoneAll));
        m.put("Raise the Alarm", java.util.EnumSet.of(forge.game.trigger.TriggerType.TokenCreated,
                forge.game.trigger.TriggerType.TokenCreatedOnce));
        m.put("Opt", java.util.EnumSet.of(forge.game.trigger.TriggerType.Drawn, forge.game.trigger.TriggerType.Scry));
        m.put("Battlegrowth", java.util.EnumSet.of(forge.game.trigger.TriggerType.CounterAdded,
                forge.game.trigger.TriggerType.CounterAddedOnce, forge.game.trigger.TriggerType.CounterAddedAll,
                forge.game.trigger.TriggerType.CounterTypeAddedAll, forge.game.trigger.TriggerType.CounterPlayerAddedAll));
        NUDGE_MODES = m;
    }

    private static boolean nudgeMatters(String n, Game game, Player me, List<forge.game.trigger.Trigger> trigs) {
        final Set<forge.game.trigger.TriggerType> modes = NUDGE_MODES.get(n);
        if (modes == null) {
            return true;                                 // a --nudges card this table does not know
        }
        try {
            final Card nc = forge.game.card.CardFactory.getCard(StaticData.instance().getCommonCards().getCard(n), me, game);
            // what Raise the Alarm puts onto the battlefield, built by Forge from its token script
            final Card token = n.equals("Raise the Alarm")
                    ? forge.game.card.token.TokenInfo.getProtoType("w_1_1_soldier", nc.getFirstSpellAbility(), me) : null;
            for (forge.game.trigger.Trigger t : trigs) {
                final forge.game.trigger.TriggerType mode = t.getMode();
                if ((mode == forge.game.trigger.TriggerType.SpellCast || mode == forge.game.trigger.TriggerType.SpellCastOrCopy
                        || mode == forge.game.trigger.TriggerType.SpellAbilityCast) && t.matchesValidParam("ValidCard", nc)) {
                    return true;
                }
                if (token != null && toBattlefield(t) && ((mode == forge.game.trigger.TriggerType.ChangesZone
                        && t.matchesValidParam("ValidCard", token)) || (mode == forge.game.trigger.TriggerType.ChangesZoneAll
                        && t.matchesValidParam("ValidCards", token)))) {
                    return true;
                }
                if (modes.contains(mode)) {
                    if (mode != forge.game.trigger.TriggerType.ChangesZone && mode != forge.game.trigger.TriggerType.ChangesZoneAll) {
                        return true;
                    }
                    // Village Rites: only a trigger on leaving the battlefield (dies, leaves) hears a sacrifice
                    if (leavesBattlefield(t)) {
                        return true;
                    }
                }
            }
            return false;
        } catch (RuntimeException ex) {
            Failures.fail("LoopFinder.nudgeMatters", ex);
            return true;
        }
    }

    /** The worker thread's game host; a new one only after a host is abandoned. */
    private static final ThreadLocal<GameHost> HOST = new ThreadLocal<>();

    /**
     * *** ONE LIVE GAME PER WORKER, BUILT ONCE. *** Building a game -- two decks of cards, Forge's AI taking its
     * mulligans, then the board applied -- cost far more than the searches it hosted (a profile of a non-combo spent
     * most of its time there, with up to eight setups per pair each building its own). The host builds its game once and
     * then, inside Forge's start-game hook on the game's own thread, serves setups from a queue: each one applies its
     * board (which replaces every zone, life total and the turn), sets the pool, and searches copies. The live game
     * itself is never played or mutated by a search, so nothing of one setup reaches the next.
     */
    static final class GameHost {
        final java.util.concurrent.LinkedBlockingQueue<Job> jobs = new java.util.concurrent.LinkedBlockingQueue<>();
        final Thread thread;
        volatile boolean dead;

        GameHost() {
            final Deck d = new Deck("loopfinder");
            d.getMain().add(StaticData.instance().getCommonCards().getCard("Wastes"), 20);
            final List<forge.game.player.RegisteredPlayer> players = new ArrayList<>();
            for (int s = 0; s < 2; s++) {
                final forge.game.player.RegisteredPlayer rp = new forge.game.player.RegisteredPlayer(d);
                rp.setPlayer(new forge.ai.LobbyPlayerAi("Seat-" + s, java.util.EnumSet.noneOf(forge.ai.AIOption.class)));
                players.add(rp);
            }
            final forge.game.GameRules rules = new forge.game.GameRules(forge.game.GameType.Constructed);
            rules.setAppliedVariants(java.util.EnumSet.of(forge.game.GameType.Constructed));
            thread = new Thread(() -> {
                forge.ai.AiCache.azBindFreshForThisGame();
                forge.util.MyRandom.setRandom(forge.util.MyRandom.seeded(SEED));
                try {
                    final forge.game.Match match = new forge.game.Match(rules, players, "LoopFinder");
                    final Game game = match.createGame();
                    // the flag that makes GameCopier take the snapshot path every lookahead is built on (GameSession)
                    game.EXPERIMENTAL_RESTORE_SNAPSHOT = true;
                    game.subscribeToEvents(MutationEpoch.subscriber(game));
                    match.startGame(game, () -> serve(game));
                } catch (GameHaltedException | GameSession.Halted ex) {
                    // the host was abandoned
                } catch (Throwable ex) {
                    Failures.fail("LoopFinder.hostDied", ex);
                    System.out.println("LOOPFINDER host died: " + ex);
                } finally {
                    dead = true;
                    for (Job j : jobs) {
                        j.out.complete(new Verdict("ERROR", "", "", false, false, 0, "host died"));
                    }
                }
            }, "loopfinder-host");
            thread.setDaemon(true);
            if (SAMPLE) {
                SAMPLED = thread;           // single-threaded profiling: the last host started is the one sampled
            }
            thread.start();
        }

        private void serve(Game game) {
            LegalMoves.TOP_ONLY.set(Boolean.TRUE);      // this thread's enumerations read library tops lazily
            while (!dead) {
                final Job j;
                try {
                    j = jobs.take();
                } catch (InterruptedException ex) {
                    throw new GameHaltedException("loop finder host stopped", null);
                }
                try {
                    final long t0 = System.nanoTime();
                    if (j.task() != null) {                 // a job that only needs a live game (LoopActive)
                        j.task().accept(game, game.getRegisteredPlayers().get(0));
                        j.out.complete(new Verdict("NONE", "", "", false, false, 0, "task"));
                        continue;
                    }
                    SETUP.set(j.which());
                    j.state.applyNow(game);
                    final long t1 = System.nanoTime();
                    final Player me = game.getRegisteredPlayers().get(0);
                    if (POOL == 0) {
                        setPool(game, me, poolFor(me));
                    }
                    final long t2 = System.nanoTime();
                    final long start = System.currentTimeMillis();
                    final long cpu0 = java.lang.management.ManagementFactory.getThreadMXBean().getCurrentThreadCpuTime();
                    Verdict v = null;
                    try {
                        v = new LoopFinder(game, me, start + j.budgetLeft[0]).search();
                        if (j.gate() != null) {
                            // after the search: the nudge cards it builds take card ids from the live game
                            j.gate()[0] = gate(game, me, j.cards());
                        }
                        j.out.complete(v);
                    } finally {
                        j.budgetLeft[0] -= System.currentTimeMillis() - start;
                        SEARCH_CPU_NS.addAndGet(
                                java.lang.management.ManagementFactory.getThreadMXBean().getCurrentThreadCpuTime() - cpu0);
                        if (TIMING) {
                            final long[] ph = PHASES.get();
                            final StringBuilder sb = new StringBuilder("PHASES");
                            for (int q = 0; q < ph.length; q++) {
                                sb.append(String.format(" | %s %.1f", PHASE_NAMES[q], q >= 8 && q != 10 ? ph[q] : ph[q] / 1e6));
                                ph[q] = 0;
                            }
                            System.out.println(sb);
                            final long t3 = System.nanoTime();
                            System.out.printf("TIMING apply %.1f ms, pool %.1f ms, search %.1f ms, runs %d (%.2f ms/run) %s%n",
                                    (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t3 - t2) / 1e6, v == null ? 0 : v.runs(),
                                    v == null || v.runs() == 0 ? 0.0 : (t3 - t2) / 1e6 / v.runs(), v == null ? "?" : v.kind());
                        }
                    }
                } catch (GameSession.Halted ex) {
                    j.out.complete(new Verdict("ERROR", "", "", false, false, 0, "halted"));
                    throw ex;
                } catch (Throwable ex) {
                    Failures.fail("LoopFinder.serve", ex);
                    j.out.complete(new Verdict("ERROR", "", "", false, false, 0, ex.toString()));
                }
            }
            throw new GameHaltedException("loop finder host stopped", null);
        }
    }
}
