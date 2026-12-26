package forge.azbridge;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import forge.deck.CardPool;
import forge.deck.Deck;
import forge.deck.DeckSection;
import forge.item.PaperCard;

/**
 * The pilot's sideboarder/board.sbnet (a SideboardNet export): the deck a seat presents in games 2 and 3 of a best-of-3 match (SelfPlay
 * -Daz.bo3). Spells only: the main's lands stay, and non-land copies move between the main and the sideboard.
 *
 * <p>The seat's knowledge of the opponent is what the previous game left it: the estimator's expected unseen copies at
 * its last live decision plus the cards the opponent showed -- the estimated 60 the net was trained on
 * (tools/end_of_game_estimates.py), revealed cards flagged. The net values each of our non-land cards per copy.
 *
 * <p>*** SIDEBOARDING REBUILDS THE DECK FROM THE 75. *** The lands are pre-slotted; the spell slots are filled one
 * copy at a time from the 75's spells (decode) against this opponent, and the board is that 60 applied to the list's
 * main. Each step's logit is the copy's matchup value v / T (-Daz.sbtemp) plus beta x the main-deck prior's log pi_main
 * (<export>.prior): the prior is a WARM START that the loop decays to nothing, so what the board brings in
 * is decided by the learned values -- a sideboard-only card is not charged for never appearing in a game-1 main.
 * Greedy for evals, sampled for exploration. There are no move costs: what the board does is the
 * policy, and paired games move the policy.
 */
final class Sideboarder {
    static final String PATH = Pilot.file(Pilot.SIDEBOARDER).isEmpty() ? ""
            : java.nio.file.Paths.get(Pilot.file(Pilot.SIDEBOARDER), "board.sbnet").toString();
    static final boolean ON = !PATH.isEmpty();
    /** T: the board policy's step logits are log pi_main + v / T (win probability per copy per nat of the main-deck
     *  prior). Learned with the net and read from its export (<export>.temp); -Daz.sbtemp overrides it. */
    private static volatile double temp = 0.005;
    private static volatile String tempFrom = "default";
    /** Exploration: a sampled board draws each step from softmax(logits / EXPLORE). */
    static final double EXPLORE = 1.0;

    private static SideboardNet net;
    /** beta: the weight of the main-deck prior's log pi_main in each step's logit -- the warm start, decayed by the loop
     *  to nothing. Read from the export (<export>.prior); 1 when it has none. */
    private static volatile double prior = 1.0;
    private static volatile String priorFrom = "default";
    /**
     * The main-deck prior's logits per list (the field decode's key) and placed-copies state. The prior
     * (SideboardNet.policy) is a function of the list, play/draw and the copies placed so far, never of the opponent,
     * so each state's logits are computed once per list and reused by every decode that reaches it: the field decode,
     * the matchup decodes of every opponent, the sampled boards.
     */
    private static final Map<String, Map<String, double[]>> POLICY_MEMO = new java.util.concurrent.ConcurrentHashMap<>();
    /** States kept per list: a bound on memory only (a state past it is recomputed, never wrong). */
    private static final int POLICY_MEMO_CAP = 4096;
    static final java.util.concurrent.atomic.AtomicLong POL_HITS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong POL_MISSES = new java.util.concurrent.atomic.AtomicLong();
    private static final Map<String, Map<String, Double>> USUAL = new HashMap<>();
    private static final Map<String, String> PROPER = new HashMap<>();

    private Sideboarder() {
    }

    static synchronized void init() throws java.io.IOException {
        if (!ON || net != null) {
            return;
        }
        net = SideboardNet.load(Path.of(PATH));
        final Path tf = Path.of(PATH + ".temp");
        if (Job.strOrNull("sbtemp") != null) {
            temp = Double.parseDouble(Job.strOrNull("sbtemp"));
            tempFrom = "-Daz.sbtemp";
        } else if (Files.exists(tf)) {
            temp = Double.parseDouble(Files.readString(tf, StandardCharsets.UTF_8).trim());
            tempFrom = "learned, " + tf.getFileName();
        }
        final Path pf = Path.of(PATH + ".prior");
        if (Files.exists(pf)) {
            prior = Double.parseDouble(Files.readString(pf, StandardCharsets.UTF_8).trim());
            priorFrom = pf.getFileName().toString();
        }
        for (String line : Files.readAllLines(Path.of(PATH + ".usual.tsv"), StandardCharsets.UTF_8)) {
            final String[] f = line.split("\t");
            if (f.length == 3) {
                USUAL.computeIfAbsent(f[0], k -> new HashMap<>()).put(f[1], Double.parseDouble(f[2]));
            }
        }
        // *** FILLED HERE, BEFORE ANY GAME, NEVER LAZILY. *** Game threads read PROPER unsynchronized (opponent()); a
        // lazy fill made the map non-empty at its first entry, so a concurrent reader could skip the lock and read a
        // half-filled HashMap (a missing proper name, or a read during a resize). init() is synchronized and runs before
        // the games; their threads start after it. Same order as USUAL's iteration, so the same name wins a collision.
        for (String c : USUAL.values().stream().flatMap(m -> m.keySet().stream()).toList()) {
            PROPER.putIfAbsent(c.toLowerCase(java.util.Locale.ROOT), c);
        }
        System.out.printf("SIDEBOARDER: %s, board = the 60 rebuilt from the 75 against the opponent (beta x log pi_main "
                + "+ v / T; beta %.4f %s, T %.5f %s), applied to the main; sampled boards at exploration %.2f; %,d lists' "
                + "card names%n", PATH, prior, priorFrom, temp, tempFrom, EXPLORE, USUAL.size());
    }

    /**
     * A presented deck, its difference from the main ("+3 Drown in Sorrow, -2 Read the Bones"), and its library slot list:
     * the main's canonical slots with each card moved in written into the slot of the copy it replaced, so a slot-held
     * library (GameSession) deals the same order and only the swapped cards differ from the main deck's game.
     */
    /** gain: the board net's predicted game-2 win-probability gain of this 60 over the main against this opponent,
     *  sum over cards of (copies played - copies in the main) x the card's value per copy at the empty deck -- the
     *  per-card value the board net carries. */
    record Board(Deck deck, String diff, List<String> slots, double gain) {
    }

    /**
     * @param deckId      the list's id (its .dck file stem), for its archetype's usual copies
     * @param oppUnseen   the estimator's expected unseen copies of the opponent's cards (estimator vocabulary, lower case)
     * @param oppRevealed the cards the opponent showed (card names)
     */
    static Board board(Deck deck, String deckId, Map<String, Double> oppUnseen, Map<String, Integer> oppRevealed,
                       boolean onPlay, int game, long seed, boolean sample) {
        final Map<String, PaperCard> card = new TreeMap<>();                 // ordered: a deterministic board log
        final Map<String, Integer> main = new TreeMap<>();
        final Map<String, Integer> side = new TreeMap<>();
        final List<PaperCard> lands = new ArrayList<>();
        for (Map.Entry<PaperCard, Integer> e : deck.getMain()) {
            if (e.getKey().getRules().getType().isLand()) {
                for (int i = 0; i < e.getValue(); i++) {
                    lands.add(e.getKey());
                }
                continue;
            }
            card.putIfAbsent(e.getKey().getName(), e.getKey());
            main.merge(e.getKey().getName(), e.getValue(), Integer::sum);
        }
        final CardPool sb = deck.get(DeckSection.Sideboard);
        if (sb != null) {
            for (Map.Entry<PaperCard, Integer> e : sb) {
                if (e.getKey().getRules().getType().isLand()) {
                    continue;                                  // spells only: sideboard lands stay there
                }
                card.putIfAbsent(e.getKey().getName(), e.getKey());
                side.merge(e.getKey().getName(), e.getValue(), Integer::sum);
            }
        }
        final List<String> ours = new ArrayList<>();
        for (String c : card.keySet()) {
            if (net.knows(c)) {
                ours.add(c);
            }
        }
        java.util.Collections.sort(ours);
        final int l = ours.size();
        final int[] mn = new int[l];
        final int[] sd = new int[l];
        for (int i = 0; i < l; i++) {
            mn[i] = main.getOrDefault(ours.get(i), 0);
            sd[i] = side.getOrDefault(ours.get(i), 0);
        }
        if (!net.hasPolicy()) {
            throw new IllegalStateException("-Daz.sideboarder: " + PATH + " carries no main-deck prior (policy head and "
                    + "field): export a board net (tools/train_sideboarder.py, tools/export_sideboard_net.py)");
        }
        final int[] cap = new int[l];
        int slotsToFill = 0;
        for (int i = 0; i < l; i++) {
            cap[i] = Math.min(mn[i] + sd[i], 4);
            slotsToFill += mn[i];
        }
        // *** THE BOARD IS THE 60 REBUILT FROM THIS 75 AGAINST THIS OPPONENT, APPLIED TO THIS LIST'S OWN MAIN. *** Each
        // copy the rebuilt 60 plays beyond the main comes in for one it plays fewer of. tools/sideboard_plans.py prints the
        // same boards. The opponent's tokens are computed once per board (they depend on the estimate alone).
        final Object[] opp = opponent(oppUnseen, oppRevealed);
        final String fkey = deckId + "|" + onPlay + "|" + String.join(",", ours) + "|" + java.util.Arrays.toString(cap);
        // the prior reads the list, play/draw and the placed copies only -- exactly what fkey and the state name
        final Map<String, double[]> memo =
                POLICY_MEMO.computeIfAbsent(fkey, k -> new java.util.concurrent.ConcurrentHashMap<>());
        final int[] dm = decode(ours, mn, sd, cap, slotsToFill, opp, onPlay, game, true,
                sample ? new java.util.Random(seed) : null, memo);
        final int[] df = mn;
        final double[] v0 = net.values(ours, mn, sd, opp, onPlay, game, new int[l], cap.clone());
        final List<Integer> insI = new ArrayList<>();
        final List<Integer> outsI = new ArrayList<>();
        for (int i = 0; i < l; i++) {
            for (int c = df[i]; c < dm[i]; c++) {
                insI.add(i);
            }
            for (int c = dm[i]; c < df[i]; c++) {
                outsI.add(i);
            }
        }
        insI.sort((x, y) -> Double.compare(v0[y], v0[x]));       // stable: ties keep name order
        outsI.sort((x, y) -> Double.compare(v0[x], v0[y]));
        final int[] n = mn.clone();
        final List<String[]> moves = new ArrayList<>();
        for (int k = 0; k < Math.min(insI.size(), outsI.size()); k++) {
            final int ci = insI.get(k);
            final int co = outsI.get(k);
            if (n[ci] < cap[ci] && n[co] > 0) {
                n[ci]++;
                n[co]--;
                moves.add(new String[]{ours.get(co), ours.get(ci)});
            }
        }
        final List<String> slots = GameSession.canonicalSlots(deck);
        for (String[] mv : moves) {
            final int at = slots.indexOf(mv[0]);
            if (at >= 0) {
                slots.set(at, mv[1]);
            }
        }
        final Deck nd = new Deck(deck.getName());
        final CardPool nm = nd.getOrCreate(DeckSection.Main);
        final CardPool ns = nd.getOrCreate(DeckSection.Sideboard);
        for (PaperCard pc : lands) {
            nm.add(pc, 1);
        }
        if (sb != null) {
            for (Map.Entry<PaperCard, Integer> e : sb) {
                if (e.getKey().getRules().getType().isLand()) {
                    ns.add(e.getKey(), e.getValue());
                }
            }
        }
        final StringBuilder diff = new StringBuilder();
        final Map<String, Integer> idx = new HashMap<>();
        for (int i = 0; i < l; i++) {
            idx.put(ours.get(i), i);
        }
        for (Map.Entry<String, PaperCard> e : card.entrySet()) {
            final Integer i = idx.get(e.getKey());
            final int total = main.getOrDefault(e.getKey(), 0) + side.getOrDefault(e.getKey(), 0);
            final int inMain = i == null ? main.getOrDefault(e.getKey(), 0) : n[i];
            if (inMain > 0) {
                nm.add(e.getValue(), inMain);
            }
            if (total - inMain > 0) {
                ns.add(e.getValue(), total - inMain);
            }
            final int delta = inMain - main.getOrDefault(e.getKey(), 0);
            if (delta != 0) {
                diff.append(diff.length() == 0 ? "" : ", ").append(delta > 0 ? "+" : "").append(delta).append(' ')
                        .append(e.getKey());
            }
        }
        BOARDS.incrementAndGet();
        if (diff.length() > 0) {
            CHANGED.incrementAndGet();
        }
        double gain = 0.0;
        for (int i = 0; i < l; i++) {
            gain += (n[i] - mn[i]) * v0[i];
        }
        return new Board(nd, diff.toString(), slots, gain);
    }

    /** The opponent's tokens for the board net: their estimated 60, what they showed plus the estimator's unseen copies. */
    private static Object[] opponent(Map<String, Double> oppUnseen, Map<String, Integer> oppRevealed) {
        final Map<String, Double> est = new TreeMap<>();
        final Map<String, Float> rev = new HashMap<>();
        if (oppUnseen != null) {
            for (Map.Entry<String, Double> e : oppUnseen.entrySet()) {
                est.merge(PROPER.getOrDefault(e.getKey(), e.getKey()), e.getValue(), Double::sum);
            }
        }
        if (oppRevealed != null) {
            for (Map.Entry<String, Integer> e : oppRevealed.entrySet()) {
                est.merge(e.getKey(), (double) e.getValue(), Double::sum);
                rev.put(e.getKey(), 1f);
            }
        }
        final List<String> theirs = new ArrayList<>(est.keySet());
        final float[] tw = new float[theirs.size()];
        final float[] tr = new float[theirs.size()];
        for (int k = 0; k < theirs.size(); k++) {
            tw[k] = est.get(theirs.get(k)).floatValue();
            tr[k] = rev.getOrDefault(theirs.get(k), 0f);
        }
        return net.opponent(theirs, tw, tr);
    }

    /**
     * One decode of the board policy: the spell slots filled one copy at a time from the copies still available, the net
     * run again before each step with the copies placed so far. Step logits: log pi_main(next) (the main-deck prior,
     * log-softmaxed over the copies still available), plus v(next) / T against this opponent when {@code matchup}.
     * Greedy, or sampled from softmax(logits / EXPLORE) when {@code rnd} is given (exploration).
     */
    private static int[] decode(List<String> ours, int[] mn, int[] sd, int[] cap, int slots, Object[] opp,
                                boolean onPlay, int game, boolean matchup, java.util.Random rnd,
                                Map<String, double[]> memo) {
        final int l = ours.size();
        final int[] n = new int[l];
        final int[] avail = new int[l];
        final double[] lg = new double[l];
        final char[] state = new char[l];
        for (int k = 0; k < slots; k++) {
            for (int i = 0; i < l; i++) {
                avail[i] = cap[i] - n[i];
            }
            double[] pol = null;
            String key = null;
            if (prior == 0.0) {
                pol = new double[l];                   // the warm start is gone: the prior is not read at all
            } else {
                for (int i = 0; i < l; i++) {
                    state[i] = (char) n[i];
                }
                key = new String(state);
                pol = memo.get(key);
            }
            if (pol == null && prior != 0.0) {
                pol = net.policy(ours, cap, onPlay, n, avail);
                POL_MISSES.incrementAndGet();
                if (memo.size() < POLICY_MEMO_CAP) {
                    memo.putIfAbsent(key, pol);
                }
            } else if (prior != 0.0) {
                POL_HITS.incrementAndGet();
            }
            final double[] v = matchup ? net.values(ours, mn, sd, opp, onPlay, game, n, avail) : null;
            double mx = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < l; i++) {
                if (avail[i] > 0) {
                    mx = Math.max(mx, pol[i]);
                }
            }
            if (mx == Double.NEGATIVE_INFINITY) {
                break;
            }
            double z = 0;
            for (int i = 0; i < l; i++) {
                if (avail[i] > 0) {
                    z += Math.exp(pol[i] - mx);
                }
            }
            final double lz = mx + Math.log(z);
            int pick = -1;
            for (int i = 0; i < l; i++) {
                lg[i] = avail[i] > 0 ? prior * (pol[i] - lz) + (matchup ? v[i] / temp : 0.0) : Double.NEGATIVE_INFINITY;
                if (avail[i] > 0 && (pick < 0 || lg[i] > lg[pick])) {
                    pick = i;
                }
            }
            if (rnd != null) {
                double sz = 0;
                final double[] p = new double[l];
                for (int i = 0; i < l; i++) {
                    p[i] = avail[i] > 0 ? Math.exp((lg[i] - lg[pick]) / EXPLORE) : 0.0;
                    sz += p[i];
                }
                double u = rnd.nextDouble() * sz;
                for (int i = 0; i < l; i++) {
                    if (p[i] > 0) {
                        u -= p[i];
                        if (u <= 0) {
                            pick = i;
                            break;
                        }
                    }
                }
            }
            n[pick]++;
        }
        return n;
    }

    static final java.util.concurrent.atomic.AtomicLong BOARDS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CHANGED = new java.util.concurrent.atomic.AtomicLong();

    static String report() {
        final long sa = GameSession.SLOT_APPLIED.get();
        final long sm = GameSession.SLOT_MISMATCH.get();
        return (ON ? String.format("  SIDEBOARDER: %,d boards presented, %,d changed from the main%s%n", BOARDS.get(),
                CHANGED.get(), String.format("; prior memo %,d hits, %,d computed", POL_HITS.get(),
                        POL_MISSES.get())) : "")
                + (sa + sm > 0 ? String.format("  SLOT LIBRARIES: %,d applied, %,d mismatched%n", sa, sm) : "");
    }
}
