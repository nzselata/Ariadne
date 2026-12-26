package forge.azbridge;

import forge.deck.Deck;
import forge.item.PaperCard;
import forge.model.FModel;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * *** DRAFT AND BUILD ROLLOUTS: THE GAMEPLAY PILOT'S POLICY IMPROVEMENT, FOR THE DRAFTER AND THE BUILDER. ***
 *
 * <p>-Daz.draftrollout=1 (with -Daz.drafttemp=0): DraftPlay drafts and builds every pod GREEDILY
 * (the base), plays every pairing, then tests single deviations per seat and writes one TSV row per deviation for
 * tools/train_draft_rollout.py:
 * <pre>
 *   pick   at one pick with a plausible alternative (T=1 top 3 other than the greedy pick, p >= 0.02, not tied),
 *          RE-DRAFT the whole pod forcing it -- every later pick of every seat follows the policy -- and rebuild
 *          that seat greedily; kept only if the DECK changed (else the next candidate pick, up to a budget)
 *   spell  the lowest-share played spell OUT, the highest-share bench spell IN (the spell net's own shares), lands REBUILT
 *   land   the land count forced to L+1 AND to L-1 (two deviations), the rest the builder's own greedy decode
 *   splash a deck of three or more colours cut to its two MAIN colours (deckMain): every spell of its splash colours OUT,
 *          the best-wwd bench in the main colours IN, lands rebuilt (splashDev)
 * </pre>
 * The seat's games are then replayed against the opponents' BASE decks on the same seeds, with the deviated deck's
 * library SLOT-HELD (a substituted card takes the removed card's slot; GameSession.applySlotLibraries), so a replay
 * is the base game until a changed card is seen. A replay whose zone-change fingerprint equals its base game's IS
 * that game: advantage exactly 0, not an informative pair. The rest carry the outcome difference (and the first
 * differing turn, where the graded advantage will read the pilot's value head once the pilot plays these games).
 *
 * <p>Row: kind pod seat pick alt greedy pairs adv adv_outcome -- pick: draft-universe indices; spell: builder
 * slot indices; land: land counts. Today adv = adv_outcome (graded arrives with the pilot, Phase 3a).
 */
final class DraftRollout {

    static final boolean ENABLED = Job.flag("draftrollout");
    static final String KINDS = Job.str("rolloutkinds", "pick,spell,land");
    /** The deviation kinds asked for, matched whole: "pickwwd" does not switch on "pick". */
    private static final java.util.Set<String> KIND_SET =
            new java.util.HashSet<>(java.util.Arrays.asList(KINDS.trim().split("\\s*,\\s*")));

    static {
        // a launch still naming the retired kind fails instead of silently dropping it
        if (KIND_SET.contains("mana")) {
            throw new IllegalArgumentException("-Daz.rolloutkinds names \"mana\": the mana net is retired (limited lands "
                    + "come from the limited mana solve), so there is no mana deviation");
        }
    }

    static boolean kind(String k) {
        return KIND_SET.contains(k);
    }
    static final int PICK_BUDGET = 6;
    /** Deck-changing PICK deviations kept per seat (-Daz.rolloutpicks). The drafter's per-deviation signal is weak --
     *  one pick moves about one card of 23, and alt-minus-greedy is ~0 within noise -- so more per seat is the
     *  direct lever on its signal; each costs one more set of that seat's replays. Attempts scale with it. */
    static final int PICKS_PER_SEAT = Job.i("rolloutpicks", 1);
    /** Deviations only on the first N pods (-Daz.rolloutpods; default all). The rest of a generation's pods are base
     *  games only -- the outcome gradient's sampled pods -- so the replay budget stays fixed as pods grow. */
    static final int ROLLOUT_PODS = Job.i("rolloutpods", Integer.MAX_VALUE);

    /**
     * -Daz.rolloutboard: SIDEBOARDING in the draft step. After each decided base game of a rollout pod, both seats
     * board with the spell net's sideboard head (NetBuilder.board), told the colours the opponent SHOWED in that game
     * and who won, and play game 2 with the loser on the play. One seat's board is then deviated -- keep the game-1
     * deck if the head swapped, the head's likeliest single swap if it kept -- and game 2 is replayed on the same
     * seed with that deck slot-held, so the replay is the policy's game 2 until a changed card is seen.
     *
     * <p>*** GAME 1 STAYS THE REWARD. *** Pod win shares and every draft/build deviation are scored on base games
     * exactly as without this flag; game 2 is logged to its own files (board_games, board_devs, the postboard draw
     * log), so nothing the loop already trains changes meaning. A resumed draft step does not replay the game 2 of
     * a base game restored from the resume log (its shown colours are not recorded): those game 2s are skipped.
     */
    static final boolean BOARD = Job.flag("rolloutboard");
    /** Game index offset of a postboard game: a distinct seed from every base game of its pod. */
    static final int POST_GI = 500000;
    /**
     * -Daz.rolloutboardpairs=N: one postboard game in N gets its forced sideboard pair (two games each). Every
     * postboard game is still played -- the match continues, and its draws are the postboard statistics -- but the
     * pairs are the head's labels, and N keeps their cost to a fraction of the draft step. Chosen by a hash of the
     * base game, so a replayed step picks the same games.
     */
    static final int PAIR_EVERY = Math.max(1, Job.i("rolloutboardpairs", 3));

    /**
     * Per-line flushed TSV, header first: a killed step leaves every finished row readable (AppendLog). An empty path
     * is no file. A relaunched step continues the file; only a missing file gets the header. A failed row is counted.
     */
    private static final class Tsv {
        private final AppendLog w;

        Tsv(String path, String header) {
            AppendLog x = null;
            if (!path.isEmpty()) {
                try {
                    x = AppendLog.at(Paths.get(path)).header(header + "\n").headerIntoEmpty(false).createParent()
                            .onFail(e -> Failures.fail("DraftRollout.specLog", e)).open();
                } catch (java.io.IOException e) {
                    throw new RuntimeException("cannot open " + path, e);
                }
            }
            w = x;
        }

        void row(String line) {
            if (w != null) {
                w.line(line);
            }
        }
    }
    /**
     * DraftPlay's --onlygames=pod:gi[,pod:gi...]: play ONLY these base games (and their replays). *** THE REPRODUCER FOR ONE
     * RECORDED GAME. *** The pods are drafted and built exactly as the run does and the game runs through the same
     * code path with the same pilot, so a straggler recorded by GameTimes (pod, gi, seed) can be replayed alone.
     */
    static String ONLY_GAMES = "";

    private static boolean wanted(int pod, int gi) {
        if (ONLY_GAMES.isEmpty()) {
            return true;
        }
        for (String t : ONLY_GAMES.split(",")) {
            final String[] p = t.trim().split(":");
            if (Integer.parseInt(p[0]) == pod && Integer.parseInt(p[1]) == gi) {
                return true;
            }
        }
        return false;
    }

    static final float MIN_P = 0.02f;
    static final int TOP_K = 3;

    /**
     * -Daz.devwwd=<wwd.tsv>: SPELL deviations target WIN-WHEN-DRAWN GAPS. The pair is the deck's lowest-wwd played
     * spell against its highest-wwd benched spell castable in the DECK's colours (deckColours; or colourless), and the deviation
     * runs only when that gap is at least -Daz.devwwdmin. The builder's own wwd bonus is small beside its learned
     * preferences, so it can keep a weak card over several better on-colour ones for good; a replayed swap is the
     * direct counterfactual for exactly that choice. Without the table: the net-share rule below.
     */
    // MIN first: loadWwd prints it, and a static final is still 0 until its own initializer runs.
    static final double DEV_WWD_MIN = Double.parseDouble(Job.str("devwwdmin", "0.01"));
    static final Map<String, Double> DEV_WWD = loadWwd();
    /**
     * -Daz.devwwdse=<wwd_filter.tsv> (its wwd_se column), DEV_WWD_UCB = K: the benched card a spell
     * deviation swaps IN is the one with the highest wwd + K x se, not the highest estimate. *** A BENCHED CARD STAYS
     * UNMEASURED. *** A card the builder never plays gets few draws, so a wide, middling estimate, so it is never the
     * best benched card, so no replay ever tests playing it -- and the builder's prior is never challenged (Ancestral
     * Recall: benched in nine blue decks in ten, swapped in by none of a generation's spell deviations). Its upper
     * bound beating the top estimate is the case for testing it; a well-measured card's se is small and changes little.
     */
    static final double DEV_WWD_UCB = 1.0;
    static final Map<String, Double> DEV_WWD_SE = loadWwdSe();

    private static Map<String, Double> loadWwdSe() {
        final Map<String, Double> out = new HashMap<>();
        final String p = Job.str("devwwdse", "");
        if (p.isEmpty()) {
            return out;
        }
        try {
            final List<String> lines = Files.readAllLines(Paths.get(p));
            final String[] head = lines.get(0).split("\t");
            final int col = java.util.Arrays.asList(head).indexOf("wwd_se");
            if (col < 0) {
                throw new IllegalStateException("no wwd_se column in " + p);
            }
            for (String line : lines.subList(1, lines.size())) {
                final String[] f = line.split("\t");
                if (f.length > col) {
                    out.put(f[0].trim().toLowerCase(java.util.Locale.ROOT), Double.parseDouble(f[col]));
                }
            }
            System.out.printf("SPELL DEVIATIONS SWAP IN BY UPPER BOUND: wwd + %.2f x se, %d cards with an se%n",
                    DEV_WWD_UCB, out.size());
        } catch (Exception e) {
            // a requested upper bound that cannot run must not quietly become the estimate-only rule
            throw new IllegalStateException("-Daz.devwwdse: cannot read " + p, e);
        }
        return out;
    }

    private static Map<String, Double> loadWwd() {
        final Map<String, Double> out = new HashMap<>();
        final String p = Job.str("devwwd", "");
        if (p.isEmpty()) {
            return out;
        }
        try {
            int lineNo = 0;
            for (String line : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(p))) {
                lineNo++;
                final String[] f = line.split("\t");
                if (f.length >= 2) {
                    try {
                        out.put(f[0].trim().toLowerCase(java.util.Locale.ROOT), Double.parseDouble(f[f.length - 1]));
                    } catch (NumberFormatException ignored) {
                        // the header line; a row past it that does not parse is a malformed table, counted
                        if (lineNo > 1) {
                            Failures.fail("DraftRollout.loadWwd.malformedRow", ignored);
                        }
                    }
                }
            }
            if (out.isEmpty()) {
                Failures.fail("DraftRollout.loadWwd.empty", "the requested table " + p + " holds no rows");
            }
            System.out.printf("SPELL DEVIATIONS TARGET WWD GAPS: %d cards, minimum gap %.4f%n", out.size(), DEV_WWD_MIN);
        } catch (Exception e) {
            Failures.fail("DraftRollout.loadWwd", e);
            System.out.println("SPELL DEVIATIONS: could not read " + p + " (" + e + ") -- the net-share rule, as before");
        }
        return out;
    }

    /** One net pick of the base draft, as the trace saw it. */
    static final class Pick {
        final int seat;
        final int pickIndex;
        final int[] cand;
        final float[] logits;
        final int p;
        final int chosen;

        Pick(int seat, int pickIndex, int[] cand, float[] logits, int p, int chosen) {
            this.seat = seat;
            this.pickIndex = pickIndex;
            this.cand = cand;
            this.logits = logits;
            this.p = p;
            this.chosen = chosen;
        }

        /** Plausible alternatives: the T=1 top TOP_K other than the greedy pick, p >= MIN_P, not tied with it. */
        List<Integer> alternatives() {
            double mx = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < p; i++) {
                mx = Math.max(mx, logits[i]);
            }
            final double[] pr = new double[p];
            double z = 0;
            for (int i = 0; i < p; i++) {
                pr[i] = Math.exp(logits[i] - mx);
                z += pr[i];
            }
            final List<Integer> order = new ArrayList<>();
            for (int i = 0; i < p; i++) {
                order.add(i);
            }
            order.sort((x, y) -> Double.compare(pr[y], pr[x]));
            final List<Integer> out = new ArrayList<>();
            for (int i = 0; i < Math.min(TOP_K, order.size()); i++) {
                final int s = order.get(i);
                if (s != chosen && pr[s] / z >= MIN_P && Math.abs(pr[s] - pr[chosen]) > 1e-9 * z
                        && cand[s] != cand[chosen]) {
                    out.add(s);
                }
            }
            return out;
        }
    }

    /** What a rollout run needs from DraftPlay's generation (the loaded nets and the pod seeds). */
    static final class Ctx {
        DraftNet draftNet;
        DraftUniverse[] universes;
        String[] blocks;
        BuilderNet spellNet;
        BuilderNet landNet;
        float landLogSigma;
        float landOffset;
        int seats;
        int gpp;
        long seed;
        int threads;
        /** The base pods' draft AND build temperature: a counterfactual must re-draft and rebuild at the SAME one,
         *  from the same seeds (NetDrafter's stream stays aligned through a forced pick; NetBuilder is per seat). */
        float temp;
    }

    private static final class Dev {
        double advOutSum;
        String kind;
        int pod;
        int seat;
        int pick = -1;
        int alt;
        int greedy;
        Deck deck;
        List<String> slots;
        /** A PICK deviation's counterfactual FIELD: every OTHER seat whose deck changed when the pod was re-drafted
         *  (the user: draft Fireball over Shivan and my neighbour has Shivan, not Fireball). Replays use these decks. */
        final Map<Integer, Deck> field = new HashMap<>();
        final Map<Integer, List<String>> fieldSlots = new HashMap<>();
        /** A SPLASH-CUT's (in, out) builder-slot pairs, one per copy swapped; written as one row each. */
        final List<int[]> io = new ArrayList<>();
        /** Index in construction order within (pod, seat): deviationsFor is deterministic, so a resumed run's
         *  deviation i IS this deviation. ResumeLog keys every recorded pair on it. */
        int idx;
        int pairs;
        double advSum;
        // the label at every logged horizon (BOARD_H_EXTRA), summed over the pairs this JVM played: a resumed
        // generation restores advSum from its log but not these, so they carry their own count
        final double[] advH = new double[BOARD_H_EXTRA.length];
        int pairsH;
    }

    private static final class Result {
        int winner = -1;
        int turns;
        long[] fp;
        float[][] dec;          // the pilot's decisions {seat, turn, value}; null when Forge pilots
        boolean[][] seen;       // per game seat, per library slot: exposed in this game (GameSession.slotExposure)
        List<String> ev;        // -Daz.fplog=1: the zone-change events behind fp
        /** -Daz.rolloutboard: the WUBRG mask each GAME seat showed publicly (what its opponent may board against). */
        int[] shown;
        /** A base game that opens a match: the evidence it stashed (OppEstimate.evidenceOf), for the resume record. */
        String matchEvidence;
    }

    /** Turns after the divergence at which the graded advantage reads the pilot's value head (gameplay's H=2). */
    /** The draft/build deviations' horizon: turns after divergence at which the graded label reads the value head, by
     *  the gameplay trainer's rule (DraftPilot.valueAtTail). With slot-held libraries a deck change diverges when a
     *  changed slot is drawn, as a gameplay deviation diverges at its decision, so it takes the same horizon.
     *  Per-horizon means are logged beside it (adv_h*). */
    static final int GRADED_H = Job.i("rolloutgradedh", 6);
    /** The sideboard pairs' horizon: turns after the two games diverge at which the label reads the value head, by the
     *  gameplay trainer's rule (DraftPilot.valueAtTail). Natural pairs diverge when the swapped card is drawn, as a
     *  gameplay deviation diverges at its decision, and take the same horizon. */
    static final int BOARD_GRADED_H = 6;
    // A sideboard pair plays the policy board with the library as dealt and replays the other board only if a changed
    // slot was drawn, so the swap is judged where it actually shows up. Natural pairs play a deal where a changed slot
    // lies within the top BOARD_TOPN library cards, so every swap is drawn (barring a mulligan) at a position that still
    // varies: the deal is searched, not played -- the order is a function of the seed (SlotDeals: slotOrder,
    // BOARD_TOPN, BOARD_TRIES). The pair's own games move to that deal; the postboard game keeps its.
    /** Game-index offset between candidate deals: past every postboard game index (POST_GI), so a searched deal's
     *  game id matches no other game's, and BOARD_TRIES of them stay inside an int. */
    private static final int BOARD_DEAL_STEP = 2_000_000;
    static final java.util.concurrent.atomic.AtomicLong BOARD_DEALS_TRIED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong BOARD_DEALS_FOUND = new java.util.concurrent.atomic.AtomicLong();
    /** Every horizon logged beside each sideboard pair's label (board_devs.tsv adv_h*), with both games' lengths,
     *  to choose the label by how well it agrees with outcomes and how often it is still a value read rather than
     *  the result. The trainer reads adv and adv_outcome only. */
    static final int[] BOARD_H_EXTRA = java.util.stream.IntStream.rangeClosed(1, 20).toArray();
    static final String BOARD_H_HEADER = "\tdiv_turn\tturns_policy\tturns_alt" + java.util.Arrays.stream(BOARD_H_EXTRA)
            .mapToObj(h -> "\tadv_h" + h).collect(java.util.stream.Collectors.joining());
    static final String BOARD_H_BLANK = "\t".repeat(3 + BOARD_H_EXTRA.length);

    /**
     * *** ONE WORK POOL, NO PHASE BARRIERS. *** This used to be three phases -- every base game, then every deviation, then
     * every replay -- and each ended waiting on its slowest game while the other threads idled. The only real
     * dependency is a replay on ITS OWN base game (decided? was the changed card seen?); deviations are built from the
     * pod's draft and build traces, not from any game. So everything is one priority pool:
     * <pre>
     *   0  deviation construction (re-drafts, rebuilds)       -- unlocks replays, so first
     *   1  base games of the rollout pods                     -- unlock replays
     *   2  replays, longest base game first                   -- a replay runs about as long as its base
     *   3  base games of the base-only pods (outcome gradient) -- independent filler for the tail
     * </pre>
     * A replay is submitted the moment both its deviation and its base game exist (per-pod lock: each pair exactly
     * once). Results do not depend on the schedule: games are seeded per game, drafts per pod, builds per seat.
     */
    static void run(Ctx c, List<DraftPlay.Pod> pods) throws Exception {
        final long t0 = System.nanoTime();
        GameTimes.reset();
        ExternalController.defaultDeciderFactory = ForgeAiDecider::new;
        final int S = c.seats;
        final int P = pods.size();
        // ---- base games: every pairing x gpp, slot-held, seeds as DraftPlay's round robin ----
        final List<int[]> specs = new ArrayList<>();          // {pod, a, b, g, gi}
        for (int pi = 0; pi < P; pi++) {
            int gi = 0;
            for (int a = 0; a < S; a++) {
                for (int b = a + 1; b < S; b++) {
                    for (int g = 0; g < c.gpp; g++) {
                        final int[] spec = {pi, a, b, g, gi++};
                        if (wanted(pi, spec[4])) {
                            specs.add(spec);
                        }
                    }
                }
            }
        }
        final List<List<List<String>>> baseSlots = new ArrayList<>();
        for (DraftPlay.Pod pod : pods) {
            final List<List<String>> ps = new ArrayList<>();
            for (Deck d : pod.decks) {
                ps.add(GameSession.canonicalSlots(d));
            }
            baseSlots.add(ps);
        }
        final long[] podDecks = new long[P];
        for (int pi = 0; pi < P; pi++) {
            podDecks[pi] = podFingerprint(baseSlots.get(pi), pods.get(pi).decks);
        }
        final Map<Long, Result> base = new java.util.concurrent.ConcurrentHashMap<>();
        final Map<Long, Double> baseDur = new java.util.concurrent.ConcurrentHashMap<>();
        @SuppressWarnings("unchecked")
        final List<Dev>[][] devsBy = new List[P][S];          // construction order: deterministic output
        final List<List<Dev>> podDevs = new ArrayList<>();
        final List<List<int[]>> podDone = new ArrayList<>();
        final Object[] podLock = new Object[P];
        for (int pi = 0; pi < P; pi++) {
            podDevs.add(new ArrayList<>());
            podDone.add(new ArrayList<>());
            podLock[pi] = new Object();
        }
        final java.util.concurrent.atomic.AtomicInteger skippedUnseen = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger skippedUndecided = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger replaysPlayed = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicLong lastBaseNs = new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicLong devsDoneNs = new java.util.concurrent.atomic.AtomicLong();
        final Object lock = new Object();
        final int[] identical = {0};
        final int[] undecided = {0};
        final WorkPool pool = new WorkPool(Math.max(1, c.threads));
        final String outBase = Job.str("rolloutout", "");
        // *** A RESUMED STEP REPLAYS EVERY MATCH. *** Matches are not recorded game by game, so the killed run's
        // partial match files are moved aside: appending to them would count its matches twice.
        if (BOARD && !outBase.isEmpty() && ResumeLog.path() != null && Files.exists(ResumeLog.path())) {
            moveAside(outBase + ".board_games.tsv");
            moveAside(outBase + ".board_devs.tsv");
            moveAside(DrawLog.POST_PATH);
        }
        final Tsv boardGames = new Tsv(BOARD && !outBase.isEmpty() ? outBase + ".board_games.tsv" : "",
                "pod\tset\ta\tb\tgi\tgame\twon_prev\tshown_by_a\tshown_by_b\tswaps_a\tswaps_b\twon\tturns");
        final Tsv boardDevs = new Tsv(BOARD && !outBase.isEmpty() ? outBase + ".board_devs.tsv" : "",
                "kind\tpod\tset\tseat\topp\tgi\tgame\topp_shown\tprev_won\tpolicy_swaps\talt_swaps\toutcome\tadv\t"
                        + "adv_outcome" + BOARD_H_HEADER);
        final java.util.concurrent.atomic.AtomicInteger postPlayed = new java.util.concurrent.atomic.AtomicInteger();
        // decided rollout-pod base games, and the matches actually started from them: equal, or the step fails
        final java.util.concurrent.atomic.AtomicInteger matchesOwed = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger matchesStarted = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger postBoarded = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger boardDevN = new java.util.concurrent.atomic.AtomicInteger();
        final int[] boardDevHow = new int[4];     // informative, identical, unseen, undecided
        final NetBuilder[] boarders = new NetBuilder[P];
        final java.util.function.IntFunction<NetBuilder> boarder = pi -> {
            synchronized (boarders) {
                if (boarders[pi] == null) {
                    final DraftPlay.Pod pod = pods.get(pi);
                    // Its own builder: the pod's recording builder refuses to board (no corpus row describes a board).
                    boarders[pi] = new NetBuilder(c.spellNet, c.landNet, c.landLogSigma, c.landOffset,
                            c.universes[pod.setIndex], 0f, c.seed + pi * 15485863L, null, pi);
                }
                return boarders[pi];
            }
        };
        // The rest of the MATCH after a decided base game: games 2 and 3, each after both seats board
        // from the deck they just played, told everything the opponent has shown so far, the last result and
        // whether the decider is next; the last game's loser on the play. One seat's board is deviated per game.
        final java.util.function.BiConsumer<int[], Result> postBoard = (spec, r1) -> pool.submit(2,
                baseDur.getOrDefault(key(spec[0], spec[4]), 0.0), () -> {
            final int pi = spec[0];
            final int a = spec[1];
            final int b = spec[2];
            final DraftPlay.Pod pod = pods.get(pi);
            final String set = c.universes[pod.setIndex].code;
            final NetBuilder nb = boarder.apply(pi);
            final Deck[] d1 = {pod.decks.get(a), pod.decks.get(b)};
            final int seat0g1 = (spec[3] % 2) == 0 ? a : b;
            final int won1 = r1.winner == 0 ? seat0g1 : (seat0g1 == a ? b : a);
            final int[] shown = {r1.shown[a == seat0g1 ? 0 : 1], r1.shown[b == seat0g1 ? 0 : 1]};  // by a, by b
            final String mk = matchKey(c, pi, spec[4]);
            Deck[] cur = d1.clone();
            int prevWon = won1;
            for (int game = 2; game <= 3; game++) {
                final float[][] ctx = new float[2][];
                final Deck[] next = new Deck[2];
                final int[] k = new int[2];
                for (int i = 0; i < 2; i++) {
                    final int x = i == 0 ? a : b;
                    ctx[i] = BoardRebuild.context(shown[1 - i], prevWon == x, game == 3);
                    ctx[i][7] = BoardRebuild.HEAD_SKILL;
                    final int[] sw = new int[1];
                    next[i] = nb.board(x, pod.pools.get(x), cur[i], ctx[i], sw);
                    k[i] = sw[0];
                }
                final int lost = prevWon == a ? b : a;
                final int[] specG = {pi, a, b, lost == a ? 0 : 1, POST_GI * (game - 1) + spec[4]};
                final int seat0 = lost;
                final List<Deck> decks = new ArrayList<>(pod.decks);
                final List<List<String>> slots = new ArrayList<>(baseSlots.get(pi));
                final String[] step = new String[2];
                final String[] total = new String[2];
                for (int i = 0; i < 2; i++) {
                    final int x = i == 0 ? a : b;
                    decks.set(x, next[i]);
                    slots.set(x, sameCards(next[i], d1[i]) ? baseSlots.get(pi).get(x)
                            : GameSession.canonicalSlots(next[i]));
                    step[i] = swapString(cur[i], next[i]);
                    total[i] = swapString(d1[i], next[i]);
                }
                final int g0 = seat0 == a ? 0 : 1;          // pod-seat index (0 = a) of game seat 0
                final boolean[] boardedG = {!sameCards(next[g0], d1[g0]), !sameCards(next[1 - g0], d1[1 - g0])};
                // ---- the sideboard deviation: one seat, its other board, this game replayed ----
                final int i = ((spec[4] + pi + game) & 1);
                final int x = i == 0 ? a : b;
                final boolean pairThis = Math.floorMod(java.util.Objects.hash(pi, spec[4], game), PAIR_EVERY) == 0;
                // *** THE OTHER BOARD IS ONE SWAP AWAY: k+1 or k-1. *** What the head must get right is where to stop,
                // so the pair tests the boundary: its next-best swap ("swap") or dropping its weakest ("keep"), chosen
                // per game by a hash, never every swap undone at once. A seat at 0 can only go to 1; a seat with no
                // further candidate can only go down. board(..., forceK) takes the head's top forceK of the same
                // ranking, so the two boards differ by exactly that swap (and the lands rebuilt for them).
                Deck alt = next[i];
                boolean fewer = false;
                if (pairThis) {
                    fewer = k[i] > 0 && (java.util.Objects.hash(pi, spec[4], game, x) & 1) == 0;
                    if (!fewer) {
                        alt = nb.board(x, pod.pools.get(x), cur[i], ctx[i], new int[1], k[i] + 1);
                        fewer = k[i] > 0 && sameCards(alt, next[i]);
                    }
                    if (fewer) {
                        alt = nb.board(x, pod.pools.get(x), cur[i], ctx[i], new int[1], k[i] - 1);
                    }
                }
                Result rg = null;
                if (pairThis && !sameCards(alt, next[i])) {
                    boardDevN.incrementAndGet();
                    final String head = String.format("%s\t%d\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%s",
                            fewer ? "keep" : "swap", pi, set, x, i == 0 ? b : a, spec[4], game, shown[1 - i],
                            prevWon == x ? 1 : 0, step[i], swapString(cur[i], alt));
                    final int gsX = x == seat0 ? 0 : 1;
                    // A one-card board is invisible in most games (the card is never drawn), and a pair whose card
                    // is never drawn is two identical games. The library order is fixed before the game by the game
                    // seed, the game seat and the slot count (GameSession.applySlotLibraries), so where each slot lies
                    // is known without playing. Natural pairs search deals for one that puts a changed slot near the
                    // top and play it as dealt. The alternative is slot-held against the policy list, so the two games
                    // differ only by the board.
                    // *** THE PAIR'S POLICY GAME IS THE MATCH'S GAME. *** It has the match's decks and boards; only the
                    // deal was chosen. A separate plain game would add nothing the next boarding decision needs.
                    final String pairKey = mk + "#pair" + game;
                    OppEstimate.copyMatch(mk, pairKey);        // what the match knew before this game
                    final List<String> polSlots = new ArrayList<>(slots.get(x));
                    final List<String> altSlots = SlotDeals.substitute(polSlots, alt);
                    int[] specP = null;
                    for (int kd = 0; kd < SlotDeals.BOARD_TRIES && specP == null; kd++) {
                        final int[] sk = specG.clone();
                        sk[4] = specG[4] + kd * BOARD_DEAL_STEP;
                        BOARD_DEALS_TRIED.incrementAndGet();
                        if (SlotDeals.changedTopPos(c.seed + pi * 100003L + sk[4], gsX, polSlots, altSlots) < SlotDeals.BOARD_TOPN) {
                            specP = sk;
                            BOARD_DEALS_FOUND.incrementAndGet();
                        }
                    }
                    if (specP == null) {
                        OppEstimate.endMatch(pairKey);
                        synchronized (boardDevHow) {
                            boardDevHow[3]++;
                        }
                        boardDevs.row(head + "\tunplaced\t0\t0" + BOARD_H_BLANK);
                    } else {
                        final List<Deck> decksP = new ArrayList<>(decks);
                        final List<List<String>> slotsP = new ArrayList<>(slots);
                        slotsP.set(x, polSlots);
                        final List<Deck> decksR = new ArrayList<>(decks);
                        final List<List<String>> slotsR = new ArrayList<>(slots);
                        decksR.set(x, alt);
                        slotsR.set(x, altSlots);
                        // the policy deck's cards in the slots the boards disagree on: the deal was searched for them
                        final String[] searched = new String[2];
                        final java.util.StringJoiner sj = new java.util.StringJoiner(",");
                        for (int j = 0; j < polSlots.size(); j++) {
                            if (!polSlots.get(j).equals(altSlots.get(j))) {
                                sj.add(polSlots.get(j));
                            }
                        }
                        searched[gsX] = sj.toString();
                        final Result rp = playOne(c, "boardpol", specP, decksP, slotsP, boardedG,
                                new String[]{total[g0], total[1 - g0]}, mk, true, searched);
                        rg = rp;
                        // natural pairs: the other board can change nothing unless a changed slot was drawn
                        if (!changedSlotSeen(rp, gsX, polSlots, altSlots)) {
                            OppEstimate.endMatch(pairKey);
                            synchronized (boardDevHow) {
                                boardDevHow[2]++;
                            }
                            boardDevs.row(head + "\tunseen\t0\t0" + BOARD_H_BLANK);
                        } else {
                            // the alternative on its own thread: the match goes on from the policy game alone
                            final int[] specR = specP;
                            pool.submit(2, baseDur.getOrDefault(key(spec[0], spec[4]), 0.0), () -> {
                                final Result rr = playOne(c, "boardrep", specR, decksR, slotsR, null, null, pairKey,
                                        false, null);
                                OppEstimate.endMatch(pairKey);
                                final int td = rr.winner < 0 || rp.winner < 0 ? -1 : GameSession.divergenceTurn(rp.fp, rr.fp);
                                if (rr.winner < 0 || rp.winner < 0) {
                                    synchronized (boardDevHow) {
                                        boardDevHow[3]++;
                                    }
                                    boardDevs.row(head + "\tundecided\t0\t0" + BOARD_H_BLANK);
                                } else if (td < 0) {
                                    synchronized (boardDevHow) {
                                        boardDevHow[1]++;
                                    }
                                    boardDevs.row(head + "\tidentical\t0\t0" + BOARD_H_BLANK);
                                } else {
                                    // ALT minus POLICY for the deviating seat: the outcome, and the pilot's value
                                    // BOARD_GRADED_H turns after the games diverged.
                                    final double out = (rr.winner == gsX ? 1 : -1) - (rp.winner == gsX ? 1 : -1);
                                    final boolean tailOk = out == 0;   // the outcome says nothing: estimate from the last V
                                    final double graded = (rr.dec != null && rp.dec != null)
                                            ? DraftPilot.valueAtTail(rr.dec, gsX, td + BOARD_GRADED_H, rr.winner, tailOk)
                                              - DraftPilot.valueAtTail(rp.dec, gsX, td + BOARD_GRADED_H, rp.winner, tailOk)
                                            : out;
                                    synchronized (boardDevHow) {
                                        boardDevHow[0]++;
                                    }
                                    // the same label at other horizons, for choosing the horizon
                                    final StringBuilder hs = new StringBuilder("\t").append(td).append('\t').append(rp.turns)
                                            .append('\t').append(rr.turns);   // policy game, then the alternative
                                    for (final int h : BOARD_H_EXTRA) {
                                        hs.append('\t').append(String.format("%.6f", (rr.dec != null && rp.dec != null)
                                                ? DraftPilot.valueAtTail(rr.dec, gsX, td + h, rr.winner, tailOk)
                                                  - DraftPilot.valueAtTail(rp.dec, gsX, td + h, rp.winner, tailOk)
                                                : out));
                                    }
                                    boardDevs.row(head + String.format("\tscored\t%.6f\t%.6f", graded, out) + hs);
                                }
                            });
                        }
                    }
                }
                if (rg == null) {
                    if (game == 3) {
                        break;          // nothing follows game 3, and without a pair it would teach nothing
                    }
                    rg = playOne(c, "post", specG, decks, slots, boardedG,
                            new String[]{total[g0], total[1 - g0]}, mk, true, null);
                }
                postPlayed.incrementAndGet();
                if (k[0] > 0 || k[1] > 0) {
                    postBoarded.incrementAndGet();
                }
                final int wonG = rg.winner < 0 ? -1 : (rg.winner == 0 ? seat0 : (seat0 == a ? b : a));
                boardGames.row(String.format("%d\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%s\t%d\t%d", pi, set, a, b,
                        spec[4], game, prevWon, shown[0], shown[1], step[0], step[1], wonG, rg.turns));
                // *** GAME 3 FOLLOWS A 2-0 TOO. *** The point is the boarding decision, and whether it is reached must
                // not depend on how game 2 went, which the game-2 board changed. Its inputs (what was shown, the last
                // result, the decider) describe a 1-1 game 3 either way.
                if (wonG < 0) {
                    break;                                   // undecided: no loser to put on the play
                }
                if (rg.shown != null) {
                    shown[g0] |= rg.shown[0];
                    shown[1 - g0] |= rg.shown[1];
                }
                prevWon = wonG;
                cur = next;
            }
            OppEstimate.endMatch(mk);
        });

        // *** EVERY GAME IS RECORDED AS IT FINISHES, SO A KILL RESUMES HERE (ResumeLog -- read its header). ***
        final ResumeLog.Log rlog = ResumeLog.load();
        // Per-game timings on disk as each game ends (GameTimes.stream). A resumed step appends to the killed run's
        // table: its restored games are not played again, so their lines exist only there. A game the kill caught
        // between its line and its resume record plays again and has two lines, each a real play.
        final String timesOut = Job.str("rolloutout", "");
        if (!timesOut.isEmpty()) {
            GameTimes.stream(Paths.get(timesOut + ".games.tsv"), !rlog.isEmpty());
        }
        final java.util.Set<Long> donePairs = new java.util.HashSet<>();
        final java.util.Set<Long> skipBase = new java.util.HashSet<>();
        // Recorded pair decisions, by the deviation they belong to: applied the moment that deviation is rebuilt,
        // which is why a resumed run needs no phase barrier -- the pool stays exactly as unbarriered as a fresh one.
        final Map<Long, List<ResumeLog.Pair>> pairsByDev = new java.util.HashMap<>();
        final java.util.Set<Integer> rebuilt = new java.util.TreeSet<>();   // pods with records for other decks
        final int[] dropped = {0, 0};                                     // base games, pair decisions
        if (!rlog.isEmpty()) {
            final Map<Long, int[]> specByKey = new java.util.HashMap<>();
            for (final int[] spec : specs) {
                specByKey.put(key(spec[0], spec[4]), spec);
            }
            // A base game whose FULL result was recorded is never re-run: its fingerprint, decision trace and
            // exposure mask come back off the sidecar, which is everything a replay is scored against.
            for (final Map.Entry<Long, ResumeLog.Full> e : rlog.fulls.entrySet()) {
                final int[] spec = specByKey.get(e.getKey());
                if (spec == null) {
                    continue;                  // not a game this configuration plays
                }
                final ResumeLog.Full f = e.getValue();
                if (f.decks != podDecks[spec[0]]) {
                    rebuilt.add(spec[0]);      // played with other decks (or unrecorded ones): play it again
                    dropped[0]++;
                    continue;
                }
                final Result r = new Result();
                r.winner = f.winner;
                r.turns = f.turns;
                r.fp = f.fp;
                r.dec = f.dec;
                r.seen = f.seen;
                r.shown = f.shown;
                base.put(e.getKey(), r);
                skipBase.add(e.getKey());
                // *** A RESTORED BASE GAME STILL OWES ITS MATCH. *** Games 2 and 3 start only when game 1 finishes,
                // so a base game that is not replayed must start them here, from what its record kept: the winner,
                // the colours each seat showed, and the evidence game 1 gave the opponent estimate.
                if (BOARD && spec[0] < ROLLOUT_PODS && (r.winner == 0 || r.winner == 1)) {
                    matchesOwed.incrementAndGet();
                    if (r.shown != null) {
                        OppEstimate.restoreMatch(matchKey(c, spec[0], spec[4]), f.matchEvidence);
                        matchesStarted.incrementAndGet();
                        postBoard.accept(spec, r);
                    }
                }
                podDone.get(spec[0]).add(spec);   // so the deviations still to be built pair against it
            }
            for (final ResumeLog.Pair q : rlog.pairs) {
                if (q.pod < 0 || q.pod >= P || q.decks != podDecks[q.pod]) {
                    if (q.pod >= 0 && q.pod < P) {
                        rebuilt.add(q.pod);
                    }
                    dropped[1]++;
                    continue;                  // a decision about other decks' deviations: decided again
                }
                donePairs.add(pairKey(q.pod, q.gi, q.seat, q.idx));
                pairsByDev.computeIfAbsent(devKey(q.pod, q.seat, q.idx), k -> new ArrayList<>()).add(q);
            }
            System.out.printf("ROLLOUT resume: %,d base games restored in full (%,d on record), %,d pair "
                            + "decisions restored (%,d on record) -> %,d of %,d base games skipped%n",
                    skipBase.size(), rlog.fulls.size(), donePairs.size(), rlog.pairs.size(), skipBase.size(),
                    specs.size());
            System.out.printf("ROLLOUT resume: %,d base games and %,d pair decisions on record were played with "
                    + "other decks than the rebuilt pods'%s -> dropped, played again%n", dropped[0], dropped[1],
                    rebuilt.isEmpty() ? "" : " (pods " + rebuilt + ")");
        }
        if (ResumeLog.path() != null) {
            final long[] kept = DrawLog.retain(gid -> {
                final String[] f = gid.split("-");
                if (!gid.startsWith("ro-")) {
                    return true;               // not a rollout game: nothing here replays it
                }
                try {
                    return f.length == 4 && skipBase.contains(key(Integer.parseInt(f[1]), Integer.parseInt(f[3])));
                } catch (NumberFormatException e) {
                    Failures.fail("DraftRollout.drawLogRetain", e);
                    return false;
                }
            });
            if (kept[0] + kept[1] > 0) {
                System.out.printf("ROLLOUT resume: draw log keeps %,d rows of restored games, drops %,d of games "
                        + "played again%n", kept[0], kept[1]);
            }
        }

        // A replay, if its base game is decided and the change could be seen in it. Called under podLock[d.pod].
        final java.util.function.BiConsumer<Dev, int[]> maybeReplay = (d, spec) -> {
            if (donePairs.contains(pairKey(d.pod, spec[4], d.seat, d.idx))) {
                return;                                       // this decision is already on record
            }
            final Result bres = base.get(key(spec[0], spec[4]));
            if (bres == null || !SelfPlay.decided(bres.winner)) {
                skippedUndecided.incrementAndGet();           // no base game with a result: no pair to form
                ResumeLog.pair(d.pod, spec[4], d.seat, d.idx, "d", 0, 0, 0, 0, 0, podDecks[d.pod]);
                return;
            }
            // A replay whose changed slots were never exposed in its base game (never left the library; no search) IS
            // its base game, so it is not played. The pilot's open-decklist view can in principle move a decision
            // without the card being drawn; that is judged negligible (user decision).
            if (!"self".equals(d.kind) && !changeCanBeSeen(d, spec, bres, baseSlots.get(d.pod))) {
                skippedUnseen.incrementAndGet();
                ResumeLog.pair(d.pod, spec[4], d.seat, d.idx, "u", 0, 0, 0, 0, 0, podDecks[d.pod]);
                return;
            }
            replaysPlayed.incrementAndGet();
            pool.submit(2, baseDur.getOrDefault(key(spec[0], spec[4]), 0.0), () -> {
                final DraftPlay.Pod pod = pods.get(d.pod);
                final List<Deck> decks = new ArrayList<>(pod.decks);
                final List<List<String>> slots = new ArrayList<>(baseSlots.get(d.pod));
                decks.set(d.seat, d.deck);
                slots.set(d.seat, d.slots);
                for (Map.Entry<Integer, Deck> e : d.field.entrySet()) {
                    decks.set(e.getKey(), e.getValue());
                    slots.set(e.getKey(), d.fieldSlots.get(e.getKey()));
                }
                final Result r = playOne(c, "replay", spec, decks, slots);
                synchronized (lock) {
                    final double a0 = d.advSum;
                    final double o0 = d.advOutSum;
                    final int p0 = d.pairs;
                    final int i0 = identical[0];
                    final int u0 = undecided[0];
                    scoreReplay(d, spec, bres, r, identical, undecided);
                    ResumeLog.pair(d.pod, spec[4], d.seat, d.idx, d.pairs > p0 ? "s" : "i",
                            d.advSum - a0, d.advOutSum - o0, d.pairs - p0,
                            identical[0] - i0, undecided[0] - u0, podDecks[d.pod]);
                }
            });
        };
        final java.util.function.BiPredicate<Dev, int[]> involves =
                (d, spec) -> spec[0] == d.pod && (spec[1] == d.seat || spec[2] == d.seat);

        // ---- 0: deviation construction ----
        for (int pi = 0; pi < Math.min(P, ROLLOUT_PODS); pi++) {
            for (int s = 0; s < S; s++) {
                final int fpi = pi;
                final int fs2 = s;
                pool.submit(0, 0.0, () -> {
                    final List<Dev> ds;
                    try {
                        ds = deviationsFor(c, pods.get(fpi), fpi, fs2, baseSlots.get(fpi));
                    } catch (Exception e) {
                        throw new RuntimeException("deviations of pod " + fpi + " seat " + fs2, e);
                    }
                    for (int i = 0; i < ds.size(); i++) {
                        ds.get(i).idx = i;
                    }
                    synchronized (podLock[fpi]) {
                        for (final Dev d : ds) {
                            final List<ResumeLog.Pair> rec = pairsByDev.get(devKey(d.pod, d.seat, d.idx));
                            for (int k = 0; rec != null && k < rec.size(); k++) {
                                final ResumeLog.Pair q = rec.get(k);
                                if ("u".equals(q.how)) {
                                    skippedUnseen.incrementAndGet();
                                } else if ("d".equals(q.how)) {
                                    skippedUndecided.incrementAndGet();
                                } else {
                                    replaysPlayed.incrementAndGet();
                                    d.advSum += q.adv;
                                    d.advOutSum += q.advOut;
                                    d.pairs += q.pairs;
                                    synchronized (lock) {
                                        identical[0] += q.identical;
                                        undecided[0] += q.undecided;
                                    }
                                }
                            }
                        }
                        devsBy[fpi][fs2] = ds;
                        podDevs.get(fpi).addAll(ds);
                        for (Dev d : ds) {
                            for (int[] spec : podDone.get(fpi)) {
                                if (involves.test(d, spec)) {
                                    maybeReplay.accept(d, spec);
                                }
                            }
                        }
                    }
                    devsDoneNs.accumulateAndGet(System.nanoTime() - t0, Math::max);
                });
            }
        }
        // ---- 1 / 3: base games ----
        for (int[] spec : specs) {
            if (skipBase.contains(ResumeLog.Log.key(spec[0], spec[4]))) {
                continue;
            }
            pool.submit(spec[0] < ROLLOUT_PODS ? 1 : 3, 0.0, () -> {
                final long tb = System.nanoTime();
                final DraftPlay.Pod pod = pods.get(spec[0]);
                final boolean opens = BOARD && spec[0] < ROLLOUT_PODS;
                final Result r = opens
                        ? playOne(c, "base", spec, pod.decks, baseSlots.get(spec[0]), null, null,
                                matchKey(c, spec[0], spec[4]), true, null)
                        : playOne(c, "base", spec, pod.decks, baseSlots.get(spec[0]));
                base.put(key(spec[0], spec[4]), r);
                ResumeLog.base(spec[0], spec[4], r.winner, podDecks[spec[0]]);
                ResumeLog.baseFull(spec[0], spec[4], r.winner, r.turns, r.fp, r.dec, r.seen, r.shown,
                        r.matchEvidence, podDecks[spec[0]]);
                baseDur.put(key(spec[0], spec[4]), (System.nanoTime() - tb) / 1e9);
                lastBaseNs.accumulateAndGet(System.nanoTime() - t0, Math::max);
                if (BOARD && spec[0] < ROLLOUT_PODS && (r.winner == 0 || r.winner == 1)) {
                    matchesOwed.incrementAndGet();
                }
                if (BOARD && spec[0] < ROLLOUT_PODS && r.shown != null && (r.winner == 0 || r.winner == 1)) {
                    matchesStarted.incrementAndGet();
                    postBoard.accept(spec, r);
                } else if (BOARD && spec[0] < ROLLOUT_PODS) {
                    OppEstimate.endMatch(matchKey(c, spec[0], spec[4]));     // no match follows this game
                }
                synchronized (podLock[spec[0]]) {
                    podDone.get(spec[0]).add(spec);
                    for (Dev d : podDevs.get(spec[0])) {
                        if (involves.test(d, spec)) {
                            maybeReplay.accept(d, spec);
                        }
                    }
                }
            });
        }
        // *** PROGRESS ON A CLOCK. *** Between the resume lines and the summary the step prints nothing of its own, so
        // without this a stalled step and a slow one look the same. Printing only; it reads counters the games bump.
        final Thread clock = new Thread(() -> {
            try {
                while (true) {
                    Thread.sleep(60_000L);
                    System.out.printf("ROLLOUT progress: %.0f s, base games %,d of %,d (%,d restored), %,d replays "
                                    + "played, %,d postboard games%n", (System.nanoTime() - t0) / 1e9, base.size(),
                            specs.size(), skipBase.size(), replaysPlayed.get(), postPlayed.get());
                    System.out.flush();
                }
            } catch (InterruptedException e) {
                // the step is done
            }
        }, "az-rollout-progress");
        clock.setDaemon(true);
        clock.start();
        pool.await();
        clock.interrupt();

        for (int[] spec : specs) {
            final Result r = base.get(key(spec[0], spec[4]));
            final DraftPlay.Pod pod = pods.get(spec[0]);
            pod.games++;                       // a base game: the pod readout's denominator (DraftPlay.Pod.games)
            if (r == null || !SelfPlay.decided(r.winner)) {
                pod.unfinished++;
                continue;
            }
            pod.played[spec[1]]++;
            pod.played[spec[2]]++;
            if (r.winner == SelfPlay.ROLL_DRAW) {
                pod.wins[spec[1]] += 0.5;                     // a draw: half a win to each seat
                pod.wins[spec[2]] += 0.5;
                continue;
            }
            final boolean aOnPlay = (spec[3] % 2) == 0;
            final int won = r.winner == 0 ? (aOnPlay ? spec[1] : spec[2]) : (aOnPlay ? spec[2] : spec[1]);
            pod.wins[won]++;
        }
        final List<Dev> devs = new ArrayList<>();
        for (int pi = 0; pi < P; pi++) {
            for (int s = 0; s < S; s++) {
                if (devsBy[pi][s] != null) {
                    devs.addAll(devsBy[pi][s]);
                }
            }
        }
        if (BOARD && matchesStarted.get() != matchesOwed.get()) {
            // a short generation's pairs are a biased remnant, not a sample: never hand them to a trainer
            throw new IllegalStateException(String.format("ROLLOUT BOARD: %,d decided base games owed a match, %,d "
                    + "started (restored games recorded without their match block cannot start one)",
                    matchesOwed.get(), matchesStarted.get()));
        }
        if (BOARD) {
            System.out.printf("ROLLOUT BOARD: %,d postboard games (2 and 3) played, %,d with a boarded deck; %,d sideboard deviations: "
                            + "%,d scored, %,d identical, %,d unseen, %,d undecided or unplaced%n", postPlayed.get(),
                    postBoarded.get(), boardDevN.get(), boardDevHow[0], boardDevHow[1], boardDevHow[2],
                    boardDevHow[3]);
            System.out.printf("ROLLOUT BOARD: natural pairs placed a changed slot in the top %d on %,d of %,d searched deals%n",
                    SlotDeals.BOARD_TOPN, BOARD_DEALS_FOUND.get(), BOARD_DEALS_TRIED.get());
        }
        System.out.println(OppEstimate.memoReadout());
        System.out.println(Net.libReuseReadout());
        System.out.println(GpuClient.readout());
        System.out.printf("ROLLOUT base: %d games, the last done at %.0f s (one pool: deviations built by %.0f s)%n",
                specs.size(), lastBaseNs.get() / 1e9, devsDoneNs.get() / 1e9);
        System.out.printf("ROLLOUT deviations: %d (%s)%n", devs.size(), countKinds(devs));
        System.out.println(CombatSolver.readout());
        System.out.print(CombatRollout.report());
        final int rspecs = replaysPlayed.get();
        final int skippedU = skippedUnseen.get();
        final int skippedD = skippedUndecided.get();
        final String out = Job.str("rolloutout", "");
        final StringBuilder sb = new StringBuilder("kind\tpod\tseat\tpick\talt\tgreedy\tpairs\tadv\tadv_outcome\tpairs_h"
                + java.util.Arrays.stream(BOARD_H_EXTRA).mapToObj(h -> "\tadv_h" + h)
                        .collect(java.util.stream.Collectors.joining()) + "\n");
        int informative = 0;
        for (Dev d : devs) {
            final double adv = d.pairs > 0 ? d.advSum / d.pairs : 0.0;
            final double advOut = d.pairs > 0 ? d.advOutSum / d.pairs : 0.0;
            informative += d.pairs;
            if (!d.io.isEmpty()) {
                for (int[] p : d.io) {
                    sb.append(String.format("%s\t%d\t%d\t%d\t%d\t%d\t%d\t%.6f\t%.6f", d.kind, d.pod, d.seat, d.pick,
                            p[0], p[1], d.pairs, adv, advOut)).append(horizonCols(d)).append('\n');
                }
                continue;
            }
            sb.append(String.format("%s\t%d\t%d\t%d\t%d\t%d\t%d\t%.6f\t%.6f", d.kind, d.pod, d.seat, d.pick,
                    d.alt, d.greedy, d.pairs, adv, advOut)).append(horizonCols(d)).append('\n');
        }
        if (!out.isEmpty()) {
            GameTimes.write(Paths.get(out + ".games.tsv"));
            final Path p = Paths.get(out);
            if (p.getParent() != null) {
                Files.createDirectories(p.getParent());
            }
            Files.writeString(p, sb.toString(), StandardCharsets.UTF_8);
        }
        System.out.printf("ROLLOUT replays: %d games, %d identical to base (uninformative), %d undecided, %d "
                        + "informative pairs over %d deviations -> %s  [%.0f s total, slot mismatches %d; of the "
                        + "identical, %d NOT PLAYED: no changed card in the top 7, or top 15 without a mulligan; %d skipped: base "
                        + "undecided; pick field: %d deviations changed other seats' decks; time draws at -Daz.drawsec %d, "
                        + "scored as draws]%n",
                rspecs + skippedU, identical[0] + skippedU, undecided[0] + skippedD,
                informative, devs.size(), out.isEmpty() ? "(no file)" : out,
                (System.nanoTime() - t0) / 1e9, GameSession.SLOT_MISMATCH.get(), skippedU, skippedD,
                devs.stream().filter(x -> !x.field.isEmpty()).count(), TIME_DRAWS.get());
    }

    /** Rollout games still running at -Daz.drawsec, scored as draws (SelfPlay.outcomeOf). */
    static final java.util.concurrent.atomic.AtomicLong TIME_DRAWS = new java.util.concurrent.atomic.AtomicLong();


    /** (pod, seat, deviation) packed: names one deviation across runs, since deviationsFor is deterministic. */
    private static long devKey(int pod, int seat, int idx) {
        return ((long) pod << 40) | ((long) seat << 36) | idx;
    }

    /** (pod, game, seat, deviation) packed: the identity of one replay DECISION, recorded and resumed. */
    private static long pairKey(int pod, int gi, int seat, int idx) {
        return ((long) pod << 40) | ((long) seat << 36) | ((long) idx << 20) | (gi & 0xFFFFFL);
    }

    /** One replay against its base game: exactly-identical games are uninformative; the rest add a pair. */
    private static void scoreReplay(Dev d, int[] spec, Result b, Result r, int[] identical, int[] undecided) {
        if (b == null || !SelfPlay.decided(b.winner) || !SelfPlay.decided(r.winner)) {
            undecided[0]++;
            return;
        }
        if (GameSession.divergenceTurn(b.fp, r.fp) < 0) {
            identical[0]++;                      // the same game: exactly 0, not informative
            return;
        }
        final boolean aOnPlay = (spec[3] % 2) == 0;
        final int seat0 = aOnPlay ? spec[1] : spec[2];            // who sat in game seat 0
        final int mySeatInGame = seat0 == d.seat ? 0 : 1;
        final double out = SelfPlay.scoreFor(r.winner, mySeatInGame) - SelfPlay.scoreFor(b.winner, mySeatInGame);
        // GRADED: the deviating seat's own value head GRADED_H turns after the paths diverged, replay minus
        // base (the game's outcome if it ended first) -- nonzero for a deviation that shifts a game without
        // flipping it. Outcome-only when Forge pilots (no value head).
        final int td = GameSession.divergenceTurn(b.fp, r.fp);
        if ("self".equals(d.kind) && b.ev != null && r.ev != null) {
            int k = 0;
            while (k < b.ev.size() && k < r.ev.size() && b.ev.get(k).equals(r.ev.get(k))) {
                k++;
            }
            System.out.printf("[fplog] SELF DIVERGED pod %d seat %d gi %d at turn %d, event %d of %d/%d%n"
                    + "   base  : %s%n   replay: %s%n", d.pod, d.seat, spec[4], td, k, b.ev.size(), r.ev.size(),
                    b.ev.subList(Math.max(0, k - 6), Math.min(b.ev.size(), k + 14)),
                    r.ev.subList(Math.max(0, k - 6), Math.min(r.ev.size(), k + 14)));
        }
        final boolean tailOk = out == 0;   // the outcome says nothing: estimate from the last V
        final double graded = (r.dec != null && b.dec != null)
                ? DraftPilot.valueAtTail(r.dec, mySeatInGame, td + GRADED_H, r.winner, tailOk)
                  - DraftPilot.valueAtTail(b.dec, mySeatInGame, td + GRADED_H, b.winner, tailOk)
                : out;
        d.pairs++;
        d.advSum += graded;
        for (int i = 0; i < BOARD_H_EXTRA.length; i++) {
            d.advH[i] += (r.dec != null && b.dec != null)
                    ? DraftPilot.valueAtTail(r.dec, mySeatInGame, td + BOARD_H_EXTRA[i], r.winner, tailOk)
                      - DraftPilot.valueAtTail(b.dec, mySeatInGame, td + BOARD_H_EXTRA[i], b.winner, tailOk)
                    : out;
        }
        d.pairsH++;
        d.advOutSum += out;
    }

    /** Did the policy game of a sideboard pair draw any slot where the two boards' libraries differ? No slot record:
     *  assume it did. */
    private static boolean changedSlotSeen(Result rp, int gs, List<String> polSlots, List<String> altSlots) {
        return SlotDeals.changedSlotSeen(rp.seen == null ? null : rp.seen[gs], polSlots, altSlots);
    }

    /** The deviation's pair count for the horizon columns, then its mean label at each logged horizon. */
    private static String horizonCols(Dev d) {
        final StringBuilder h = new StringBuilder("\t").append(d.pairsH);
        for (final double v : d.advH) {
            h.append('\t').append(String.format("%.6f", d.pairsH > 0 ? v / d.pairsH : 0.0));
        }
        return h.toString();
    }

    /** Can this replay differ from its base game? Only if some CHANGED slot (the deviating seat's, or a changed
     *  opponent's) was exposed in the base game on that seat's side. No slot mapping -> assume it can. */
    private static boolean changeCanBeSeen(Dev d, int[] spec, Result b, List<List<String>> podSlots) {
        final boolean aOnPlay = (spec[3] % 2) == 0;
        final int p0 = aOnPlay ? spec[1] : spec[2];
        final int p1 = aOnPlay ? spec[2] : spec[1];
        for (int gs = 0; gs < 2; gs++) {
            final int podSeat = gs == 0 ? p0 : p1;
            final List<String> now = podSeat == d.seat ? d.slots : d.fieldSlots.get(podSeat);
            if (now == null) {
                continue;                                  // this side's deck is unchanged
            }
            if (b.seen == null || b.seen[gs] == null || b.seen[gs].length != now.size()) {
                return true;
            }
            final List<String> was = podSlots.get(podSeat);
            for (int i = 0; i < now.size(); i++) {
                if (!was.get(i).equals(now.get(i)) && b.seen[gs][i]) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * A pod's DECK FINGERPRINT: 64-bit FNV-1a over every seat's canonical main-deck slots and its sorted sideboard,
     * in seat order. Never 0, which a resume record reads as "no fingerprint recorded". The sideboard is in it
     * because a deviation swaps benched cards in, so the same main deck over a different pool is a different set
     * of deviations, and a recorded decision index would name another one.
     */
    static long podFingerprint(List<List<String>> slots, List<Deck> decks) {
        long h = 0xcbf29ce484222325L;
        for (int s = 0; s < slots.size(); s++) {
            final List<String> side = new ArrayList<>();
            final forge.deck.CardPool sb = s < decks.size() && decks.get(s) != null
                    ? decks.get(s).get(forge.deck.DeckSection.Sideboard) : null;
            if (sb != null) {
                for (final PaperCard pc : sb.toFlatList()) {
                    side.add(pc.getName());
                }
            }
            Collections.sort(side);
            for (final List<String> part : List.of(slots.get(s), side)) {
                for (final String card : part) {
                    for (int i = 0; i < card.length(); i++) {
                        h = (h ^ card.charAt(i)) * 0x100000001b3L;
                    }
                    h = (h ^ 0x1F) * 0x100000001b3L;         // card separator
                }
                h = (h ^ 0x1E) * 0x100000001b3L;             // section separator
            }
        }
        return h == 0 ? 1 : h;
    }

    private static long key(int pod, int gi) {
        return ((long) pod << 32) | (gi & 0xffffffffL);
    }

    private static String countKinds(List<Dev> devs) {
        final Map<String, Integer> m = new java.util.TreeMap<>();
        for (Dev d : devs) {
            m.merge(d.kind, 1, Integer::sum);
        }
        return m.toString();
    }

    /** One game: spec {pod, a, b, g, gi}; seats alternate by g as DraftPlay's round robin; seeded per game. */
    private static Result playOne(Ctx c, String phase, int[] spec, List<Deck> decks, List<List<String>> slots) {
        return playOne(c, phase, spec, decks, slots, null, null, null, false, null);
    }

    private static Result playOne(Ctx c, String phase, int[] spec, List<Deck> decks, List<List<String>> slots,
                                  boolean[] boarded, String[] swaps) {
        return playOne(c, phase, spec, decks, slots, boarded, swaps, null, false, null);
    }

    /** The match key a rollout pod's best-of-3 carries its evidence under (OppEstimate's match carry). */
    private static String matchKey(Ctx c, int pod, int gi) {
        return "ro" + pod + "-" + gi + "-" + c.seed;
    }

    /** {@code boarded}/{@code swaps} (per GAME seat) given: a postboard game, drawn into the postboard draw log. */
    /**
     * {@code matchKey} non-null: this game is part of a best-of-3 MATCH. Its estimate of the opponent starts from what
     * the match's earlier games revealed (OppEstimate.expectMatch), and with {@code stash} what this game reveals is
     * added for the games after it. A counterfactual (a forced sideboard pair) reads a frozen copy and never stashes.
     */
    private static Result playOne(Ctx c, String phase, int[] spec, List<Deck> decks, List<List<String>> slots,
                                  boolean[] boarded, String[] swaps, String matchKey, boolean stash,
                                  String[] searched) {
        final boolean[] bothForge = {true, true};
        final int a = spec[1];
        final int b = spec[2];
        final boolean aOnPlay = (spec[3] % 2) == 0;
        final int p0 = aOnPlay ? a : b;
        final int p1 = aOnPlay ? b : a;
        final Result r = new Result();
        GameSession s = null;
        final long tg = System.nanoTime();
        // A postboard game and the two games of its forced pair share a seed and run side by side: each needs its own
        // session id, because the match carry is bound per session.
        final String gid = "ro-" + spec[0] + "-" + a + "v" + b + "-" + spec[4]
                + ("base".equals(phase) || "replay".equals(phase) ? "" : "-" + phase);
        final long gseed = c.seed + spec[0] * 100003L + spec[4];
        String slowDecks = "pod" + spec[0] + " seats " + p0 + "," + p1 + ("replay".equals(phase) ? " (deviated)" : "");
        // every line this game prints names it (LogTag.where): the token after "onlygames=" replays it alone
        SelfPlay.GAME_LABEL.set(phase + " " + gid + " onlygames=" + spec[0] + ":" + spec[4]);
        try {
            if (matchKey != null) {
                OppEstimate.expectMatch(gid, matchKey);
            }
            final DraftPilot pilot = DraftPlay.PILOT;
            s = pilot == null
                    ? GameSession.create(gid, decks.get(p0), decks.get(p1), bothForge, gseed,
                            slots.get(p0), slots.get(p1))
                    : pilot.start(gid, decks.get(p0), decks.get(p1), new boolean[]{false, false}, gseed,
                            slots.get(p0), slots.get(p1));
            // self-play's rules for how a game ends (SelfPlay.outcomeOf): a proven lock is a draw when it locks, a game
            // still running at -Daz.drawsec is a time draw, one still running at the cap is offered declareStalemate
            final long slow = GameTimes.SLOW_MS;
            final long cap = DraftPlay.GAME_TIMEOUT_MS;
            final long drawAt = SelfPlay.DRAW_MS > 0 && SelfPlay.DRAW_MS < cap ? SelfPlay.DRAW_MS : cap;
            boolean over;
            if (slow > 0 && slow < drawAt) {
                over = s.awaitOverOrStalemate(slow);
                if (!over && !s.isDrawn()) {
                    slowDecks = GameTimes.saveDecks(phase + "_" + gid, decks.get(p0), decks.get(p1));
                    GameTimes.dumpSlow(s, phase + " " + gid, slow, -1, gseed, slowDecks);
                    over = s.awaitOverOrStalemate(drawAt - slow);
                }
            } else {
                over = s.awaitOverOrStalemate(drawAt);
            }
            if (!over && !s.isDrawn() && drawAt < cap && s.declareTimeDraw()) {
                TIME_DRAWS.incrementAndGet();
            }
            r.winner = SelfPlay.outcomeOf(s, over);
            if (!over) {
                s.abandon();
            }
            r.turns = s.turnNumber();
            r.fp = s.turnFingerprints();
            r.seen = s.slotExposure();
            r.ev = s.fpEvents;
            if (pilot != null) {
                r.dec = pilot.lastDecisions();
            }
            if (stash && matchKey != null) {
                OppEstimate.stashMatch(s.gameForMatch());
                r.matchEvidence = OppEstimate.evidenceOf(s.gameForMatch());
            }
            if (BOARD && ("base".equals(phase) || "post".equals(phase) || "boardpol".equals(phase))) {
                final forge.game.Game g = s.gameForMatch();
                if (g != null) {
                    r.shown = new int[2];
                    for (int gs = 0; gs < 2; gs++) {
                        r.shown[gs] = DraftPlay.coloursOf(OppEstimate.publicSoFar(g, g.getRegisteredPlayers().get(gs)));
                    }
                }
            }
        } catch (Exception e) {
            Failures.fail("DraftRollout.playOne", e);
            System.out.println("[rollout] game " + java.util.Arrays.toString(spec) + " threw: " + e);
        }
        GameTimes.record(phase, gid, tg, System.nanoTime(), r.turns, r.dec == null ? -1 : r.dec.length, r.winner,
                gseed, slowDecks);
        // WIN WHEN DRAWN from the draft step too -- more games a generation than the pilot step,
        // and this is the signal with enough data per card to rank them at all.
        //
        // *** BASE GAMES ONLY. *** A replay is a DELIBERATELY PERTURBED deck: the population it
        // samples is "decks with one card swapped by the deviation sampler", not decks anyone would
        // build, and the sampler is now aimed rather than uniform -- so including replays would
        // feed the statistic exactly the decks we chose to be suspicious of.
        if ("base".equals(phase) && s != null) {
            // *** POD AND SEAT, NOT THE DECK'S NAME. *** Forge names these "net-seat-N", which is
            // the same string in all 48 pods -- the within-deck baseline would then pool every
            // seat-N deck in the generation, collapse to the global average, and silently stop
            // controlling for deck quality, which is the only thing it is there to do.
            DrawLog.record(s, gid, r.winner, "pod" + spec[0] + "s" + p0, "pod" + spec[0] + "s" + p1);
        }
        // the match's postboard games: a plain one, or a sideboard pair's policy game (never its alternative, a
        // deliberately perturbed deck, for the reason replays stay out of the draw log)
        if (("post".equals(phase) || "boardpol".equals(phase)) && s != null && boarded != null) {
            DrawLog.recordPost(s, gid, r.winner, "pod" + spec[0] + "s" + p0, "pod" + spec[0] + "s" + p1,
                    boarded, swaps, searched);
        }
        return r;
    }

    /**
     * A fixed pool whose queue is ordered by (class, longer expected duration first, submission order). Tasks may
     * submit tasks; {@link #await} returns when none are outstanding, and rethrows the first task failure.
     */
    private static final class WorkPool {
        private static final java.util.concurrent.atomic.AtomicLong SEQ = new java.util.concurrent.atomic.AtomicLong();
        private final java.util.concurrent.ThreadPoolExecutor ex;
        private final java.util.concurrent.atomic.AtomicInteger outstanding = new java.util.concurrent.atomic.AtomicInteger();
        private final Object done = new Object();
        private volatile Throwable error;

        private static final class Task implements Runnable, Comparable<Task> {
            final int cls;
            final double expect;
            final long seq = SEQ.getAndIncrement();
            final Runnable body;

            Task(int cls, double expect, Runnable body) {
                this.cls = cls;
                this.expect = expect;
                this.body = body;
            }

            @Override
            public void run() {
                body.run();
            }

            @Override
            public int compareTo(Task o) {
                if (cls != o.cls) {
                    return Integer.compare(cls, o.cls);
                }
                if (expect != o.expect) {
                    return Double.compare(o.expect, expect);
                }
                return Long.compare(seq, o.seq);
            }
        }

        WorkPool(int threads) {
            // *** DAEMON THREADS, SO A LEAKED POOL CANNOT HANG THE JVM. *** These workers used to be
            // non-daemon: any path that skipped shutdown() left twelve of them parked in getTask()
            // forever, DestroyJavaVM waiting behind them, and the loop blocked on a process that would
            // never exit. It read as a hang and cost two nights before a
            // jstack showed it was really an exception plus a missed shutdown. Shutdown is still correct
            // and still called below -- this only makes forgetting it survivable instead of fatal.
            ex = new java.util.concurrent.ThreadPoolExecutor(threads, threads, 0L,
                    java.util.concurrent.TimeUnit.MILLISECONDS, new java.util.concurrent.PriorityBlockingQueue<>(),
                    r -> {
                        final Thread t = new Thread(r);
                        t.setDaemon(true);
                        return t;
                    });
            ex.prestartAllCoreThreads();                   // every task goes through the ordered queue
        }

        void submit(int cls, double expect, Runnable r) {
            outstanding.incrementAndGet();
            ex.execute(new Task(cls, expect, () -> {
                try {
                    if (error == null) {
                        r.run();
                    }
                } catch (Throwable t) {
                    Failures.fail("DraftRollout.poolTask", t);
                    if (error == null) {
                        error = t;
                    }
                    System.out.println("[rollout-pool] task failed: " + t);
                    t.printStackTrace(System.out);
                } finally {
                    if (outstanding.decrementAndGet() == 0) {
                        synchronized (done) {
                            done.notifyAll();
                        }
                    }
                }
            }));
        }

        /** Wait for everything submitted so far, keeping the pool usable (await() ends it). */
        void drain() throws Exception {
            synchronized (done) {
                while (outstanding.get() > 0) {
                    done.wait(1000);
                }
            }
            if (error != null) {
                throw new RuntimeException("a rollout task failed", error);
            }
        }

        void await() throws Exception {
            // drain() THROWS when a task failed, which used to skip the shutdown below entirely.
            // The pool must go down on every exit path, failure included.
            try {
                drain();
            } finally {
                ex.shutdown();
            }
            if (error != null) {
                throw new RuntimeException("a rollout task failed", error);
            }
        }
    }

    // ------------------------------------------------------------------ deviations of one seat

    private static List<Dev> deviationsFor(Ctx c, DraftPlay.Pod pod, int pi, int s, List<List<String>> podSlots)
            throws Exception {
        final List<String> slots0 = podSlots.get(s);
        final List<Dev> out = new ArrayList<>();
        final Random rng = new Random(c.seed * 31 + pi * 1_000_003L + s * 7919L);
        final DraftUniverse u = c.universes[pod.setIndex];
        final Deck baseDeck = pod.decks.get(s);
        final NetBuilder.Trace tr = pod.builder == null ? null : pod.builder.traces.get(s);
        if (kind("pick")) {
            final List<Pick> mine = new ArrayList<>();
            synchronized (pod.picks) {
                for (Pick p : pod.picks) {
                    if (p.seat == s && !p.alternatives().isEmpty()) {
                        mine.add(p);
                    }
                }
            }
            int kept = 0;
            // rng is the per-(pod, seat) stream, so a resumed run draws the same order, which this method's
            // determinism contract requires.
            Collections.shuffle(mine, rng);
            for (int t = 0; kept < PICKS_PER_SEAT
                    && t < Math.min(Math.max(PICK_BUDGET, 3 * PICKS_PER_SEAT), mine.size()); t++) {
                final Pick p = mine.get(t);
                final List<Integer> alts = p.alternatives();
                final int altSlot = alts.get(rng.nextInt(alts.size()));
                final Dev dv = pickDev(c, pod, pi, s, p, altSlot, u, baseDeck, slots0, podSlots);
                if (dv != null) {
                    out.add(dv);
                    kept++;
                }
            }
        }
        if (kind("pickwwd") && !DEV_WWD.isEmpty()) {
            out.addAll(pickWwdDevs(c, pod, pi, s, u, baseDeck, slots0, podSlots));
        }
        if (tr != null && kind("spell") && !DEV_WWD.isEmpty()) {
            final int[] pair = wwdGapPair(tr, u);
            if (pair != null) {
                final Dev dv = forcedSpellDev("spell", c, pod, pi, s, tr, u, baseDeck, slots0,
                        List.of(pair[0]), List.of(pair[1]));
                if (dv != null) {
                    out.add(dv);
                }
            }
        } else if (tr != null && kind("spell")) {
            int outJ = -1;
            int inJ = -1;
            for (int j = 0; j < tr.counts.length; j++) {
                if (!tr.spellG[j]) {
                    continue;
                }
                if (tr.counts[j] > 0 && (outJ < 0 || tr.spellShare[j] < tr.spellShare[outJ])) {
                    outJ = j;
                }
                if (tr.limits[j] - tr.counts[j] > 0 && (inJ < 0 || tr.spellShare[j] > tr.spellShare[inJ])) {
                    inJ = j;
                }
            }
            if (outJ >= 0 && inJ >= 0 && outJ != inJ) {
                // The swapped spells are REBUILT: the limited mana solve rebuilds the lands for them, as the builder would
                // (user decision). A raw swap kept lands built for the old spells, so a colour-changing swap
                // was scored with a mana base nobody would build -- biased against moving colours.
                final Dev dv = forcedSpellDev("spell", c, pod, pi, s, tr, u, baseDeck, slots0,
                        List.of(inJ), List.of(outJ));
                if (dv != null) {
                    out.add(dv);
                }
            }
        }
        if (tr != null && kind("splash") && !DEV_WWD.isEmpty()) {
            final Dev dv = splashDev(c, pod, pi, s, tr, u, baseDeck, slots0);
            if (dv != null) {
                out.add(dv);
            }
        }
        if (tr != null && kind("twocolour") && !DEV_WWD.isEmpty()) {
            final Dev dv = twoColourDev(c, pod, pi, s, tr, u, baseDeck, slots0);
            if (dv != null) {
                out.add(dv);
            }
        }
        if (kind("self")) {
            // *** THE PLANTED CHECK: A CARD SWAPPED FOR ITSELF. *** Same deck, same slots -- every replay MUST be
            // fingerprint-identical to its base game. Anything else is nondeterminism in the replay path itself,
            // and would masquerade as signal in every real deviation. Diagnostic only (-Daz.rolloutkinds=self).
            final Dev dv = new Dev();
            dv.kind = "self";
            dv.pod = pi;
            dv.seat = s;
            dv.deck = baseDeck;
            dv.slots = new ArrayList<>(slots0);
            out.add(dv);
        }
        if (tr != null && kind("land")) {
            // *** BOTH L+1 AND L-1, EVERY SEAT. *** The land count is one number whose slope is small (a tiny
            // win-share change per land under Forge's pilot): a random side per seat spends half the information, and the pair's
            // difference estimates the slope directly with the seat's deal luck in common.
            for (int dl : new int[]{1, -1}) {
                final NetBuilder nb = new NetBuilder(c.spellNet, c.landNet, c.landLogSigma, c.landOffset,
                        u, c.temp, c.seed + pi * 15485863L, null, pi);
                nb.forceLands.put(s, tr.nLands + dl);
                final Deck d = nb.build(s, pod.pools.get(s));
                if (!sameCards(d, baseDeck)) {
                    final Dev dv = new Dev();
                    dv.kind = "land";
                    dv.pod = pi;
                    dv.seat = s;
                    dv.alt = tr.nLands + dl;
                    dv.greedy = tr.nLands;
                    dv.deck = d;
                    dv.slots = SlotDeals.substitute(slots0, d);
                    out.add(dv);
                }
            }
        }
        return out;
    }

    /**
     * {in, out} for a wwd-gap SPELL deviation, or null when the deck has no gap of at least DEV_WWD_MIN. Out: the
     * played spell with the lowest wwd. In: the benched spell with the highest wwd whose colours all lie in the
     * DECK's colours (deckColours: every colour it plays), or a colourless one. Cards absent
     * from the table are skipped rather than treated as zero.
     */
    /**
     * *** PICKWWD: THE SECOND COLOUR'S BETTER CARD, TAKEN. *** The drafter takes its main colour over its second far
     * more often than the published win-when-drawn says it should, passing a second-colour removal spell for main-colour
     * filler. This deviation retakes such a pick: the seat's second colour is the second of its POOL's two colours
     * (poolPair) over its earlier picks, once those hold two; a card in that pack mono-coloured in it whose
     * published wwd (-Daz.devwwd) beats the taken card's by
     * more than -Daz.devwwdmin is taken instead (the best such card), the pod re-drafted and rebuilt as any pick
     * deviation (pickDev). If those decks win more the drafter learns it; if not, consolidating is the better play.
     * At most PICKS_PER_SEAT per seat, the qualifying picks drawn in this seat's own seeded order.
     */
    private static List<Dev> pickWwdDevs(Ctx c, DraftPlay.Pod pod, int pi, int s, DraftUniverse u, Deck baseDeck,
                                         List<String> slots0, List<List<String>> podSlots) throws Exception {
        final List<Pick> mine = new ArrayList<>();
        synchronized (pod.picks) {
            for (Pick p : pod.picks) {
                if (p.seat == s) {
                    mine.add(p);
                }
            }
        }
        mine.sort((a, b) -> Integer.compare(a.pickIndex, b.pickIndex));
        final List<int[]> qualifying = new ArrayList<>();      // {index into mine, slot to take}
        final double[] good = new double[5];
        for (int k = 0; k < mine.size(); k++) {
            final Pick p = mine.get(k);
            final int two = poolPair(good);
            final int second = Integer.bitCount(two) < 2 ? -1 : secondOf(two, good);
            if (second >= 0) {
                final Double taken = DEV_WWD.get(u.names[p.cand[p.chosen]].toLowerCase(java.util.Locale.ROOT));
                int best = -1;
                double bestW = Double.NEGATIVE_INFINITY;
                for (int j = 0; taken != null && j < p.p; j++) {
                    if (j == p.chosen || p.cand[j] == p.cand[p.chosen] || colourMask(u, p.cand[j]) != (1 << second)) {
                        continue;
                    }
                    final Double w = DEV_WWD.get(u.names[p.cand[j]].toLowerCase(java.util.Locale.ROOT));
                    if (w != null && w > taken + DEV_WWD_MIN && w > bestW) {
                        best = j;
                        bestW = w;
                    }
                }
                if (best >= 0) {
                    qualifying.add(new int[]{k, best});
                }
            }
            addGood(u, p.cand[p.chosen], 1.0, good);
        }
        final List<Dev> out = new ArrayList<>();
        final Random rng = new Random(c.seed * 37 + pi * 1_000_033L + s * 7907L);
        Collections.shuffle(qualifying, rng);
        for (int t = 0; out.size() < PICKS_PER_SEAT && t < Math.min(PICK_BUDGET, qualifying.size()); t++) {
            final int[] q = qualifying.get(t);
            final Dev dv = pickDev(c, pod, pi, s, mine.get(q[0]), q[1], u, baseDeck, slots0, podSlots);
            if (dv != null) {
                dv.kind = "pickwwd";
                out.add(dv);
            }
        }
        return out;
    }

    /** Of a two-colour mask, the colour with the lower count (ties to the higher bit, the one poolPair ranked second). */
    private static int secondOf(int two, double[] score) {
        final int lo = Integer.numberOfTrailingZeros(two);
        final int hi = 31 - Integer.numberOfLeadingZeros(two);
        return score[hi] > score[lo] ? lo : hi;
    }

    /** A pick deviation that takes `altSlot` at pick `p`: the pod re-drafted, this seat and its changed field rebuilt.
     *  Null when the forced pick never happened or no deck in this seat's games changed. */
    private static Dev pickDev(Ctx c, DraftPlay.Pod pod, int pi, int s, Pick p, int altSlot, DraftUniverse u,
                               Deck baseDeck, List<String> slots0, List<List<String>> podSlots) throws Exception {
        final NetDrafter nd = new NetDrafter(c.draftNet, u, c.seats, c.temp, c.seed + pi * 7919L);
        nd.forcePick(s, p.pickIndex, p.cand[altSlot]);
        final List<List<PaperCard>> pools = DraftPlay.draftPod(c.blocks[pod.setIndex], nd, c.seed + pi * 7919L);
        if (!nd.forcedHit) {
            return null;
        }
        final NetBuilder nb = new NetBuilder(c.spellNet, c.landNet, c.landLogSigma, c.landOffset,
                u, c.temp, c.seed + pi * 15485863L, null, pi);
        final Deck d = nb.build(s, pools.get(s));
        // THE COUNTERFACTUAL FIELD: the whole pod was re-drafted, so every seat is rebuilt from its own new
        // pool (a seat whose pool is unchanged rebuilds its base deck exactly: per-seat build streams).
        final Map<Integer, Deck> field = new HashMap<>();
        for (int ot = 0; ot < c.seats; ot++) {
            if (ot != s) {
                final Deck dt = nb.build(ot, pools.get(ot));
                if (!sameCards(dt, pod.decks.get(ot))) {
                    field.put(ot, dt);
                }
            }
        }
        if (sameCards(d, baseDeck) && field.isEmpty()) {
            return null;       // no deck in this seat's games changed: an exact zero, draw another
        }
        final Dev dv = new Dev();
        dv.kind = "pick";
        dv.pod = pi;
        dv.seat = s;
        dv.pick = p.pickIndex;
        dv.alt = p.cand[altSlot];
        dv.greedy = p.cand[p.chosen];
        dv.deck = d;
        dv.slots = SlotDeals.substitute(slots0, d);
        for (Map.Entry<Integer, Deck> e : field.entrySet()) {
            dv.field.put(e.getKey(), e.getValue());
            dv.fieldSlots.put(e.getKey(), SlotDeals.substitute(podSlots.get(e.getKey()), e.getValue()));
        }
        return dv;
    }

    // ---------------------------------------------------------------- COLOUR RULES
    //
    // *** A POOL'S COLOURS AND A DECK'S COLOURS ARE DIFFERENT QUESTIONS, ANSWERED DIFFERENTLY. ***
    // A POOL has no colours of its own yet (a draft in progress, a build before its first card): its two are the colours
    // with the most GOOD cards (poolPair), and they can change as the pool does. A DECK's colours are every colour it
    // plays (deckColours): one white spell makes it a white deck. There is no minimum anywhere in a deck's colours -- a
    // density threshold once made a deck's small second colour invisible, and the rule that replaced it took the POOL's
    // pair for decks built in another pair, adding a third colour to them. A deck's MAIN colours are its top two by
    // spells (deckMain); the rest are its splash.

    /** The median published wwd (-Daz.devwwd) over a universe's cards that have one: a card above it is GOOD. */
    private static final Map<DraftUniverse, Double> GOOD_LINE = new java.util.concurrent.ConcurrentHashMap<>();

    static double goodLine(DraftUniverse u) {
        return GOOD_LINE.computeIfAbsent(u, x -> {
            final List<Double> v = new ArrayList<>();
            for (int j = 0; j < x.names.length; j++) {
                final Double w = wwdOf(x, j);
                if (w != null) {
                    v.add(w);
                }
            }
            if (v.isEmpty()) {
                Failures.fail("DraftRollout.goodLine", "the wwd table (-Daz.devwwd) holds no card of this universe: "
                        + "a pool's colours count good cards, and none can be told apart");
            }
            Collections.sort(v);
            final int n = v.size();
            return n % 2 == 1 ? v.get(n / 2) : 0.5 * (v.get(n / 2 - 1) + v.get(n / 2));
        });
    }

    /** Whether slot {@code j}'s card is GOOD: its published wwd above its set's median. A card absent from the table is not. */
    static boolean good(DraftUniverse u, int j) {
        final Double w = wwdOf(u, j);
        return w != null && w > goodLine(u);
    }

    /**
     * POOL analysis: adds {@code copies} of slot {@code j} to a per-colour count of GOOD cards, a gold card counting for
     * each of its colours. Counting cards, not weighing them: one bomb is worth a splash, not a second colour.
     */
    static void addGood(DraftUniverse u, int j, double copies, double[] count) {
        if (!good(u, j)) {
            return;
        }
        final int m = colourMask(u, j);
        for (int b = 0; b < 5; b++) {
            if ((m >> b & 1) != 0) {
                count[b] += copies;
            }
        }
    }

    /**
     * *** A POOL'S TWO COLOURS: ITS TOP TWO BY GOOD-CARD COUNT. *** The one pool definition -- the drafter's colours
     * (pickwwd here; train_draft_rnad's top-two discount), the builder's value term at a fresh slate (factored_build), and
     * the colour a truly mono deck may add (the swap pass, twocolour). A colour with no good card is never in it; ties go
     * to the lower bit, as the Python side's ordering does. Fewer than two bits when the pool has fewer such colours.
     */
    static int poolPair(double[] count) {
        int first = -1;
        int second = -1;
        for (int b = 0; b < 5; b++) {
            if (count[b] <= 0) {
                continue;
            }
            if (first < 0 || count[b] > count[first]) {
                second = first;
                first = b;
            } else if (second < 0 || count[b] > count[second]) {
                second = b;
            }
        }
        return (first >= 0 ? 1 << first : 0) | (second >= 0 ? 1 << second : 0);
    }

    /** A pool (copies per slot) as good-card counts per colour. */
    static double[] poolGood(float[] limits, boolean[] spellG, DraftUniverse u) {
        final double[] count = new double[5];
        for (int j = 0; j < limits.length; j++) {
            if (spellG[j] && limits[j] > 0) {
                addGood(u, j, limits[j], count);
            }
        }
        return count;
    }

    /** The pool's best colour other than {@code colour} by good-card count (ties to the lower bit), or -1 when none. */
    static int poolBestOther(double[] count, int colour) {
        int best = -1;
        for (int b = 0; b < 5; b++) {
            if (b != colour && count[b] > 0 && (best < 0 || count[b] > count[best])) {
                best = b;
            }
        }
        return best;
    }

    /** DECK analysis: per colour, the deck's spells carrying it (a gold spell counts for each of its colours). */
    static double[] deckCount(float[] counts, boolean[] spellG, DraftUniverse u) {
        final double[] have = new double[5];
        for (int j = 0; j < counts.length; j++) {
            if (spellG[j] && counts[j] > 0f) {
                final int m = colourMask(u, j);
                for (int b = 0; b < 5; b++) {
                    if ((m >> b & 1) != 0) {
                        have[b] += counts[j];
                    }
                }
            }
        }
        return have;
    }

    /** A deck's colours: every colour it plays a spell of. No minimum. */
    static int deckColours(double[] have) {
        int m = 0;
        for (int b = 0; b < 5; b++) {
            if (have[b] > 0) {
                m |= 1 << b;
            }
        }
        return m;
    }

    /** A deck's MAIN colours: all of them when it plays two or fewer, else its top two by spells (ties to the lower bit). */
    static int deckMain(double[] have) {
        final int all = deckColours(have);
        if (Integer.bitCount(all) <= 2) {
            return all;
        }
        int first = -1;
        int second = -1;
        for (int b = 0; b < 5; b++) {
            if (have[b] <= 0) {
                continue;
            }
            if (first < 0 || have[b] > have[first]) {
                second = first;
                first = b;
            } else if (second < 0 || have[b] > have[second]) {
                second = b;
            }
        }
        return (1 << first) | (1 << second);
    }

    private static int[] wwdGapPair(NetBuilder.Trace tr, DraftUniverse u) {
        final int n = tr.counts.length;
        final int[] mask = new int[n];
        for (int j = 0; j < n; j++) {
            if (tr.spellG[j]) {
                mask[j] = colourMask(u, j);
            }
        }
        final int onMask = deckColours(deckCount(tr.counts, tr.spellG, u));
        int outJ = -1;
        int inJ = -1;
        double outW = Double.POSITIVE_INFINITY;
        double inW = Double.NEGATIVE_INFINITY;
        for (int j = 0; j < n; j++) {
            if (!tr.spellG[j]) {
                continue;
            }
            final Double w = DEV_WWD.get(u.nameAt(j).toLowerCase(java.util.Locale.ROOT));
            if (w == null) {
                continue;
            }
            if (tr.counts[j] > 0 && w < outW) {
                outW = w;
                outJ = j;
            }
            if (tr.limits[j] - tr.counts[j] > 0 && (mask[j] & ~onMask) == 0) {
                // the swap-in is ranked by its upper bound (DEV_WWD_SE); with no se table this is the estimate
                final Double se = DEV_WWD_SE.get(u.nameAt(j).toLowerCase(java.util.Locale.ROOT));
                final double score = w + (se == null ? 0.0 : DEV_WWD_UCB * se);
                if (score > inW) {
                    inW = score;
                    inJ = j;
                }
            }
        }
        if (outJ < 0 || inJ < 0 || outJ == inJ || inW - outW < DEV_WWD_MIN) {
            return null;
        }
        return new int[] {inJ, outJ};
    }

    /** A builder slot's colour mask (W U B R G bits; 0 = colourless), from the card's rules. */
    static int colourMask(DraftUniverse u, int j) {
        final PaperCard pc = FModel.getMagicDb().getCommonCards().getUniqueByName(u.names[j]);
        return pc == null ? 0 : (pc.getRules().getColor().getColor() & 0x1f);
    }

    /**
     * *** SPLASH-CUT: THE DECK AS TWO COLOURS. *** Colours per deck crept up while the rollouts' single swaps said
     * cutting an off-colour card wins, because no single swap removes a splash: the lands stay built for it. For a deck
     * of three or more colours, this deviation keeps its two MAIN colours (deckMain: its top two by spells), cuts EVERY
     * played spell with a colour outside them -- the splash, whole -- and backfills the same number from the bench in
     * the main colours (or colourless), best published wwd first, then REBUILDS: the spells forced, the land count as
     * before, the limited mana solve building lands for the new spells. One TSV row per (in, out) pair, all carrying the
     * deviation's advantage; the trainer applies them to the spell net. Null for a deck of two colours or fewer, or when
     * the bench cannot replace every cut card. Needs the wwd table (-Daz.devwwd).
     */
    private static Dev splashDev(Ctx c, DraftPlay.Pod pod, int pi, int s, NetBuilder.Trace tr, DraftUniverse u,
                                 Deck baseDeck, List<String> slots0) {
        final int n = tr.counts.length;
        final double[] have = deckCount(tr.counts, tr.spellG, u);
        if (Integer.bitCount(deckColours(have)) < 3) {
            return null;
        }
        final int keep = deckMain(have);
        final int[] mask = new int[n];
        for (int j = 0; j < n; j++) {
            if (tr.spellG[j]) {
                mask[j] = colourMask(u, j);
            }
        }
        final List<Integer> outs = new ArrayList<>();                 // one entry per copy cut
        for (int j = 0; j < n; j++) {
            if (tr.spellG[j] && tr.counts[j] > 0 && (mask[j] & ~keep) != 0) {
                for (int k = 0; k < Math.round(tr.counts[j]); k++) {
                    outs.add(j);
                }
            }
        }
        final List<Integer> bench = new ArrayList<>();
        for (int j = 0; j < n; j++) {
            if (tr.spellG[j] && (mask[j] & ~keep) == 0 && tr.limits[j] - tr.counts[j] > 0 && wwdOf(u, j) != null) {
                bench.add(j);
            }
        }
        bench.sort((x, y) -> Double.compare(wwdOf(u, y), wwdOf(u, x)));
        final List<Integer> ins = new ArrayList<>();                  // one entry per copy added
        for (int j : bench) {
            for (int k = 0; k < Math.round(tr.limits[j] - tr.counts[j]) && ins.size() < outs.size(); k++) {
                ins.add(j);
            }
        }
        if (ins.size() < outs.size()) {
            return null;
        }
        return forcedSpellDev("splash", c, pod, pi, s, tr, u, baseDeck, slots0, ins, outs);
    }

    /**
     * The base spells with copies of {@code outs} removed and {@code ins} added (one entry per copy), REBUILT: the
     * land count as the base, the limited mana solve building lands for the new spells. One (in, out) row per pair. Null if the deck did not change.
     */
    /**
     * *** TWO-COLOUR: A MONO DECK WITH A SECOND COLOUR. *** The mirror of splashDev, for a deck that plays spells of
     * exactly ONE colour (colourless aside). Its second colour comes from its POOL (poolBestOther: the best other colour
     * by good-card count, as the swap pass's mono case takes it); that colour's benched mono-coloured cards are swapped
     * in, best published wwd first, for the deck's played spells, worst published wwd first, while each incoming card
     * beats the outgoing one by more than -Daz.devwwdmin; then REBUILDS (spells forced, the land count as before, the
     * limited mana solve building lands for the new spells), as forcedSpellDev does. Null for a deck that already plays two or
     * more colours, or when no swap qualifies. One TSV row per (in, out) pair, all carrying the deviation's advantage,
     * applied to the spell net.
     */
    private static Dev twoColourDev(Ctx c, DraftPlay.Pod pod, int pi, int s, NetBuilder.Trace tr, DraftUniverse u,
                                    Deck baseDeck, List<String> slots0) {
        final int n = tr.counts.length;
        final int cols = deckColours(deckCount(tr.counts, tr.spellG, u));
        if (Integer.bitCount(cols) != 1) {
            return null;
        }
        final int second = poolBestOther(poolGood(tr.limits, tr.spellG, u), Integer.numberOfTrailingZeros(cols));
        if (second < 0) {
            return null;
        }
        final List<Integer> in = new ArrayList<>();                   // one entry per copy, best wwd first
        final List<Integer> out = new ArrayList<>();                  // one entry per copy, worst wwd first
        for (int j = 0; j < n; j++) {
            if (!tr.spellG[j] || wwdOf(u, j) == null) {
                continue;
            }
            if (colourMask(u, j) == (1 << second)) {
                for (int k = 0; k < Math.round(tr.limits[j] - tr.counts[j]); k++) {
                    in.add(j);
                }
            } else if (tr.counts[j] > 0) {
                for (int k = 0; k < Math.round(tr.counts[j]); k++) {
                    out.add(j);
                }
            }
        }
        in.sort((x, y) -> Double.compare(wwdOf(u, y), wwdOf(u, x)));
        out.sort((x, y) -> Double.compare(wwdOf(u, x), wwdOf(u, y)));
        final List<Integer> ins = new ArrayList<>();
        final List<Integer> outs = new ArrayList<>();
        for (int k = 0; k < Math.min(in.size(), out.size()); k++) {
            if (wwdOf(u, in.get(k)) - wwdOf(u, out.get(k)) <= DEV_WWD_MIN) {
                break;                                     // sorted both ways: no later pair gains more
            }
            ins.add(in.get(k));
            outs.add(out.get(k));
        }
        if (ins.isEmpty()) {
            return null;
        }
        return forcedSpellDev("twocolour", c, pod, pi, s, tr, u, baseDeck, slots0, ins, outs);
    }

    /** The published wwd (-Daz.devwwd) of universe slot {@code j}'s card, or null when the table has none. */
    private static Double wwdOf(DraftUniverse u, int j) {
        return DEV_WWD.get(u.names[j].toLowerCase(java.util.Locale.ROOT));
    }

    private static Dev forcedSpellDev(String kind, Ctx c, DraftPlay.Pod pod, int pi, int s, NetBuilder.Trace tr,
                                      DraftUniverse u, Deck baseDeck, List<String> slots0,
                                      List<Integer> ins, List<Integer> outs) {
        final float[] forced = tr.counts.clone();
        for (int j : outs) {
            forced[j] -= 1f;
        }
        for (int j : ins) {
            forced[j] += 1f;
        }
        final NetBuilder nb = new NetBuilder(c.spellNet, c.landNet, c.landLogSigma, c.landOffset,
                u, c.temp, c.seed + pi * 15485863L, null, pi);
        nb.forceLands.put(s, tr.nLands);
        nb.forceSpells.put(s, forced);
        final Deck d = nb.build(s, pod.pools.get(s));
        if (sameCards(d, baseDeck)) {
            return null;
        }
        final Dev dv = new Dev();
        dv.kind = kind;
        dv.pod = pi;
        dv.seat = s;
        dv.alt = ins.get(0);
        dv.greedy = outs.get(0);
        for (int i = 0; i < outs.size(); i++) {
            dv.io.add(new int[]{ins.get(i), outs.get(i)});
        }
        dv.deck = d;
        dv.slots = SlotDeals.substitute(slots0, d);
        return dv;
    }

    private static Dev swapDev(String kind, int pi, int s, Deck baseDeck, List<String> slots0, DraftUniverse u,
                               DraftPlay.Pod pod, int inJ, int outJ) {
        final Deck d = (Deck) baseDeck.copyTo(baseDeck.getName());
        final String outName = u.names[outJ];
        final String inName = u.names[inJ];
        PaperCard outCard = null;
        for (PaperCard pc : d.getMain().toFlatList()) {
            if (pc.getName().equals(outName)) {
                outCard = pc;
                break;
            }
        }
        PaperCard inCard = null;
        for (PaperCard pc : pod.pools.get(s)) {
            if (pc.getName().equals(inName)) {
                inCard = pc;
                break;
            }
        }
        if (inCard == null) {
            inCard = FModel.getMagicDb().getCommonCards().getUniqueByName(inName);   // basics are not in the pool
        }
        d.getMain().remove(outCard, 1);
        d.getMain().add(inCard, 1);
        final Dev dv = new Dev();
        dv.kind = kind;
        dv.pod = pi;
        dv.seat = s;
        dv.alt = inJ;
        dv.greedy = outJ;
        dv.deck = d;
        dv.slots = SlotDeals.substitute(slots0, d);
        return dv;
    }

    /** {@code path} renamed to {@code path.prekill} (then .prekill2, ...) if it exists: kept, never appended to. */
    private static void moveAside(String path) {
        if (path == null || path.isEmpty() || !Files.exists(Paths.get(path))) {
            return;
        }
        try {
            Path to = Paths.get(path + ".prekill");
            for (int n = 2; Files.exists(to); n++) {
                to = Paths.get(path + ".prekill" + n);
            }
            Files.move(Paths.get(path), to);
            System.out.println("resume: moved the killed run's " + path + " to " + to);
        } catch (IOException e) {
            throw new RuntimeException("cannot move aside " + path, e);
        }
    }

    /** "in:A+B|out:C" -- what boarding {@code before} into {@code after} brought in and took out ("-" if nothing). */
    static String swapString(Deck before, Deck after) {
        final Map<String, Integer> m = new java.util.TreeMap<>();
        for (Map.Entry<forge.item.PaperCard, Integer> e : after.getMain()) {
            m.merge(e.getKey().getName(), e.getValue(), Integer::sum);
        }
        for (Map.Entry<forge.item.PaperCard, Integer> e : before.getMain()) {
            m.merge(e.getKey().getName(), -e.getValue(), Integer::sum);
        }
        final List<String> in = new ArrayList<>();
        final List<String> out = new ArrayList<>();
        m.forEach((n, v) -> {
            for (int q = 0; q < Math.abs(v); q++) {
                (v > 0 ? in : out).add(n);
            }
        });
        return in.isEmpty() && out.isEmpty() ? "-" : "in:" + String.join("+", in) + "|out:" + String.join("+", out);
    }

    private static boolean sameCards(Deck a, Deck b) {
        return SlotDeals.names(a).equals(SlotDeals.names(b));
    }

}
