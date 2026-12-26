package forge.azbridge;

import java.nio.file.Paths;
import java.util.List;
import java.util.Map;

import forge.deck.CardPool;
import forge.deck.Deck;
import forge.deck.io.DeckSerializer;

/**
 * The net plays a game of Magic, in process.
 *
 * <p>*** THE FIRST END-TO-END RUN: no HTTP, no Python, no bridge client. ***
 * Forge asks, {@link NetAgent} answers on the game thread, and the decisions are recorded. This is
 * the thing every earlier step was for -- the
 * encoder ({@link ZoneEncode}, {@link StateEncoder}), the inference ({@link Net}) and the
 * contract ({@link CorpusFormat}) are all exercised together for the first time against a real
 * game rather than against a fixture.
 *
 * <p>WHAT IT MEASURES, AND WHY THAT IS THE POINT. The forward pass is fast enough that the network
 * has stopped being the bottleneck -- but Forge's own per-decision cost had never been measured in
 * process. Every previous figure was taken across the HTTP boundary, where the handshake dominated
 * wall clock. This run produces the first
 * honest split, and that number decides whether generation is worth parallelising and how large a
 * corpus is affordable.
 *
 * <pre>
 * java --add-modules jdk.incubator.vector -cp out;FORGE_JAR forge.azbridge.SelfPlay \
 *      &lt;deck0.dck&gt; &lt;deck1.dck&gt; [games] [seed]
 * </pre>
 */
public final class SelfPlay {
    /** The game this worker thread is playing (its games.tsv label, which names its deal), for traces from code that
     *  only sees a Game -- a lookahead copy's failed cast. */
    public static final InheritableThreadLocal<String> GAME_LABEL = new InheritableThreadLocal<>();


    private SelfPlay() {
    }


    /** -Daz.trace=dumpgamelog: each game's full Forge game log, one file per game in <tracedir>/dumpgamelog/, written
     *  when the game ends. */
    static final String DUMP_GAMELOG = AzFlags.traceDirOf("dumpgamelog");

    private static void dumpGameLog(GameSession session, int gi, int dealIdx, long seed, String decks, Object forgeSeats) {
        dumpGameLog(session, gi, dealIdx, seed, decks, forgeSeats, "");
    }

    /** {@code tag}: appended to the file name, so the games of one deal (a rollout's base and replays) do not collide. */
    private static void dumpGameLog(GameSession session, int gi, int dealIdx, long seed, String decks, Object forgeSeats,
                                    String tag) {
        try {
            final java.nio.file.Path dir = java.nio.file.Paths.get(DUMP_GAMELOG);
            java.nio.file.Files.createDirectories(dir);
            final forge.game.Game g = session.liveGame();
            final StringBuilder sb = new StringBuilder();
            sb.append("# game ").append(gi).append(" deal ").append(dealIdx).append(" seed ").append(seed)
                    .append(" forge seats ").append(forgeSeats).append(" ").append(session.resultSummary())
                    .append("\n# decks ").append(decks).append('\n');
            if (g != null) {
                for (forge.game.GameLogEntry e : g.getGameLog().getAllEntries()) {
                    sb.append(e.type()).append('\t').append(e.message()).append('\n');
                }
            }
            java.nio.file.Files.writeString(dir.resolve(String.format("deal%05d_forge%s%s.txt", dealIdx,
                    forgeSeats.toString().replaceAll("[^a-z,]", ""), tag)), sb.toString());
        } catch (Exception e) {
            Failures.fail("SelfPlay.dumpGameLog", e);
            System.out.println("GAMELOG DUMP FAILED for game " + gi + ": " + e);
        }
    }

    public static void main(String[] args) throws Exception {
        Sampler.start();   // -Daz.trace=sampler
        JvmCheck.require();
        AllocReport.start();
        if (args.length < 2) {
            System.err.println("usage: SelfPlay <deck0.dck> <deck1.dck> [games] [seed]");
            System.exit(2);
        }
        // *** -Daz.serve=<dir>: STAY ALIVE AND PLAY BATCH AFTER BATCH. ***
        // Forge's card database, this JVM's class loading and its JIT state are paid on every
        // launch, and a short run is mostly that. A training run with many generations and
        // mirrored evaluations would pay it dozens of times -- a large share of a short eval leg.
        //
        // ONE-SHOT REMAINS THE DEFAULT, and tools/run_selfplay_java.ps1 documents why: MyRandom is
        // JVM-global, so a reused JVM makes a run depend on its history. That is what makes a
        // clean run EXACTLY deterministic and lets a corpus diff replace an A/B, and it is a
        // MEASUREMENT property. A training loop does not need it and should not pay for it.
        //
        // The handshake is two files and a rename, because a rename is atomic and a half-written
        // command file read by a polling loop is not: Python writes cmd.properties, this reads and
        // deletes it, plays the batch, then writes done.properties. Nothing streams; a batch is
        // the unit.
        final String serveDir = Job.str("serve", "");
        final java.nio.file.Path serve = serveDir.isEmpty() ? null : Paths.get(serveDir);

        ZoneEncode.loadCardIndex(Paths.get(Pilot.cardIndex()));
        System.out.println(Pilot.describe());
        String indexSig = ZoneEncode.matrixSig();
        // The batch's settings, resolved once (BatchConfig): the command line's now; a serve batch's from its
        // cmd.properties, falling back to these solver seats. Read here, before AzFlags.describe() below.
        final BatchConfig cli = BatchConfig.cli(args);
        System.out.println("layout " + CorpusFormat.layoutHash()
                + "  matrix " + indexSig);
        System.out.println("run conditions " + CorpusFormat.runConditions());
        if (serve != null) {
            java.nio.file.Files.createDirectories(serve);
            System.out.println("SERVE MODE: one JVM, batch after batch, commands from " + serve);
        }
        // Print the RESOLVED values, never the intended ones: a dead -Daz.* switch is
        // invisible otherwise, which this project has already shipped once.
        System.out.println(AzFlags.describe());

        // *** FORGE MUST BE INITIALISED BEFORE A DECK CAN EVEN BE READ. ***
        // Deck.getMain() lazily resolves its card list through StaticData, so without this it
        // throws a NullPointerException from inside a getter -- which reads as a corrupt deck file
        // rather than an uninitialised engine.
        //
        // AND THE WORKING DIRECTORY MUST BE FORGE HOME. FModel resolves res/ relative to the
        // process's cwd, so every launcher starts the JVM with the Forge install as its cwd: from
        // anywhere else, java dies with MissingResourceException on en-US. The harness
        // asserts it here instead of failing three frames deep in a resource loader.
        final java.io.File res = new java.io.File("res");
        if (!res.isDirectory()) {
            throw new IllegalStateException("SelfPlay must run with the working directory set to "
                    + "the Forge install (the one holding res/). Current dir: "
                    + new java.io.File(".").getAbsolutePath() + ". Pass absolute paths for "
                    + "-Daz.pilot and the decks.");
        }
        ForgeRuntime.ensureForge();

        // *** -Daz.decklist: A ROUND ROBIN INSIDE ONE RUN. ***
        // D decks give D*(D-1) ORDERED pairings -- 90 for the ten M19 welcome decks -- and seats
        // balance by construction because (i,j) and (j,i) are both present. Game gi plays pairing
        // gi % pairings, so every pairing gets an equal share of the games.
        //
        // It has to be one run: a separate JVM per pairing would pay the card-database load once per
        // pairing, which is a long stretch of pure startup per generation.
        //
        // A FILE rather than a -D list of paths, because deck names contain spaces ("Core Set 2019
        // Welcome Deck GW.dck") and the launcher splits ExtraFlags on whitespace -- a path passed
        // that way arrives as several arguments and Java reads the fragment as a class name.
        //
        // *** "pair <i> <j>" LINES REPLACE THE FULL ROUND ROBIN. *** A limited decklist holds every
        // seat of many draft pods, and a deck should only meet the decks drafted beside it -- a full
        // round robin over thousands of decks is millions of pairings, almost none of them a
        // matchup a draft produces. i and j
        // index the deck lines in file order (0-based), and game gi plays explicit pairing gi % n.
        // An older build reads "pair 3 7" as a deck PATH and throws "could not load deck", so a
        // pairings file can never silently fall back to the full round robin.
        final java.util.List<String> deckPaths = new java.util.ArrayList<>();
        final java.util.List<int[]> explicitPairs = new java.util.ArrayList<>();
        // per explicit pairing, in the same order: {seat, variant deck indices...} -- the decks replayed in that seat's
        // place on the same deal (VariantPairs) -- or null
        final java.util.List<int[]> explicitVariants = new java.util.ArrayList<>();
        final String azDeckList = Job.str("decklist", "");
        if (!azDeckList.isEmpty()) {
            for (final String line : java.nio.file.Files.readAllLines(
                    java.nio.file.Paths.get(azDeckList))) {
                final String t = line.trim();
                if (t.startsWith("pair ")) {
                    final String[] f = t.split("\\s+");
                    // optional fields: "key K" the shared seed key of a fill pair's two matches, "with P" the partner
                    // fill's deck index (-Daz.fillgroups); "variants S:V1,V2,..." the deck indices of seat S's VARIANT
                    // PAIRS (see VariantPairs): each replays this pairing's game 1 in seat S's place on the same deal
                    int key = -1;
                    int with = -1;
                    int[] vars = null;
                    for (int q = 3; q < f.length; q += 2) {
                        if (q + 1 >= f.length || !(f[q].equals("key") || f[q].equals("with") || f[q].equals("variants"))) {
                            throw new IllegalArgumentException("-Daz.decklist: bad pair fields in: " + t);
                        }
                        if (f[q].equals("key")) {
                            key = Integer.parseInt(f[q + 1]);
                        } else if (f[q].equals("with")) {
                            with = Integer.parseInt(f[q + 1]);
                        } else {
                            final String[] sv = f[q + 1].split(":");
                            if (sv.length != 2) {
                                throw new IllegalArgumentException("-Daz.decklist: variants need S:V1,V2,... in: " + t);
                            }
                            vars = java.util.stream.IntStream.concat(java.util.stream.IntStream.of(Integer.parseInt(sv[0])),
                                    java.util.Arrays.stream(sv[1].split(",")).mapToInt(Integer::parseInt)).toArray();
                        }
                    }
                    explicitPairs.add(new int[]{Integer.parseInt(f[1]), Integer.parseInt(f[2]), key, with});
                    explicitVariants.add(vars);
                } else if (!t.isEmpty() && !t.startsWith("#")) {
                    deckPaths.add(t);
                }
            }
            if (deckPaths.size() < 2) {
                throw new IllegalArgumentException(
                        "-Daz.decklist " + azDeckList + " holds " + deckPaths.size()
                        + " deck(s); a round robin needs at least 2");
            }
        } else {
            deckPaths.add(args[0]);
            deckPaths.add(args[1]);
            CorpusFormat.recordDecks(args[0], args[1]);   // positional arguments: the corpus records them itself
        }

        final java.util.List<int[]> pairings = new java.util.ArrayList<>();
        if (!explicitPairs.isEmpty()) {
            for (final int[] p : explicitPairs) {
                if (p[0] < 0 || p[1] < 0 || p[0] >= deckPaths.size() || p[1] >= deckPaths.size()
                        || p[0] == p[1]) {
                    throw new IllegalArgumentException("-Daz.decklist " + azDeckList + ": pair "
                            + p[0] + " " + p[1] + " is not two distinct decks of " + deckPaths.size());
                }
                pairings.add(p);
            }
        } else {
            for (int i = 0; i < deckPaths.size(); i++) {
                for (int j = 0; j < deckPaths.size(); j++) {
                    if (i != j) {
                        pairings.add(new int[]{i, j});
                    }
                }
            }
        }

        final CardPool[][] poolsByDeck = new CardPool[deckPaths.size()][];
        final Deck[] decks = new Deck[deckPaths.size()];
        for (int i = 0; i < deckPaths.size(); i++) {
            decks[i] = DeckSerializer.fromFile(new java.io.File(deckPaths.get(i)));
            if (decks[i] == null) {
                throw new IllegalArgumentException("could not load deck " + deckPaths.get(i));
            }
            // *** PARSE THE SECTIONS HERE, ON ONE THREAD. *** Forge's Deck parses its card sections lazily on the first
            // getMain() (Deck.loadDeferredSections, unsynchronised), and every worker shares these Deck objects: two
            // workers first touching one deck at once could see its main half-built -- an empty 60 in alignedSlots.
            decks[i].getMain();
        }
        if (deckPaths.size() > 2) {
            System.out.printf("ROUND ROBIN: %d decks, %d ordered pairings%s%n",
                    deckPaths.size(), pairings.size(), explicitPairs.isEmpty() ? "" : " (explicit)");
        }
        // -Daz.fillgroups: deck -> its group and index in it; group -> its fills in index order
        final int[] fillGroup = new int[deckPaths.size()];
        final int[] fillK = new int[deckPaths.size()];
        java.util.Arrays.fill(fillGroup, -1);
        final Map<Integer, java.util.TreeMap<Integer, Integer>> fillMembers = new java.util.HashMap<>();
        if (FILL_ON) {
            if (!BO3) {
                throw new IllegalStateException("-Daz.fillgroups pairs whole MATCHES: it needs -Daz.bo3");
            }
            for (final String line : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(FILL_GROUPS))) {
                final String[] f = line.trim().split("\\s+");
                if (f.length < 3 || line.startsWith("#")) {
                    continue;
                }
                final int d = Integer.parseInt(f[0]);
                fillGroup[d] = Integer.parseInt(f[1]);
                fillK[d] = Integer.parseInt(f[2]);
                fillMembers.computeIfAbsent(fillGroup[d], g -> new java.util.TreeMap<>()).put(fillK[d], d);
            }
            for (final Map.Entry<Integer, java.util.TreeMap<Integer, Integer>> e : fillMembers.entrySet()) {
                if (e.getValue().size() < 2) {
                    throw new IllegalArgumentException("-Daz.fillgroups: group " + e.getKey() + " has "
                            + e.getValue().size() + " fill(s); a pair needs two");
                }
            }
            // a fill pair's two matches: the same key, the same opponent, the fill on the same seat, partners of each other
            final Map<String, int[]> pairOf = new java.util.HashMap<>();
            for (final int[] p : pairings) {
                if ((fillGroup[p[0]] >= 0) == (fillGroup[p[1]] >= 0)) {
                    throw new IllegalArgumentException("-Daz.fillgroups: pairing " + p[0] + " " + p[1]
                            + " must hold exactly one fill");
                }
                final int fseat = fillGroup[p[0]] >= 0 ? 0 : 1;
                if (p.length < 4 || p[2] < 0 || p[3] < 0 || fillGroup[p[3]] != fillGroup[p[fseat]] || p[3] == p[fseat]) {
                    throw new IllegalArgumentException("-Daz.fillgroups: pairing " + p[0] + " " + p[1]
                            + " needs \"key K with P\", P another fill of its group");
                }
                final String k = fillGroup[p[fseat]] + "/" + p[2];
                final int[] other = pairOf.putIfAbsent(k, new int[]{p[fseat], p[3], fseat, p[1 - fseat]});
                if (other != null && (other[0] != p[3] || other[1] != p[fseat] || other[2] != fseat
                        || other[3] != p[1 - fseat])) {
                    throw new IllegalArgumentException("-Daz.fillgroups: key " + k + "'s two matches disagree (partners, "
                            + "seat or opponent)");
                }
            }
            System.out.printf("FILL MATCHES: %d groups, %d paired matches; game 1 slot-aligned and dealt searched (top %d, "
                    + "%d tries); game 3 played%n", fillMembers.size(), pairings.size(), SlotDeals.BOARD_TOPN,
                    SlotDeals.BOARD_TRIES);
        }
        // VARIANT PAIRS (VariantPairs): per pairing, {seat, variant decks...} or null. Game 1 only, so no -Daz.bo3 and no
        // -Daz.fillgroups; every variant must align to the base deck slot for slot (60 cards each), checked here once
        final int[][] pairVariants = new int[pairings.size()][];
        int nVariants = 0;
        for (int k = 0; k < explicitVariants.size(); k++) {
            final int[] vs = explicitVariants.get(k);
            if (vs == null) {
                continue;
            }
            if (BO3 || FILL_ON) {
                throw new IllegalStateException("variant pairs are game 1 only: not with -Daz.bo3 or -Daz.fillgroups");
            }
            if (vs[0] != 0 && vs[0] != 1) {
                throw new IllegalArgumentException("-Daz.decklist: pairing " + k + ": variants seat " + vs[0] + " is not 0 or 1");
            }
            final int base = pairings.get(k)[vs[0]];
            final List<String> baseSlots = GameSession.canonicalSlots(decks[base]);
            for (int q = 1; q < vs.length; q++) {
                if (vs[q] < 0 || vs[q] >= deckPaths.size() || vs[q] == base) {
                    throw new IllegalArgumentException("-Daz.decklist: pairing " + k + ": variant " + vs[q]
                            + " is not another deck of " + deckPaths.size());
                }
                GameSession.alignedSlots(baseSlots, decks[vs[q]]);   // throws for a deck that cannot align
                nVariants++;
            }
            pairVariants[k] = vs;
        }
        if (nVariants > 0) {
            System.out.printf("VARIANT PAIRS: %d variants; each replays its pairing's game 1 on the same deal, slot-aligned, "
                    + "only if a slot where it differs was in the top %d, or the top %d without a mulligan "
                    + "(variant_pairs.tsv)%n", nVariants, GameSession.TOP_ALWAYS,
                    GameSession.TOP_NO_MULL);
        }

        // The solver seats are statics of their classes: a one-shot run installs its -D ones here (BatchConfig),
        // a serve batch its command's below.
        if (serve == null) {
            cli.installCli();
        }

        // ONE AGENT for every game of this pairing, so the projection memo survives across games.
        // It is valid to: entries are keyed on (card identity, features) and a card in a given
        // state projects to the same vector in any game. Only a DECK change makes it dead weight.
        for (int batch = 0; ; batch++) {
        final BatchConfig cfg;
        if (serve != null) {
            final java.util.Properties cmd = awaitCommand(serve);
            if (Boolean.parseBoolean(cmd.getProperty("quit", "false"))) {
                System.out.println("SERVE: quit");
                break;
            }
            cfg = BatchConfig.serve(cmd, cli);
            cfg.installServe(batch);
        } else {
            cfg = cli;
        }
        System.out.println(cfg.describe());
        // Re-bound as finals per batch: the worker lambdas capture them, and a mutable local
        // cannot be captured. Everything below this line is one batch's run, unchanged.
        final int games = cfg.games;
        final long seed = cfg.seed;
        resetBatchCounters();

        // *** THE WEIGHTS ARE RELOADED PER BATCH, AND THE RELOAD IS PROVEN, NOT ASSUMED. ***
        // A reload that silently no-ops is the worst failure this loop can have: the actor keeps
        // playing an old policy while the trainer's losses improve, and nothing anywhere raises.
        // So the digest of the bytes actually read is printed and handed back in done.properties,
        // and the caller asserts it against the file it just exported.
        final java.nio.file.Path weightsPath = cfg.weights;
        final java.nio.file.Path matrixPath = cfg.matrix;
        // *** NO NET SEAT, NO NET. *** When every seat is Forge's AI or a stock player (a calibration batch), no seat
        // asks the net anything, so none is loaded and none is required: loading one would only refuse to start over
        // weights from another encoder layout that nothing plays. The digest reported is then "none".
        final java.util.Set<String> offNet = new java.util.HashSet<>();
        for (final String s : (cfg.forgeAi + "," + cfg.stockSeats).split(",")) {
            if (!s.trim().isEmpty()) {
                offNet.add(s.split(":")[0].trim());
            }
        }
        final boolean noNetSeat = offNet.contains("0") && offNet.contains("1");
        final Net net = noNetSeat ? null : Net.load(weightsPath, matrixPath, CorpusFormat.layoutHash(), indexSig);
        final String weightsSha = noNetSeat ? "none" : sha256(weightsPath);
        System.out.println(noNetSeat ? "net  NONE: no seat is the net's (every seat Forge's AI or a stock player)"
                : "net  " + net.describe());
        System.out.println("weights " + (noNetSeat ? "none" : weightsPath) + "  sha256 " + weightsSha);

        final Net netB;
        final String weightsShaB;
        final String weightsBSpec = cfg.weightsB;
        if (noNetSeat && !weightsBSpec.isEmpty()) {
            throw new IllegalArgumentException("weights_b names a seat-1 net, but no seat is the net's");
        }
        if (weightsBSpec.isEmpty()) {
            netB = net;
            weightsShaB = weightsSha;
        } else {
            final java.nio.file.Path pb = Paths.get(weightsBSpec);
            netB = Net.load(pb, matrixPath, CorpusFormat.layoutHash(), indexSig);
            weightsShaB = sha256(pb);
            System.out.printf("ARENA: seat 0 = %s, seat 1 = %s -- this corpus is NOT valid R-NaD "
                    + "training data (two behaviour policies, so no single mu)%n",
                    weightsPath.getFileName(), pb.getFileName());
            System.out.println("weights_b " + pb + "  sha256 " + weightsShaB);
        }

        final Net solverValueNet;
        final String solverValueSpec = cfg.solverValue;
        if (solverValueSpec.isEmpty()) {
            solverValueNet = null;
        } else {
            final java.nio.file.Path pv = Paths.get(solverValueSpec);
            solverValueNet = loadSolverValueNet(pv, matrixPath, indexSig);
            final String svSha = sha256(pv);
            System.out.println("SOLVER VALUE NET " + pv + "  sha256 " + svSha);
            HandSolver.VALUE_TAG = svSha.substring(0, Math.min(12, svSha.length()));
        }
        // the pilot's own value head as the ablated seat's judge: the same file, loaded the way a judge is
        final Net ownJudge = Ablation.ownValue() && solverValueNet != null
                ? loadSolverValueNet(weightsPath, matrixPath, indexSig) : null;

        final java.nio.file.Path outDir = cfg.corpus;
        final CardTable cards = new CardTable(indexSig);
        // A ROLLOUT batch resumes its queue, rebuilt from what the corpus already holds (ResumeState); any other batch
        // resumes by match (MatchResume): a finished match inside the corpus checkpoint is kept, the rest play again.
        final boolean resumed = cfg.resume;
        final CorpusWriter writer = new CorpusWriter(outDir, cards, resumed);
        final java.util.Set<Integer> keptMatches = resumed && cfg.rollout <= 0
                ? MatchResume.load(outDir, writer.resumedGames()) : java.util.Set.of();
        // Only a batch that ran before (its matches_done.tsv is there) cuts the draw log: a serve JVM keeps one draw log
        // across its batches, and a batch starting fresh would otherwise drop the rows of the batches before it.
        if (resumed && cfg.rollout <= 0 && java.nio.file.Files.exists(outDir.resolve(MatchResume.FILE))) {
            // *** THE DRAW LOG IS CUT BACK WITH THE MATCHES. *** It lives outside the corpus (-Daz.drawlog), so
            // MatchResume never sees it: a match played again would leave its killed run's rows beside the new ones and
            // count those games twice. A row's game id is its match's game index, or that index + "v" + q for a variant.
            final long[] dl = DrawLog.retain(gid -> {
                final int v = gid.indexOf('v');
                try {
                    return keptMatches.contains(Integer.parseInt(v < 0 ? gid : gid.substring(0, v)));
                } catch (NumberFormatException e) {
                    Failures.fail("SelfPlay.drawLogRetain", e);
                    return true;
                }
            });
            if (dl[0] + dl[1] > 0) {
                System.out.printf("MATCHES RESUMED: the draw log keeps %,d rows of kept matches, drops %,d of matches "
                        + "played again%n", dl[0], dl[1]);
            }
        }
        if (cfg.rollout <= 0) {
            MatchResume.open(outDir, resumed);
        }
        // The FINISHED board, one row per seat, in its own corpus so no policy trainer can ever see
        // a row with no decision. -Daz.terminalcorpus=<dir>; unset = off. See NetAgent.recordTerminal.
        final String termDir = cfg.terminalCorpus;
        final CorpusWriter terminalWriter = termDir.isEmpty() ? null
                : new CorpusWriter(java.nio.file.Paths.get(termDir), cards);
        // *** -Daz.threads=N: N GAME THREADS IN ONE JVM, SHARING THE BIG READ-ONLY STRUCTURES. ***
        // The parallel ceiling is the per-worker READ WORKING SET, not allocation, not bandwidth
        // and not locks: with several processes the game thread stays RUNNING while burning far more
        // CPU for identical games, and a `chase` probe sized to what a worker holds reproduces the
        // curve. N PROCESSES means
        // N private copies of the card database, class metadata and JIT-compiled code. Threads make
        // that ONE copy, which is the fix rather than a mitigation.
        //
        // What stays shared: `net` (weights) and `cards` (the card table) -- the large read-only
        // structures, deliberately. What goes per thread: NetAgent's scratch buffers and RNG, the
        // decider (InheritableThreadLocal, so each game thread inherits its own worker's agent),
        // MyRandom (patched, or every game's shuffle would depend on the others' timing), and
        // CorpusWriter's per-game row buffers. Only the column append is shared, under a lock taken
        // once per GAME so a game's rows still land contiguously.
        // *** -Daz.forgeai=1 (or "0,1"): which seats Forge's own AI pilots. ***
        // EVALUATION ONLY. A corpus containing a Forge-AI seat is UNDEFINED for v-trace, not
        // merely off-policy: the heuristic AI has no behaviour distribution, so `mu` for its
        // decisions does not exist and pi/mu has no value. Self-play for training must leave this
        // unset -- both seats the net -- which is why the default is neither seat.
        final boolean[] forgeAiSeats = new boolean[]{false, false};
        final String azForgeAi = cfg.forgeAi;
        if (!azForgeAi.isEmpty()) {
            for (final String part : azForgeAi.split(",")) {
                final int seat = Integer.parseInt(part.trim());
                if (seat < 0 || seat >= forgeAiSeats.length) {
                    throw new IllegalArgumentException("-Daz.forgeai seat out of range: " + seat);
                }
                forgeAiSeats[seat] = true;
            }
            System.out.printf("EVAL MODE: Forge AI pilots seat(s) %s -- this corpus is NOT valid "
                    + "R-NaD training data (a heuristic seat has no mu)%n", azForgeAi);
        }
        // *** stockseats: which seats a stock player takes (GameSession.STOCK_KINDS: the calibration's rungs). ***
        // Set for the whole batch on GameSession before any game starts; ALWAYS set, so a batch without it clears what an
        // earlier batch in this JVM left. A stock seat is not a Forge-AI seat and not the net's.
        final String[] stockSeats = new String[]{null, null};
        if (!cfg.stockSeats.isEmpty()) {
            for (final String part : cfg.stockSeats.split(",")) {
                final String[] sk = part.trim().split(":");
                if (sk.length != 2 || !GameSession.STOCK_KINDS.contains(sk[1].trim())) {
                    throw new IllegalArgumentException("stockseats wants seat:kind with kind in " + GameSession.STOCK_KINDS
                            + ", got '" + part + "'");
                }
                final int seat = Integer.parseInt(sk[0].trim());
                if (seat < 0 || seat >= stockSeats.length) {
                    throw new IllegalArgumentException("stockseats seat out of range: " + seat);
                }
                if (forgeAiSeats[seat]) {
                    throw new IllegalArgumentException("seat " + seat + " is both a Forge-AI seat and a stock seat");
                }
                stockSeats[seat] = sk[1].trim();
            }
            System.out.printf("EVAL MODE: stock players take seat 0=%s seat 1=%s -- NOT training data%n",
                    stockSeats[0], stockSeats[1]);
        }
        GameSession.batchStockSeats = stockSeats;
        RandomController.FALLBACKS.set(0);

        final float temp = cfg.temp;
        final int dealRepeat = cfg.dealRepeat;
        final int pairOffset = cfg.pairOffset;
        // -Daz.dealindices / cmd "dealindices" = "3,17,44": game gi plays DEAL dealIndices[gi] -- the pairing and the
        // library seed that deal had in a full batch -- so chosen deals of an eval replay exactly, one game each.
        final int[] dealIndices = cfg.dealIndices;
        if (dealIndices != null) {
            System.out.printf("DEAL INDICES: %d chosen deals %s%n", dealIndices.length, cfg.dealIndicesSpec);
        }
        if (pairOffset > 0) {
            System.out.printf("PAIRING OFFSET: game gi plays pairing (%d + gi) %% n%n", pairOffset);
        }
        if (dealRepeat > 1) {
            System.out.printf("DEAL REPEAT: every deal is played %d times in a row%n", dealRepeat);
        }
        if (temp <= 0.0f) {
            System.out.println("GREEDY: temperature 0, argmax -- this corpus is NOT valid R-NaD "
                    + "training data (mu is 1 by construction, so pi/mu is meaningless)");
        }
        // *** THE RESOLVED X POLICY, PRINTED, because a default is invisible in run_conditions. ***
        // az.xexpand once defaulted to 0 while production passed 1, so everything launched outside the loop
        // ran a different X policy and nothing said so. tools/pilot_config.py reads this line.
        System.out.printf("X MODES: xexpand=%s%n", XExpand.MODE);
        System.out.printf("CONFIRM SOURCE: %s (a confirm's, optional trigger's and replacement's yes names the asking card)%n",
                ExternalController.CONFIRM_SOURCE ? "ON" : "off");
        System.out.println("LETHAL: ON (a net seat takes face burn/life loss that covers the opponent's life, copy-confirmed, and after blocks a pump whose repeatable total does)");
        // tools/pilot_config.py compares this line with every recorded pilot (retired fragments: its RETIRED).
        System.out.printf("OPP VIEW: %s | library zones %d (handzone=%s) | oppnet=%s%n",
                OppNetEstimate.ON ? "estimator nets" : OppEstimate.ON ? "estimate" : "oracle",
                ZoneEncode.NUM_LIB_ZONES,
                ZoneEncode.HAND_ZONE, OppNetEstimate.ON ? OppNetEstimate.DIR : "OFF");
        System.out.printf("GAME CAP: %d s per game (-Daz.gamecapsec); TURN LIMIT: %d (a draw); "
                        + "LOOP: %d forced windows in a row within a turn (a draw); "
                        + "TIME DRAW: %d s (-Daz.drawsec, a draw; 0 = off)%n",
                GAME_CAP_MS / 1000, GameSession.TURN_LIMIT, NetAgent.LOOP_FORCED, DRAW_MS / 1000);
        final int rollK = cfg.rollK;
        final int rollTopK = cfg.rollTopK;
        final int rollTrunc = cfg.rollTrunc;
        final double rollAim = cfg.rollAim;
        System.out.println("ROLLOUT AIM: " + (rollAim > 0 ? "base games aim replays at spell choices another spell beats "
                + "by >= " + rollAim + " one ply ahead (" + ("SOLVER value net")
                + ", az.aimvalue)" : "OFF"));
        System.out.println("ROLLOUT TRUNCATION: " + (rollTrunc > 0 ? "replays stop " + rollTrunc
                + " turns after the deviation (when the base game reached it)" : "OFF, replays play to the end"));
        final float rollMinP = cfg.rollMinP;
        final double rollDecidedW = cfg.rollDecidedW;
        final double rollDecidedV = cfg.rollDecidedV;
        final double rollDecidedPos = cfg.rollDecidedPos;
        final java.util.concurrent.atomic.AtomicInteger rollDecidedPicked = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.Set<String> rollSkip = cfg.rollSkip;
        final java.util.Map<String, Double> rollForce = cfg.rollForce;
        // *** NEVER BATCH A RESULT YOU ALREADY HAVE (the user: "we should *never* batch writing, we
        // should *always* flush whenever we get a result"). *** These lines used to accumulate in memory
        // and be written once at the end, so a batch that died just before its limit produced NOTHING --
        // a long pair farm was lost exactly that way, to a timeout, with every game already played. The
        // rows are appended and flushed as each game finishes; a killed batch now keeps everything it did.
        final java.util.concurrent.ConcurrentLinkedQueue<String> rollLines =
                new java.util.concurrent.ConcurrentLinkedQueue<>();
        final java.util.concurrent.atomic.AtomicInteger rollBases = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger rollDevs = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger rollDiverged = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger rollVetoed = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger rollChanged = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger rollTruncated = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicLong rollEligible = new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicLong rollSolverSkipped = new java.util.concurrent.atomic.AtomicLong();
        final boolean rollSkipSolver = rollSkip.contains("solver");
        final java.util.concurrent.atomic.AtomicInteger rollAttempted = new java.util.concurrent.atomic.AtomicInteger();
        if (rollK > 0) {
            if (temp > 0.0f) {
                throw new IllegalArgumentException("rollout mode needs temp 0 (greedy base and replays); got "
                        + temp);
            }
            System.out.printf("ROLLOUT: %d deviation replays per greedy base game, alternatives within top %d "
                    + "with p >= %.3f, never at %s; won positions (V > %.2f, or past %.0f%% of the game with V > 0; "
                    + "never a losing seat) sampled at weight %.2f; %d deals%n", rollK, rollTopK, rollMinP, rollSkip, rollDecidedV,
                    100 * rollDecidedPos, rollDecidedW, games / (rollK + 1));
            if (!rollForce.isEmpty()) {
                System.out.println("ROLLOUT: FORCED types (any top-" + rollTopK + " alternative, no p floor; "
                        + "sampling weight): " + rollForce);
            }
            System.out.printf("ROLLOUT: ordinary replays per base game %d (-Daz.rollord=%d)%n",
                    Curriculum.ordinaryReplays(rollK), Curriculum.ROLL_ORD);
        }
        final int threads = cfg.threads;
        final java.util.concurrent.atomic.AtomicInteger gamesDrawn = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger completedA =
                new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicLong decisionsA =
                new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicLong wallA =
                new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicLong encA = new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicLong netA = new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicLong scoreA = new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicInteger nextGame =
                new java.util.concurrent.atomic.AtomicInteger();
        // every game's lifecycle (begin, wait, classify, count, GameTimes line, corpus footer, close): GameRunner
        final GameRunner runner = new GameRunner(writer, completedA, gamesDrawn, decisionsA, wallA, encA, netA, scoreA);
        // *** -Daz.warmup=N: PLAY N GAMES BEFORE THE CLOCK STARTS. ***
        // The first games of a run are much slower than the last -- and the effect SCALES WITH THREAD
        // COUNT, because many threads hitting cold code contend on class loading and JIT. Those waits
        // are short and numerous, which is why they read as blocked time while safepoints, GC and
        // monitor events all measure near zero.
        //
        // So a short run at high N is mostly warmup, and warmup is WORSE at high N -- every
        // high-thread arm was penalised and the knee read lower than it is.
        //
        // Same threads and the same agents run both phases, so the JIT state, the class loader and
        // the projection memo all stay warm; only the counters reset. A barrier does the reset so
        // no worker is still adding to them when it happens.
        final int warmup = cfg.warmup;
        final long[] runStart = new long[1];
        final java.util.concurrent.CyclicBarrier warmDone =
                new java.util.concurrent.CyclicBarrier(threads, () -> {
                    completedA.set(0);
                    decisionsA.set(0);
                    wallA.set(0);
                    encA.set(0);
                    netA.set(0);
                    scoreA.set(0);
                    GameSession.CPU_NANOS.set(0);
                    GameSession.WALL_NANOS.set(0);
                    // The net's own counters were NOT in this reset, so every "us/call" and every
                    // trunk share-of-wall printed below has carried the warmup games. See
                    // Net.resetProf. The projection memo and the layer-0 block cache deliberately
                    // SURVIVE it: they stay warm across games in a real run, so a warm cache is the
                    // steady state being measured, not a thumb on the scale.
                    Net.resetProf();
                    CombatSolver.resetProf();
                    NetAgent.resetProf();
                    runStart[0] = System.nanoTime();
                    System.out.printf("=== warmup done (%d games); measuring %d ===%n",
                            warmup, games);
                });

        final long tRunStart = System.nanoTime();
        runStart[0] = tRunStart;
        GameTimes.reset();
        // per-batch counts: a serve JVM runs many batches
        MATCHES_FIRST_DONE.set(0);
        FILL_SEARCHED.set(0);
        FILL_FOUND.set(0);
        GameTimes.stream(outDir.resolve("games.tsv"), resumed);
        if (FILL_ON) {
            FillMatches.open(outDir.resolve("fill_matches.tsv"), resumed);
        }
        if (nVariants > 0) {
            VariantPairs.open(outDir.resolve("variant_pairs.tsv"), resumed);
        }
        if (BO3) {
            MatchLog.open(outDir.resolve("match.tsv"), resumed);
            Sideboarder.init();
        }
        // *** ROLLOUT WORK IS ONE SHARED QUEUE, NOT ONE DEAL PER WORKER (the user's design). *** A deal's replays
        // need only ITS base game (to follow its decisions up to the deviation); they are independent of each other.
        // They used to run back to back on the worker that played the base, so one slow deal was a six-game serial
        // straggler. Now every base is queued up front and a finished base queues its replays, longest base first,
        // for whichever worker is free. Replays still force the base's choices up to the deviation, so the prefix
        // does not depend on the worker that plays it.
        // -Daz.rollcombat: combat deviations per base game, on top of --rollouts policy ones. The solver's own
        // choices are the only ones its value head can learn to rank from.
        final int rollCombat = cfg.rollCombat;
        final java.nio.file.Path rollPath = outDir.resolve("rollouts.tsv");
        final AppendLog rollOut;
        final AppendLog baseOut;
        final ResumeState rs = resumed && rollK > 0 ? ResumeState.load(outDir, writer.resumedGames()) : null;
        if (rs != null && java.nio.file.Files.exists(rollPath)) {
            // *** THE DRAW LOG IS CUT BACK WITH THE ROLLOUT QUEUE. *** A base game writes its draw-log row as it ends,
            // before the corpus checkpoints it, so a killed batch can leave rows of bases this resume plays again; kept,
            // they would count those games twice. A base's row is "rollout-<deal>": it stays only when the deal's base is
            // kept (ResumeState.bases), which a resume never replays. Other ids are not this path's and stay. Only a
            // batch that ran before (its rollouts.tsv is there) cuts: a serve JVM keeps one draw log across batches.
            final long[] dl = DrawLog.retain(gid -> {
                if (!gid.startsWith("rollout-")) {
                    return true;
                }
                try {
                    return rs.bases.containsKey(Integer.parseInt(gid.substring("rollout-".length())));
                } catch (NumberFormatException e) {
                    return true;
                }
            });
            if (dl[0] + dl[1] > 0) {
                System.out.printf("ROLLOUT RESUMED: the draw log keeps %,d rows of kept bases, drops %,d of bases played "
                        + "again%n", dl[0], dl[1]);
            }
        }
        if (rollK > 0 || rollCombat > 0) {
            java.nio.file.Files.createDirectories(outDir);
            if (rs != null) {
                rs.rewrite(outDir);         // both files cut back to the kept bases, rollouts.tsv with its header
            }
            // a resumed batch continues the files rewrite() just cut back; a fresh one starts them empty
            final java.nio.file.Path basePath = outDir.resolve(ResumeState.BASES);
            rollOut = AppendLog.at(rollPath).header(ResumeState.ROLL_HEADER).resume(rs != null).onFail(e -> {
                throw new RuntimeException("cannot append to " + rollPath, e);
            }).open();
            baseOut = AppendLog.at(basePath).resume(rs != null).onFail(e -> {
                throw new RuntimeException("cannot append to " + basePath, e);
            }).open();
        } else {
            rollOut = null;
            baseOut = null;
        }
        final java.util.function.Consumer<String> emitBase = (ln) -> {
            if (baseOut != null) {
                baseOut.line(ln);
            }
        };
        // aimed.tsv: which replays were aimed, joined to rollouts.tsv on (deal, role). Appended and flushed. aimed.tsv,
        // probed.tsv and rollkeys.tsv start empty unless the batch resumes (sideLog): a fresh batch into a
        // reused directory would otherwise reload the earlier batch's aimed roles below and play those replays to the end.
        final AppendLog aimOut;
        if (rollK > 0 && rollAim > 0) {
            aimOut = sideLog(outDir.resolve("aimed.tsv"), rs != null, "deal\trole\tdev_t\tdev_alt\tbase_pick\tgap\n");
        } else {
            aimOut = null;
        }
        final java.util.function.Consumer<String> emitAim = (ln) -> {
            if (aimOut != null) {
                aimOut.line(ln);
            }
        };
        // probed.tsv: every aim probe of a base game with BOTH judges' best spell and gap over the pick, whichever one
        // aims, so the judges can be compared on the same decisions. Joined to aimed.tsv / rollouts.tsv on (deal, dev_t)
        // of role 0; a base re-played by a resume can repeat its lines, so readers keep one per (deal, dev_t).
        final AppendLog probeOut;
        if (rollK > 0 && rollAim > 0) {
            probeOut = sideLog(outDir.resolve("probed.tsv"), rs != null,
                    "deal\tdev_t\tseat\tpick\tpol_best\tpol_gap\tsol_best\tsol_gap\tjudge\n");
        } else {
            probeOut = null;
        }
        final String judge = "solver";
        final java.util.function.Consumer<String> emitProbe = (ln) -> {
            if (probeOut != null) {
                probeOut.line(ln);
            }
        };
        final java.util.function.Consumer<String> emitRoll = (ln) -> {
            if (rollOut != null) {
                rollOut.line(ln);           // flushed: a buffered result is a result you can still lose
            }
        };
        final java.util.concurrent.atomic.AtomicInteger rollCombatPlayed = new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.PriorityBlockingQueue<RollItem> rollQ = new java.util.concurrent.PriorityBlockingQueue<>();
        final java.util.concurrent.atomic.AtomicInteger rollOutstanding = new java.util.concurrent.atomic.AtomicInteger();
        final String branchSrcArg = cfg.branchSrc;
        final String branchPlanArg = cfg.branchPlan;
        if (rollK > 0 && !branchPlanArg.isEmpty()) {
            // *** BRANCH PAIRS. *** Every plan line is (deal, role, k, arm) of a pair in the SOURCE corpus: the replay
            // follows that deal's recorded base game to the deviation, takes the base pick (arm 0) or the pair's
            // alternative (arm 1), and branches re-determinised at the next turn with seed k (Branch.armAt). The same
            // k for both arms is one shared future. The rollouts.tsv role is role*1000 + k*2 + arm, so a line names
            // its pair, branch and arm; its `diverged` field says whether the prefix reproduced.
            final java.util.Map<Integer, ResumeState.Base> src =
                    ResumeState.loadAllBases(java.nio.file.Paths.get(branchSrcArg));
            int queued = 0;
            int missing = 0;
            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(branchPlanArg),
                    java.nio.charset.StandardCharsets.UTF_8)) {
                if (ln.isBlank() || ln.startsWith("deal")) {
                    continue;
                }
                final String[] f = ln.split("\t");
                final int di = Integer.parseInt(f[0].trim());
                final int role = Integer.parseInt(f[1].trim());
                final int k = Integer.parseInt(f[2].trim());
                final int arm = Integer.parseInt(f[3].trim());
                final ResumeState.Base b = src.get(di);
                int[] item = null;
                if (b != null) {
                    for (int[] it0 : b.items) {
                        if (it0[0] == role) {
                            item = it0;
                            break;
                        }
                    }
                }
                if (item == null) {
                    missing++;
                    continue;
                }
                final boolean combat = item[1] < 0;
                final int[] dev = combat || arm == 1 ? new int[]{item[1], item[2]}
                        : new int[]{item[1], b.rb.chosen[item[1]]};
                final RollItem ri = new RollItem(1, b.rb.seconds, di, role * 1000 + k * 2 + arm, dev, b.rb);
                ri.branchK = k;
                ri.branchArm = arm;
                rollQ.add(ri);
                queued++;
            }
            rollOutstanding.set(queued);
            System.out.printf("BRANCH PAIRS: %d replays queued from %s (%d plan lines had no such pair)%n",
                    queued, branchSrcArg, missing);
        }
        if (rollK > 0 && branchPlanArg.isEmpty()) {
            final int deals = games / (rollK + 1);
            // A resumed batch queues only what its corpus lacks: a deal whose base is kept queues its replays not yet
            // played, from the base's own record; any other deal is queued whole, as in a fresh batch.
            int queued = 0;
            // with -Daz.dealindices, the chosen deals of the batch by their own numbers: the pairing, the library seed,
            // the rollouts.tsv deal and every resume key are the deal's, so a rollout game the loop named
            // (rollout-<deal>-<role>) is replayed as that batch played it
            final int[] dealList = dealIndices != null ? dealIndices : java.util.stream.IntStream.range(0, deals).toArray();
            for (final int di : dealList) {
                final ResumeState.Base kb = rs == null ? null : rs.bases.get(di);
                if (kb == null) {
                    rollQ.add(new RollItem(0, 0.0, di, 0, null, null));
                    queued++;
                    continue;
                }
                for (int[] item : kb.items) {
                    if (!rs.done.contains(ResumeState.key(di, item[0]))) {
                        rollQ.add(new RollItem(1, kb.rb.seconds, di, item[0], new int[]{item[1], item[2]}, kb.rb));
                        queued++;
                    }
                }
            }
            rollOutstanding.set(queued);
            if (rs != null) {
                completedA.addAndGet(rs.lines);
                rollAttempted.addAndGet(rs.lines);
                rollBases.addAndGet(rs.bases.size());
                rollDevs.addAndGet(rs.lines - rs.bases.size());
                rollDiverged.addAndGet(rs.diverged);
                rollChanged.addAndGet(rs.changed);
                System.out.printf("ROLLOUT RESUMED: %,d games kept (%,d bases with their records), %,d games queued "
                        + "of %,d deals%n", rs.lines, rs.bases.size(), queued, deals);
            }
        }
        final Thread[] workers = new Thread[threads];
        for (int w = 0; w < threads; w++) {
            final int wid = w;
            workers[w] = new Thread(() -> {
                // ONE AGENT PER WORKER for every game it plays, so the projection memo survives
                // across games. Valid because entries are keyed on (card identity, features) and a
                // card in a given state projects to the same vector in any game.
                // The agent's library pools are per DECK PAIRING, so they are set per game rather
                // than once per worker. Everything else about the agent -- the projection memo
                // above all -- is deck-independent and stays warm across the whole run.
                final NetAgent agent = new NetAgent(new Net[]{net, netB}, new CardPool[]{
                        decks[pairings.get(0)[0]].getMain(),
                        decks[pairings.get(0)[1]].getMain()},
                        seed + 1000L * wid, temp, writer, cards);
                if (solverValueNet != null) {
                    agent.valuer().setSolverValueNet(solverValueNet);
                    if (ownJudge != null) {
                        agent.valuer().setJudges(cfg.ablateSeat == 1 ? solverValueNet : ownJudge,
                                cfg.ablateSeat == 0 ? solverValueNet : ownJudge);
                    }
                }
                // this worker's agent timers as last added to encA/netA/scoreA (addTimers)
                final long[] timersSeen = new long[3];
                // Bind on THIS worker, before any game thread is created, so the game thread
                // inherits this worker's agent rather than another worker's.
                ExternalController.setDefaultDecider(agent);
                if (rollK > 0) {
                    agent.keepProbs(true);
                    for (;;) {
                        final RollItem it;
                        try {
                            it = rollQ.poll(200, java.util.concurrent.TimeUnit.MILLISECONDS);
                        } catch (InterruptedException ie) {
                            Thread.currentThread().interrupt();
                            break;
                        }
                        if (it == null) {
                            if (rollOutstanding.get() == 0) {
                                break;
                            }
                            continue;
                        }
                        final int di = it.di;
                        final int role = it.role;
                        try {
                            final int[] pr = pairings.get((int) ((pairOffset + (long) di) % pairings.size()));
                            agent.setPools(new CardPool[]{decks[pr[0]].getMain(), decks[pr[1]].getMain()});
                            // A COMBAT item carries dev = {-1, declaration}: the POLICY never deviates (devT
                            // past the end of any game), and the solver takes its runner-up at that declaration.
                            final boolean isCombat = role != 0 && it.dev[0] < 0;
                            final NetAgent.Rollout ro = role == 0 ? null
                                    : new NetAgent.Rollout(isCombat ? Integer.MAX_VALUE : it.dev[0],
                                            isCombat ? -1 : it.dev[1], it.base.chosen, it.base.nCand,
                                            it.base.move);
                            if (isCombat) {
                                ro.combatAt = it.dev[1];
                            }
                            if (ro != null && it.branchK >= 0) {
                                ro.branchArm = true;
                                ro.combatBase = isCombat && it.branchArm == 0;
                            }
                            // Set on THIS thread before the game thread exists, which inherits it (Branch.STATE).
                            Branch.beginGame(it.branchK >= 0 ? it.branchK : -1L);
                            if (ro != null) {
                                ro.baseCombat = it.base.combatLog;
                                ro.baseAttack = it.base.attackLog;
                                ro.baseDamage = it.base.damageLog;
                                ro.baseLine = it.base.lineLog;
                                ro.baseStage = it.base.stageLog;
                            }
                            final boolean sampleLeg = ro != null && !isCombat && isSampleLeg(role);
                            if (sampleLeg) {
                                final int q = role / 100 - 1;
                                ro.redealSeed = LabelRedeal.seed(seed, di, role % 100, q / 2 + 1);
                                // A sample's two legs are compared with each other, never with the base: both stop at
                                // the label horizon whatever the base did.
                                if (rollTrunc > 0 && it.base.turn != null) {
                                    ro.truncTurn = it.base.turn[it.dev[0]] + rollTrunc;
                                    ro.truncSeat = it.base.seat[it.dev[0]];
                                }
                            }
                            if (ro != null && !isCombat && !sampleLeg && it.branchK < 0 && rollTrunc > 0
                                    && it.base.turn != null) {
                                final int t = it.dev[0];
                                final int s = it.base.seat[t];
                                final int stop = it.base.turn[t] + rollTrunc;
                                for (int i = t; i < it.base.turn.length; i++) {
                                    if (it.base.seat[i] == s && it.base.turn[i] >= stop) {
                                        ro.truncTurn = stop;          // the base leg reads a real V there too
                                        ro.truncSeat = s;
                                        break;
                                    }
                                }
                            }
                            agent.setAim(role == 0 ? rollAim : 0.0);
                            agent.setRollout(ro);
                            agent.setDealFilter(role == 0 && ROLL_NEED_ABIL);
                            rollAttempted.incrementAndGet();
                            final long t0 = System.nanoTime();
                            // the label every failure line carries (LogTag): the deal and its role (0 the base game)
                            GAME_LABEL.set("rollout-" + di + "-" + role);
                            final GameSession session = GameSession.create("rollout-" + di + "-" + role,
                                    List.of(deckPaths.get(pr[0]), deckPaths.get(pr[1])),
                                    forgeAiSeats, seed + di);
                            agent.resetCombatDecl();
                            final GameRunner.Game game = runner.start(agent, timersSeen, session, t0);
                            final int gid = game.gid;
                            int winner;
                            boolean truncated = false;
                            try {
                                // *** EVERY REPLAY WAITS ON ITS TRUNCATION FLAG, NOT ONLY ONE WITH A LABEL HORIZON. *** A vetoed
                                // deviation stops its game thread through the same flag (NetAgent: rollout.vetoed sets
                                // truncReached), horizon or not; a wait that watched only for game over sat on that dead game
                                // until the game cap. (GameRunner.Game.await: a replay's ro picks awaitOrTruncate.)
                                game.await(ro, "rollout-" + di + "-" + role, seed + di,
                                        deckPaths.get(pr[0]) + ";" + deckPaths.get(pr[1]));
                                truncated = game.truncated;
                                final boolean drawn = game.drawn;
                                winner = session.winnerSeat();
                                game.record(role == 0 ? "base" : "replay", "rollout-" + di + "-" + role, seed + di,
                                        deckPaths.get(pr[0]) + ";" + deckPaths.get(pr[1]));
                                if (truncated) {
                                    rollTruncated.incrementAndGet();
                                    winner = -2;              // rollouts.tsv: stopped at the label horizon
                                } else if (drawn) {
                                    winner = ROLL_DRAW;       // rollouts.tsv: a draw, a known outcome
                                }
                                if (agent.dealSkipped) {
                                    winner = -1;              // -Daz.rollneedabil: stopped before it played, no outcome
                                }
                                // The draw log takes BASE games only: a replay is a deliberately perturbed deck. This is
                                // the path the pilot step uses; a draw log instrumented only on the match path once came
                                // out empty for a whole generation of pilot games.
                                if (!DUMP_GAMELOG.isEmpty()) {
                                    dumpGameLog(session, gid, di, seed + di, deckPaths.get(pr[0]) + ";" + deckPaths.get(pr[1]),
                                            "none", "_role" + role);
                                }
                                if (role == 0 && !agent.dealSkipped) {   // a skipped deal was never played
                                    DrawLog.record(session, "rollout-" + di, winner,
                                            deckPaths.get(pr[0]), deckPaths.get(pr[1]));
                                    ForcedMulligan.record(session, winner,
                                            deckPaths.get(pr[0]), deckPaths.get(pr[1]));
                                }
                            } finally {
                                game.close();
                            }
                            agent.setRollout(null);
                            if (role == 0) {
                                final java.util.List<NetAgent.Decision> ds = agent.decisions();
                                final int n = ds.size();
                                final RollBase rb = new RollBase(n);
                                final java.util.List<Integer> eligible = new java.util.ArrayList<>();
                                final java.util.Set<Integer> holdPoints = new java.util.HashSet<>();
                                final java.util.Set<Integer> eotPoints = new java.util.HashSet<>();
                                final java.util.Map<Integer, int[]> alts = new java.util.HashMap<>();
                                final java.util.Map<Integer, int[]> otherHolds = new java.util.HashMap<>();
                                for (int i = 0; i < n; i++) {
                                    final NetAgent.Decision d = ds.get(i);
                                    rb.chosen[i] = d.chosen;
                                    rb.turn[i] = d.turn;
                                    rb.nCand[i] = d.nCandidates;
                                    rb.move[i] = d.moveId;
                                    rb.seat[i] = d.seat;
                                    rb.type[i] = d.type;
                                    rb.probs[i] = d.probs;
                                    final boolean bySolver = rollSkipSolver && d.solver != null;
                                    if (bySolver && !rollSkip.contains(d.type)) {
                                        rollSolverSkipped.incrementAndGet();
                                    }
                                    final int[] holds = rollSkip.contains(d.type) || bySolver ? new int[0]
                                            : holdAlternatives(d);
                                    if (holds.length > 0) {
                                        holdPoints.add(i);
                                    }
                                    final int[] eot = rollSkip.contains(d.type) || bySolver || holds.length > 0
                                            || ROLL_EOT <= 0 || d.eotIdx == null ? new int[0] : d.eotIdx;
                                    if (eot.length > 0) {
                                        eotPoints.add(i);
                                    }
                                    final int[] alt = rollSkip.contains(d.type) || bySolver ? new int[0]
                                            : holds.length > 0 ? holds
                                            : eot.length > 0 ? eot
                                            : plausibleAlternatives(d.probs, d.chosen, rollTopK,
                                                    rollForce.containsKey(d.type) ? 0f : rollMinP);
                                    final int[] other = rollSkip.contains(d.type) || bySolver || holds.length > 0
                                            ? new int[0] : otherHoldAlternatives(d);
                                    if (other.length > 0) {
                                        otherHolds.put(i, other);
                                    }
                                    if (alt.length > 0 || other.length > 0) {
                                        eligible.add(i);
                                        alts.put(i, alt);
                                    }
                                }
                                rb.game = gid;
                                rb.winner = winner;
                                rb.combatLog = agent.combatLog.toArray(new int[0][]);
                                rb.attackLog = agent.attackLog.toArray(new int[0][]);
                                rb.damageLog = agent.damageLog.toArray(new int[0][]);
                                rb.lineLog = agent.lineLog.toArray(new int[0][]);
                                rb.stageLog = agent.stageLog.toArray(new int[0][]);
                                rb.seconds = (System.nanoTime() - t0) / 1e9;
                                rollBases.incrementAndGet();
                                rollEligible.addAndGet(eligible.size());
                                emitRoll.accept(di + "\t0\t" + gid + "\t" + winner
                                        + "\t-1\t-1\t-1\t-1\t0\t0\t0\t" + gid + "\t-\t" + n + "\t-1");
                                // Queued only AFTER the base's record is on disk, so any replay a resume finds has
                                // the record it needs to be re-queued from.
                                final java.util.List<RollItem> newItems = new java.util.ArrayList<>();
                                if (decided(winner)) {     // an unfinished base has nothing to compare against
                                    // Deal-seeded, so a re-run of this batch picks the same deviations.
                                    final java.util.Random pick = new java.util.Random(seed * 1_000_003L + di);
                                    if (rollDecidedW == 1.0 && rollForce.isEmpty() && holdPoints.isEmpty() && otherHolds.isEmpty()
                                            && eotPoints.isEmpty()) {
                                        java.util.Collections.shuffle(eligible, pick);
                                    } else {
                                        // Efraimidis-Spirakis: key = u^(1/w), take the largest keys.
                                        final java.util.Map<Integer, Double> key = new java.util.HashMap<>();
                                        for (int t : eligible) {
                                            final NetAgent.Decision d = ds.get(t);
                                            final boolean decided = wonPosition(d.value, t, n, rollDecidedV, rollDecidedPos);
                                            final double dw = (decided ? rollDecidedW : 1.0)
                                                    * (holdPoints.contains(t) ? ROLL_HOLD
                                                    : eotPoints.contains(t) ? ROLL_EOT
                                                    : alts.get(t).length == 0 ? ROLL_HOLD_OTHER  // holds only
                                                    : rollForce.getOrDefault(d.type, 1.0));
                                            key.put(t, Math.pow(pick.nextDouble(), 1.0 / dw));
                                        }
                                        eligible.sort((p, q) -> Double.compare(key.get(q), key.get(p)));
                                    }
                                    // *** COMBAT DEVIATIONS (memory combat-is-absent-from-the-deviations). ***
                                    // The solver -- not the policy -- declares combat, so these choices were absent
                                    // from the corpus and no replay ever tested one, which left the value head that
                                    // RANKS them learning only from spell outcomes. Schedule --roll-combat of this
                                    // game's declarations, preferring the CLOSEST calls: a declaration the head
                                    // already separates by a mile teaches it nothing, while the ones it nearly tied
                                    // are exactly where its ranking is worth measuring.
                                    rb.combatRows = new java.util.ArrayList<>(agent.combatRows);
                                    rb.combatVals = new java.util.ArrayList<>(agent.combatVals);
                                    // *** SAMPLED, NOT CLOSEST-FIRST. *** Taking the tightest calls first looked
                                    // right -- they are where the ranking is hardest -- but it makes the sample the
                                    // low tail of the margin distribution BY CONSTRUCTION, so nothing can be said
                                    // about the decisions the head is confident about, and a trainer fed only
                                    // near-ties learns only near-ties. Deal-seeded, so a re-run picks the same ones.
                                    final java.util.List<Integer> cIdx = new java.util.ArrayList<>();
                                    for (int i = 0; i < rb.combatRows.size(); i++) {
                                        cIdx.add(i);
                                    }
                                    java.util.Collections.shuffle(cIdx, new java.util.Random(seed * 7_919L + di));
                                    final int nCombat = Math.min(rollCombat, cIdx.size());
                                    for (int k = 0; k < nCombat; k++) {
                                        final int[] row = rb.combatRows.get(cIdx.get(k));
                                        newItems.add(new RollItem(1, rb.seconds, di, -(k + 1),
                                                new int[]{-1, row[0]}, rb));
                                    }
                                    for (int i = 0; i < n; i++) {
                                        final NetAgent.Decision pd = ds.get(i);
                                        if (pd.probed) {
                                            emitProbe.accept(di + "\t" + i + "\t" + pd.seat + "\t" + pd.chosen + "\t"
                                                    + pd.polBest + "\t" + String.format("%.4f", pd.polGap) + "\t"
                                                    + pd.solBest + "\t" + String.format("%.4f", pd.solGap) + "\t" + judge);
                                        }
                                    }
                                    final java.util.List<Integer> aimed = new java.util.ArrayList<>();
                                    for (int i = 0; i < n; i++) {
                                        if (ds.get(i).aimAlt >= 0 && !rollSkip.contains(ds.get(i).type)
                                                && !(rollSkipSolver && ds.get(i).solver != null)) {
                                            aimed.add(i);
                                        }
                                    }
                                    aimed.sort((p, q) -> Float.compare(ds.get(q).aimGap, ds.get(p).aimGap));
                                    final int nAim = Math.min(rollK, aimed.size());
                                    for (int k = 0; k < nAim; k++) {
                                        final int t = aimed.get(k);
                                        newItems.add(new RollItem(1, rb.seconds, di, k + 1,
                                                new int[]{t, ds.get(t).aimAlt}, rb));
                                        emitAim.accept(di + "\t" + (k + 1) + "\t" + t + "\t" + ds.get(t).aimAlt + "\t"
                                                + ds.get(t).chosen + "\t" + String.format("%.4f", ds.get(t).aimGap));
                                    }
                                    eligible.removeAll(new java.util.HashSet<>(aimed.subList(0, nAim)));
                                    for (int k = 0; k < Math.min(Math.max(0, Curriculum.ordinaryReplays(rollK) - nAim), eligible.size()); k++) {
                                        final int t = eligible.get(k);
                                        final int[] alt = alts.get(t);
                                        final int[] other = otherHolds.get(t);
                                        final boolean toOther = other != null
                                                && (alt.length == 0 || pick.nextDouble() < ROLL_HOLD_OTHER);
                                        final int[] from = toOther ? other : alt;
                                        final int[] dev = {t, from[pick.nextInt(from.length)]};
                                        if (toOther) {
                                            ROLL_HOLD_OTHER_POINTS.incrementAndGet();
                                        }
                                        if (holdPoints.contains(t)) {
                                            ROLL_HOLD_POINTS.incrementAndGet();
                                        }
                                        if (eotPoints.contains(t) && !toOther) {
                                            ROLL_EOT_POINTS.incrementAndGet();
                                        }
                                        if (wonPosition(ds.get(t).value, t, n, rollDecidedV, rollDecidedPos)) {
                                            rollDecidedPicked.incrementAndGet();
                                        }
                                        newItems.add(new RollItem(1, rb.seconds, di, nAim + k + 1, dev, rb));
                                    }
                                    // *** THE CURRICULA'S EXTRA REPLAYS, ON TOP OF THE ORDINARY ONES (Curriculum.TABLE). *** Each
                                    // row takes up to its count of decisions of its kind no earlier replay used, chosen
                                    // deal-seeded so a resumed batch picks the same ones; rows in table order, after the
                                    // ordinary replays, so the draws from `pick` keep their order.
                                    final int nOrd = Math.min(Math.max(0, Curriculum.ordinaryReplays(rollK) - nAim), eligible.size());
                                    final java.util.Set<Integer> used = new java.util.HashSet<>(eligible.subList(0, nOrd));
                                    used.addAll(aimed.subList(0, nAim));
                                    int nExtra = 0;
                                    for (final Curriculum cur : Curriculum.TABLE) {
                                        for (final int[] dv : cur.schedule(ds, used, rollSkip, rollSkipSolver, seed, di, pick)) {
                                            newItems.add(new RollItem(1, rb.seconds, di, nAim + nOrd + nExtra + 1, dv, rb));
                                            nExtra++;
                                        }
                                    }
                                }
                                emitBase.accept(ResumeState.encode(di, rb, newItems));
                                for (RollItem ni : newItems) {
                                    rollOutstanding.incrementAndGet();
                                    rollQ.add(ni);
                                }
                            } else if (isCombat) {
                                final RollBase rb = it.base;
                                final int declIdx = it.dev[1];
                                int[] row = null;
                                float[] val = null;
                                for (int i = 0; i < rb.combatRows.size(); i++) {
                                    if (rb.combatRows.get(i)[0] == declIdx) {
                                        row = rb.combatRows.get(i);
                                        val = rb.combatVals.get(i);
                                        break;
                                    }
                                }
                                // BAD = the deviation never landed: the game reached its end without that
                                // declaration, so nothing was tested and the pair is not a comparison.
                                // ...or the replay was not at the base's position when it got there: a policy
                                // choice or a pianoed declaration before it differed (seen[4]), or the solver saw
                                // other options, or another pick or runner-up, at the deviation itself.
                                final int[] seen = agent.combatDevSeen;
                                final boolean bad = row == null || !agent.combatDeviated || seen == null || seen[4] != 0
                                        || seen[0] != row[1] || seen[1] != row[2] || seen[2] != row[3] || seen[3] != row[4];
                                rollDevs.incrementAndGet();
                                if (bad) {
                                    rollDiverged.incrementAndGet();
                                } else if (decided(winner) && winner != rb.winner) {
                                    rollChanged.incrementAndGet();
                                }
                                rollCombatPlayed.incrementAndGet();
                                emitRoll.accept(di + "\t" + role + "\t" + gid + "\t" + winner + "\t" + declIdx
                                        + "\t" + (row == null ? -1 : row[5]) + "\t" + (row == null ? -1 : row[4])
                                        + "\t" + (row == null ? -1 : row[3])
                                        + "\t" + (val == null ? 0f : val[1]) + "\t" + (val == null ? 0f : val[0])
                                        + "\t" + (bad ? 1 : 0) + "\t" + rb.game
                                        + "\t" + (row != null && row[1] == 1 ? "combat_attack" : "combat_block")
                                        + "\t" + agent.decisions().size()
                                        + "\t" + (row == null ? -1 : row[6]));
                            } else {
                                final RollBase rb = it.base;
                                final int t = ro.devT;
                                final boolean bad = ro.diverged || ro.vetoed || ro.deviatedAt != t;
                                rollDevs.incrementAndGet();
                                if (ro.vetoed) {
                                    rollVetoed.incrementAndGet();
                                } else if (bad) {
                                    rollDiverged.incrementAndGet();
                                } else if (!isSampleLeg(role) && decided(winner) && winner != rb.winner) {
                                    rollChanged.incrementAndGet();
                                }
                                emitRoll.accept(di + "\t" + role + "\t" + gid + "\t" + winner + "\t" + t
                                        + "\t" + rb.seat[t] + "\t" + (ro.altPlayed >= 0 ? ro.altPlayed : ro.devAlt) + "\t" + rb.chosen[t]
                                        + "\t" + rb.probs[t][(ro.altPlayed >= 0 ? ro.altPlayed : ro.devAlt)] + "\t" + rb.probs[t][rb.chosen[t]]
                                        + "\t" + (ro.vetoed ? 2 : bad ? 1 : 0) + "\t" + rb.game + "\t" + rb.type[t]
                                        + "\t" + agent.decisions().size() + "\t-1");
                            }
                        } catch (Exception e) {
                            throw new RuntimeException("worker " + wid + " failed on rollout deal " + di
                                    + " role " + role, e);
                        } finally {
                            rollOutstanding.decrementAndGet();
                        }
                    }
                    agent.keepProbs(false);
                    agent.setRollout(null);
                    return;
                }
                boolean azCrossed = warmup == 0;
                for (;;) {
                    final int gi = nextGame.getAndIncrement();
                    if (gi >= warmup + games) {
                        return;
                    }
                    if (keptMatches.contains(gi)) {
                        continue;                                    // finished before the stop, kept (MatchResume)
                    }
                    // First game past the warmup: sync with the other workers so none of them is
                    // still mid-game and adding to the counters when they are reset. Timed out
                    // rather than indefinite -- a run with fewer measured games than threads would
                    // otherwise hang here instead of saying so.
                    if (!azCrossed && gi >= warmup) {
                        azCrossed = true;
                        try {
                            warmDone.await(120, java.util.concurrent.TimeUnit.SECONDS);
                        } catch (Exception e) {
                            throw new RuntimeException("warmup barrier: needs at least one "
                                    + "measured game per thread (games=" + games + ", threads="
                                    + threads + ")", e);
                        }
                    }
                    final long t0 = System.nanoTime();
                    try {
                    // BOTH SEATS ARE THE NET. Self-play over the learning policy is what R-NaD
                    // requires: Forge's heuristic AI has no mu, so a corpus containing its
                    // decisions is undefined for v-trace rather than merely off-policy.
                    // *** WITH -Daz.branchturn, THE GAME INDEX SELECTS THE ROLLOUT, NOT THE DEAL. ***
                    // The noise-floor measurement replays ONE deal many times, so every game in the
                    // batch must pin the same pairing and the same library seed; gi becomes the
                    // rollout id that Branch diverges on. Without this pinning each game would be a
                    // different deal and there would be nothing to average over.
                    final int dealIdx = dealIndices != null ? dealIndices[gi % dealIndices.length]
                            : Branch.enabled() ? Branch.DEAL + gi / Math.max(1, Branch.ROLLOUTS) : gi / dealRepeat;
                    final int pairIdx = (int) ((pairOffset + (long) dealIdx) % pairings.size());
                    final int[] pair = pairings.get(pairIdx);
                    // VARIANT PAIRS: {seat, variant decks...} of this pairing, or null. With variants the base game is
                    // slot-held and its exposure, result and fingerprint are kept for the replays after the match
                    final int[] variants = pairVariants[pairIdx];
                    final int vSeat = variants != null ? variants[0] : -1;
                    boolean[] vSeen = null;
                    long[] vFp = null;
                    double vBaseRes = -1.0;
                    long vSeed = 0L;
                    List<String> vBaseSlots = null;
                    List<String> vOppSlots = null;
                    // -Daz.bo3: the pair is a MATCH (BO3), played as FORGE plays one (GameSession.continueMatch): game 1
                    // is the plain game, identical to a run without the flag; games 2 and 3 are the same Forge Match's
                    // next games on fresh seeds, the loser choosing who goes first and each seat asked to sideboard.
                    // Seats never change within a match.
                    final int[] matchWins = new int[2];             // by seat
                    int prevLoser = -1;                              // seat that lost the previous game
                    GameSession prevSession = null;
                    // by seat: what it knew of the opponent when the previous game ended
                    @SuppressWarnings("unchecked")
                    final Map<String, Double>[] knownUnseen = new Map[2];
                    @SuppressWarnings("unchecked")
                    final Map<String, Integer>[] knownShown = new Map[2];
                    // the match's steps: game 1, then games 2 and 3 of a best-of-3 (it stops once decided)
                    final int[] steps = BO3 ? new int[]{1, 2, 3} : new int[]{1};
                    // -Daz.fillgroups: the match's seeds come from the pair's shared key, so its partner match (the other
                    // fill, the same opponent) plays the same seeds; game 1's library is slot-aligned to the pair's lower
                    // deck and its deal searched so a slot where the two fills differ is near the top -- both matches
                    // compute the same base, alt and search, so they play the same deal
                    final int fs = FILL_ON ? (fillGroup[pair[0]] >= 0 ? 0 : 1) : -1;
                    final long mseed = seed + (FILL_ON ? pair[2] : dealIdx);
                    List<String> fillSlots = null;
                    long fillSeed = mseed;
                    boolean fillSearched = false;
                    if (FILL_ON) {
                        if (forgeAiSeats.length > fs && forgeAiSeats[fs]) {
                            throw new IllegalStateException("-Daz.fillgroups: a fill is on a Forge seat");
                        }
                        final int self = pair[fs];
                        final int base = Math.min(self, pair[3]);
                        final int alt = Math.max(self, pair[3]);
                        final List<String> baseSlots = GameSession.canonicalSlots(decks[base]);
                        final List<String> altSlots = GameSession.alignedSlots(baseSlots, decks[alt]);
                        fillSlots = self == base ? baseSlots : altSlots;
                        for (int kd = 0; kd < SlotDeals.BOARD_TRIES; kd++) {
                            final long cand = mseed + kd * (1L << 32);      // past every key, inside the stride
                            if (SlotDeals.changedTopPos(cand, fs, baseSlots, altSlots) < SlotDeals.BOARD_TOPN) {
                                fillSeed = cand;
                                fillSearched = true;
                                FILL_FOUND.incrementAndGet();
                                break;
                            }
                        }
                        FILL_SEARCHED.incrementAndGet();
                    }
                    final List<Integer> matchGames = new java.util.ArrayList<>();   // corpus game ids, for MatchResume
                    for (final int mg : steps) {
                    if (mg > 1 && (matchWins[0] == 2 || matchWins[1] == 2)) {
                        break;                                       // decided: no game 3 without a deviation to learn
                    }
                    if (mg > 1 && prevLoser < 0) {
                        break;                                       // a drawn or unfinished game ends the match
                    }
                    final int[] pr = pair;
                    final long gameSeed = mg == 1 ? (FILL_ON ? fillSeed : mseed)
                            : mseed + mg * BO3_SEED_STRIDE;
                    final String label = mg == 1 ? "selfplay-" + gi : "selfplay-" + gi + "-g" + mg;
                    final boolean[] forgeSeats = new boolean[]{forgeAiSeats.length > 0 && forgeAiSeats[0],
                            forgeAiSeats.length > 1 && forgeAiSeats[1]};
                    // games 2 and 3: built from slot lists in every arm (the main's, or the board's with each card moved
                    // in written into the slot it replaced), so an arm with -Daz.sideboarder and one without deal the
                    // same library order and differ only in the swapped cards. Only our seats board.
                    // The previous game's loser goes first: Forge asks it, and every controller here answers "play".
                    final String[] boardLog = {"", ""};
                    final forge.deck.Deck[] presented = new forge.deck.Deck[2];
                    @SuppressWarnings("unchecked")
                    final List<String>[] slotsOf = new List[2];
                    @SuppressWarnings("unchecked")
                    final List<forge.item.PaperCard>[] planned = new List[2];
                    for (int s = 0; s < 2; s++) {
                        presented[s] = decks[pr[s]];
                        if (mg > 1) {
                            slotsOf[s] = GameSession.canonicalSlots(decks[pr[s]]);
                            planned[s] = decks[pr[s]].getMain().toFlatList();   // the main again, unless boarded
                        }
                        if (mg > 1 && Sideboarder.ON && !forgeSeats[s]) {
                            final String id = java.nio.file.Path.of(deckPaths.get(pr[s])).getFileName().toString()
                                    .replaceFirst("[.]dck$", "");
                            final Sideboarder.Board bd = Sideboarder.board(decks[pr[s]], id, knownUnseen[s], knownShown[s],
                                    s == prevLoser, mg, gameSeed * 31 + s, false);
                            presented[s] = bd.deck();
                            boardLog[s] = bd.diff();
                            slotsOf[s] = bd.slots();
                            planned[s] = bd.deck().getMain().toFlatList();
                        }
                        if (mg > 1 && forgeSeats[s]) {
                            planned[s] = null;                               // Forge's seat sideboards as Forge does
                        }
                    }
                    if (FILL_ON && mg == 1) {
                        for (int s = 0; s < 2; s++) {
                            presented[s] = decks[pr[s]];
                            slotsOf[s] = s == fs ? fillSlots : GameSession.canonicalSlots(decks[pr[s]]);
                        }
                    }
                    if (variants != null && mg == 1) {
                        for (int s = 0; s < 2; s++) {
                            presented[s] = decks[pr[s]];
                            slotsOf[s] = GameSession.canonicalSlots(decks[pr[s]]);
                        }
                    }
                    final String gamePaths = deckPaths.get(pr[0]) + ";" + deckPaths.get(pr[1]);
                    GAME_LABEL.set(label);
                    agent.setPools(new CardPool[]{presented[0].getMain(), presented[1].getMain()});
                    if (Branch.enabled()) {
                        Branch.beginGame(gi % Math.max(1, Branch.ROLLOUTS));
                    }
                    final long tg = mg == 1 ? t0 : System.nanoTime();
                    // dealplans (run file): this pairing is a recorded game, played again on its own deal (Deal)
                    if (DEAL_PLANS != null && mg == 1) {
                        final Deal.Plan plan = DEAL_PLANS.get(pairIdx);
                        if (plan != null) {
                            Deal.plan(label, plan);
                        }
                    }
                    final GameSession session = mg > 1
                            ? GameSession.continueMatch(label, prevSession, gameSeed, planned,
                                    slotsOf[0], slotsOf[1])
                            : FILL_ON
                            ? GameSession.create(label, presented[0], presented[1], forgeAiSeats, gameSeed, slotsOf[0],
                                    slotsOf[1])
                            : variants != null
                            ? GameSession.create(label, presented[0], presented[1], forgeAiSeats, gameSeed, slotsOf[0],
                                    slotsOf[1], List.of(deckPaths.get(pr[0]), deckPaths.get(pr[1])))
                            : GameSession.create(label, List.of(deckPaths.get(pr[0]), deckPaths.get(pr[1])),
                                    forgeAiSeats, gameSeed);
                    prevSession = session;
                    final GameRunner.Game game = runner.start(agent, timersSeen, session, tg);
                    try {
                        game.await(null, label, gameSeed, gamePaths);
                        final boolean over = game.over;
                        final boolean drawn = game.drawn;
                        if ((over || drawn) && mg == 1) {
                            MATCHES_FIRST_DONE.incrementAndGet();
                        }
                        System.out.printf("game %d: %s over=%s  %.1f s  %s%n    %s%n", gi,
                                session.resultSummary(), over, game.wallNanos / 1e9, agent.stats(),
                                agent.memoStats());
                        if (!DUMP_GAMELOG.isEmpty()) {
                            dumpGameLog(session, gi, dealIdx, seed + dealIdx,
                                    deckPaths.get(pr[0]) + ";" + deckPaths.get(pr[1]), java.util.Arrays.toString(forgeAiSeats));
                        }
                        game.record("selfplay", label, gameSeed, gamePaths);
                        matchGames.add(game.gid);
                        // BEFORE session.close(): the loser is still at <= 0 life and the board is
                        // the one that ended the game. See NetAgent.recordTerminal.
                        agent.recordTerminal(terminalWriter, session.liveGame(), session.winnerSeat());
                        if (mg == 1) {
                            DrawLog.record(session, String.valueOf(gi), session.winnerSeat(),
                                    deckPaths.get(pr[0]), deckPaths.get(pr[1]));
                            ForcedMulligan.record(session, session.winnerSeat(),
                                    deckPaths.get(pr[0]), deckPaths.get(pr[1]));
                            if (variants != null) {
                                // what the variants' replays need from the base game, read before the session closes
                                vSeen = session.slotExposure()[vSeat];
                                vFp = session.turnFingerprints();
                                vBaseRes = (over || drawn) ? VariantPairs.result(session.winnerSeat(), drawn, vSeat) : -1.0;
                                vSeed = gameSeed;
                                vBaseSlots = slotsOf[vSeat];
                                vOppSlots = slotsOf[1 - vSeat];
                            }
                        } else {
                            ForcedMulligan.discard(session);     // a postboard opener is not a game-1 opener
                        }
                        final int ws = session.winnerSeat();
                        prevLoser = ws == 0 || ws == 1 ? 1 - ws : -1;
                        if (ws == 0 || ws == 1) {
                            matchWins[ws]++;
                        }
                        if (BO3) {
                            final Map<String, Integer> shownBy1 = revealed(session, 1);
                            final Map<String, Integer> shownBy0 = revealed(session, 0);
                            MatchLog.game(gi, mg, label, agent.gameId(), deckPaths.get(pr[0]), deckPaths.get(pr[1]),
                                    ws, gameSeed, matchWins, shownBy1, shownBy0, agent.lastOppPool(0),
                                    agent.lastOppPool(1), boardLog[0], boardLog[1], forgeSeats, session.firstSeat());
                            for (int s = 0; s < 2; s++) {
                                knownUnseen[s] = agent.lastOppPool(s);
                                knownShown[s] = s == 0 ? shownBy1 : shownBy0;
                            }
                        }
                    } finally {
                        game.close();
                    }
                    }
                    if (FILL_ON) {
                        // the fill's match: won (2 games first), lost, or -1 when a game did not finish and ended it
                        final double fillRes = matchWins[fs] >= 2 ? 1.0 : matchWins[1 - fs] >= 2 ? 0.0 : -1.0;
                        FillMatches.write(FillMatches.line(gi, fs, fillGroup[pair[fs]], fillK[pair[fs]], fillK[pair[3]],
                                pair[2], deckId(deckPaths.get(pair[fs])), deckId(deckPaths.get(pair[1 - fs])), fillSeed,
                                fillSearched, matchWins[fs], matchWins[1 - fs], fillRes));
                    }
                    if (variants != null) {
                        // VARIANT PAIRS: each variant replays the base game's deal in seat vSeat's place, slot-aligned to
                        // the base deck, only when one of its changed slots was seen (VariantPairs)
                        final List<String> vLines = new java.util.ArrayList<>();
                        final String baseId = deckId(deckPaths.get(pair[vSeat]));
                        final String oppId = deckId(deckPaths.get(pair[1 - vSeat]));
                        for (int q = 1; q < variants.length; q++) {
                            final int vd = variants[q];
                            final List<String> altSlots = vBaseSlots == null ? null
                                    : GameSession.alignedSlots(vBaseSlots, decks[vd]);
                            final String swapCol = altSlots == null ? "" : VariantPairs.swaps(vBaseSlots, altSlots, vSeen);
                            final boolean play = vBaseRes >= 0 && altSlots != null
                                    && SlotDeals.changedSlotSeen(vSeen, vBaseSlots, altSlots);
                            double vRes = -1.0;
                            boolean same = false;
                            if (play) {
                                final String vLabel = "selfplay-" + gi + "-v" + q;
                                final forge.deck.Deck[] pres = new forge.deck.Deck[2];
                                @SuppressWarnings("unchecked")
                                final List<String>[] sl = new List[2];
                                pres[vSeat] = decks[vd];
                                pres[1 - vSeat] = decks[pair[1 - vSeat]];
                                sl[vSeat] = altSlots;
                                sl[1 - vSeat] = vOppSlots;
                                final String p0 = vSeat == 0 ? deckPaths.get(vd) : deckPaths.get(pair[0]);
                                final String p1 = vSeat == 1 ? deckPaths.get(vd) : deckPaths.get(pair[1]);
                                GAME_LABEL.set(vLabel);
                                agent.setPools(new CardPool[]{pres[0].getMain(), pres[1].getMain()});
                                final long tv = System.nanoTime();
                                // the estimator's field from the PAIRING's decks: a variant's own file may lie outside
                                // its format's directory
                                final GameSession vs = GameSession.create(vLabel, pres[0], pres[1], forgeAiSeats, vSeed,
                                        sl[0], sl[1], List.of(deckPaths.get(pair[0]), deckPaths.get(pair[1])));
                                final GameRunner.Game vg = runner.start(agent, timersSeen, vs, tv);
                                try {
                                    vg.await(null, vLabel, vSeed, p0 + ";" + p1);
                                    final boolean vOver = vg.over;
                                    final boolean vDrawn = vg.drawn;
                                    System.out.printf("game %d variant %d: %s over=%s  %.1f s%n", gi, q, vs.resultSummary(),
                                            vOver, vg.wallNanos / 1e9);
                                    if (!DUMP_GAMELOG.isEmpty()) {
                                        dumpGameLog(vs, gi, dealIdx, vSeed, p0 + ";" + p1, java.util.Arrays.toString(forgeAiSeats),
                                                "_v" + q);
                                    }
                                    vg.record("selfplay", vLabel, vSeed, p0 + ";" + p1);
                                    matchGames.add(vg.gid);
                                    agent.recordTerminal(terminalWriter, vs.liveGame(), vs.winnerSeat());
                                    DrawLog.record(vs, gi + "v" + q, vs.winnerSeat(), p0, p1);
                                    ForcedMulligan.discard(vs);
                                    vRes = (vOver || vDrawn) ? VariantPairs.result(vs.winnerSeat(), vDrawn, vSeat) : -1.0;
                                    same = vFp != null && GameSession.divergenceTurn(vFp, vs.turnFingerprints()) < 0;
                                } finally {
                                    vg.close();
                                }
                            }
                            vLines.add(VariantPairs.line(gi, dealIdx, vSeed, vSeat, baseId, deckId(deckPaths.get(vd)),
                                    oppId, vBaseRes, vRes, play, same, swapCol));
                        }
                        VariantPairs.write(vLines);
                    }
                    MatchResume.done(gi, matchGames);
                    } catch (Exception e) {
                        // A worker that dies silently leaves the run short with no explanation --
                        // the same shape as the crashes that once truncated a run's games unnoticed.
                        throw new RuntimeException("worker " + wid + " failed on game " + gi, e);
                    }
                }
            }, "az-selfplay-worker-" + w);
        }
        for (final Thread t : workers) {
            t.start();
        }
        for (final Thread t : workers) {
            t.join();
        }
        final int completed = completedA.get() + MatchResume.keptGames();
        final long totalDecisions = decisionsA.get();
        // SUM of per-game wall across workers, exactly as the single-threaded loop reported it, so
        // games/s stays "completed / play time" and remains comparable across thread counts.
        final long totalWall = wallA.get();
        // *** EVERY "%% of play wall" BELOW DIVIDES BY SUMMED GAME-THREAD WALL, NOT BATCH WALL. ***
        // The nanosecond counters are AtomicLongs accumulated across all -Daz.threads=N game
        // threads; the batch's wall clock is one thread's worth. Mixing them multiplied every
        // percentage by ~N, which is how an absurd "share of play wall" once got quoted as a profile.
        // Such figures must never be quoted as a profile.
        final double azPlayWallS = GameSession.WALL_NANOS.get() > 0
                ? GameSession.WALL_NANOS.get() / 1e9 : totalWall / 1e9;
        final long totalEncoder = encA.get();
        final long totalNet = netA.get();
        final long totalScore = scoreA.get();
        final long elapsedNanos = System.nanoTime() - runStart[0];

        ExternalController.clearDefaultDecider();
        if (rollOut != null) {
            rollOut.close();
        }
        if (baseOut != null) {
            baseOut.close();
        }
        if (aimOut != null) {
            aimOut.close();       // a serve JVM runs many batches: an unclosed writer holds the corpus's file open
        }
        if (probeOut != null) {
            probeOut.close();
        }
        writer.close();
        MatchLog.close();
        FillMatches.close();
        VariantPairs.close();
        if (FILL_ON) {
            System.out.printf("  FILL MATCHES: %,d game-1 deals searched, %,d found a slot where the pair's fills differ in "
                    + "the top %d%n", FILL_SEARCHED.get(), FILL_FOUND.get(), SlotDeals.BOARD_TOPN);
        }
        MatchResume.close();
        if (terminalWriter != null) {
            terminalWriter.close();
            System.out.printf("  TERMINAL ROWS: %,d finished boards written to %s (%d failed)%n",
                    NetAgent.TERMINAL_ROWS.get(), termDir, NetAgent.TERMINAL_ROW_ERRORS.get());
        }
        // Seats resolve against getRegisteredPlayers() now; this must be 0 or every encoding since
        // the change has had the seats the wrong way round.
        System.out.printf("  SEAT ORDER: %d live games where getPlayers() and getRegisteredPlayers() "
                + "DISAGREED (must be 0)%n", StateEncoder.SEAT_ORDER_MISMATCH.get());
        System.out.print(XExpand.report());
        System.out.print(TargetSearch.report());
        System.out.print(CombatRollout.report());
        System.out.print(CombatSolver.trickReadout());
        System.out.print(DrawLog.report());
        System.out.print(ForcedMulligan.report());
        System.out.print(Sideboarder.report());
        // Nonzero = a hypothetical line was answered by the POLICY and recorded as real play.
        System.out.printf("  CLONE DECISIONS: %d decisions reached the net from a non-live "
                + "controller (must be 0)%n", ExternalController.CLONE_DECISIONS.get());
        System.out.printf("  CLOSED GAMES STILL RUNNING: %,d decisions asked after their session closed; %,d games declared "
                        + "over at halt, %,d threads alive even after that; %,d net calls refused on a retired game's "
                        + "thread%n", ExternalController.ZOMBIE_DECISIONS.get(),
                GameSession.HALT_FORCED_OVER.get(), GameSession.HALT_STILL_ALIVE.get(), GameSession.HALTED_NET_CALLS.get());
        if (rollCombatPlayed.get() > 0) {
            System.out.printf("  COMBAT DEVIATIONS: %,d replays took the solver's runner-up at one declaration%n",
                    rollCombatPlayed.get());
        }
        if (NetAgent.COMBAT_PIANO_SKIPS.get() + NetAgent.COMBAT_PIANO_MISMATCH.get() > 0) {
            System.out.printf("  COMBAT PIANO: %,d replay declarations re-applied from the base without valuation, "
                    + "%,d mismatched (solved, replay marked diverged); %,d attacks given their base's trigger answers "
                    + "and crack-back plan; %,d damage divisions re-applied, %,d mismatched%n",
                    NetAgent.COMBAT_PIANO_SKIPS.get(), NetAgent.COMBAT_PIANO_MISMATCH.get(),
                    NetAgent.ATTACK_RESTORED.get(), NetAgent.DAMAGE_PIANO_SKIPS.get(),
                    NetAgent.DAMAGE_PIANO_MISMATCH.get());
        }
        if (NetAgent.FAST_PREFIX_SKIPS.get() > 0) {
            System.out.printf("  FAST PREFIX: %,d replay decisions re-applied from the base without scoring%n",
                    NetAgent.FAST_PREFIX_SKIPS.get());
        }
        if (Valuer.TERMINAL_OVERLAYS.get() > 0) {
            System.out.printf("  TERMINAL BOARDS: %,d hypothetical states scored +-1 as finished games "
                            + "instead of being passed to the value head%n",
                    Valuer.TERMINAL_OVERLAYS.get());
        }
        if (NetAgent.ZOMBIE_DECISIONS.get() > 0) {
            System.out.printf("  ZOMBIE: %d decisions from retired (timed-out) games refused, not recorded%n",
                    NetAgent.ZOMBIE_DECISIONS.get());
        }
        GameTimes.write(outDir.resolve("games.tsv"));
        System.out.print(writer.report());
        if (rollK > 0) {
            // The side file the trainer joins on (game, decision_index): one line per game played.
            // Already on disk, line by line, since the games that produced them finished -- and
            // CLOSED above. Do not flush it here: when rollouts.tsv went from one buffered write to
            // per-result streaming, this flush was left behind, and a flush after close throws
            // "IOException: Stream closed" out of main AFTER every game has been played and the
            // corpus written, which Python reads as "the self-play server died mid-batch".
            final int nd = rollDevs.get();
            System.out.printf("ROLLOUT: %d base games (%.1f eligible decisions each, %d solver-made decisions "
                            + "skipped), %d replays, "
                            + "%d DIVERGED before their deviation (%.2f%% -- must be ~0: a game is a function "
                            + "of its seed), %d changed the winner (%.1f%%), %d deviations vetoed (the alternative "
                            + "changes nothing and nothing plausible replaces it; dropped), %d deviations replaced by the "
                            + "next plausible alternative after a veto%n",
                    rollBases.get(), rollEligible.get() / (double) Math.max(1, rollBases.get()),
                    rollSolverSkipped.get(), nd,
                    rollDiverged.get(), 100.0 * rollDiverged.get() / Math.max(1, nd), rollChanged.get(),
                    100.0 * rollChanged.get() / Math.max(1, nd - rollDiverged.get() - rollVetoed.get()),
                    rollVetoed.get(), NetAgent.DEV_VETO_REPLACED.get());
        }
        System.out.printf("  card table: %d distinct cards%n", cards.size());
        final Map<String, Long> unknown = ZoneEncode.unknownNames();
        if (unknown.isEmpty()) {
            System.out.println("  every card name resolved to an embedding row");
        } else {
            long tot = unknown.values().stream().mapToLong(Long::longValue).sum();
            System.out.printf("  %d name(s) did NOT resolve, %d sightings: %s%n",
                    unknown.size(), tot,
                    unknown.entrySet().stream().limit(8).map(String::valueOf)
                            .collect(java.util.stream.Collectors.joining(", ")));
        }
        // A batch with no net seat (every seat Forge's AI or random play) records no decisions by design; anywhere else
        // none means the decider was never wired, and the batch stops.
        if (totalDecisions == 0 && !noNetSeat) {
            System.err.println("NO DECISIONS RECORDED. The agent was never asked -- the decider is "
                    + "not wired, or every window was forced.");
            System.exit(1);
        }
        if (totalDecisions == 0) {
            System.out.printf("%n%d/%d games completed, no net seat (no decisions recorded by design)%n", completed,
                    games);
        }
        final double perDecisionUs = totalWall / 1e3 / Math.max(1, totalDecisions);
        final double encoderUs = totalEncoder / 1e3 / Math.max(1, totalDecisions);
        final double netUs = (totalNet + totalScore) / 1e3 / Math.max(1, totalDecisions);
        System.out.printf("%n%d/%d games completed, %d decisions%n", completed, games,
                totalDecisions);
        System.out.printf("  %.0f us/decision total = NET %.0f us (%.0f%%) + ENCODER %.0f us "
                        + "(%.0f%%) + ENGINE %.0f us (%.0f%%)%n",
                perDecisionUs, netUs, 100.0 * netUs / perDecisionUs,
                encoderUs, 100.0 * encoderUs / perDecisionUs,
                perDecisionUs - netUs - encoderUs,
                100.0 * (perDecisionUs - netUs - encoderUs) / perDecisionUs);
        System.out.printf("  %.1f decisions/s, %.2f games/s single-threaded%n",
                1e6 / perDecisionUs, completed / (totalWall / 1e9));
        // *** WITH THREADS, games/s ABOVE IS PER THREAD, NOT THE RUN'S THROUGHPUT. ***
        // It is completed / SUM(per-game wall), and that sum counts every worker's wall
        // separately -- so at N threads it understates the run by about N. Report the wall-clock
        // aggregate too, which is the number to compare against N processes.
        if (threads > 1) {
            System.out.printf("  %d threads: %.2f games/s AGGREGATE over %.1f s wall "
                            + "(the line above is per-thread and is NOT the run's throughput)%n",
                    threads, completed / (elapsedNanos / 1e9), elapsedNanos / 1e9);
        } else {
            System.out.printf("  1 thread: %.2f games/s over %.1f s wall%n",
                    completed / (elapsedNanos / 1e9), elapsedNanos / 1e9);
        }
        if ("random".equals(GameSession.batchStockSeats[0]) || "random".equals(GameSession.batchStockSeats[1])) {
            System.out.printf("  RANDOM SEAT: %d attack/block declarations left to Forge's AI after %d illegal random "
                    + "draws each%n", RandomController.FALLBACKS.get(), RandomController.REDRAWS);
        }

        // *** PER WINDOW. This is the number comparable to Root and TM. ***
        final long windows = ExternalController.PROF_WINDOWS.get();
        final long forced = ExternalController.PROF_FORCED.get();
        final double perWindowUs = totalWall / 1e3 / Math.max(1, windows);
        final double enumUs = ExternalController.PROF_ENUMERATE.get() / 1e3 / Math.max(1, windows);
        final double decideUs = ExternalController.PROF_DECIDE.get() / 1e3 / Math.max(1, windows);
        System.out.printf("%nper WINDOW (%d windows, %d forced = %.1f%%, %.0f windows/game):%n",
                windows, forced, 100.0 * forced / Math.max(1, windows),
                (double) windows / Math.max(1, completed));
        System.out.printf("  %.0f us/window = ENUMERATE %.0f (%.0f%%) + AGENT %.0f (%.0f%%) "
                        + "+ REST-OF-ENGINE %.0f (%.0f%%)%n",
                perWindowUs, enumUs, 100.0 * enumUs / perWindowUs,
                decideUs, 100.0 * decideUs / perWindowUs,
                perWindowUs - enumUs - decideUs,
                100.0 * (perWindowUs - enumUs - decideUs) / perWindowUs);
        // Only the GAME threads' allocation counts: main's is startup, and they are the threads
        // that would multiply under parallel generation.
        final long allocated = GameSession.ALLOCATED_BYTES.get();
        final double gib = allocated / (1024.0 * 1024 * 1024);
        // Direct wall cost of the single largest engine item, measured the same way the agent's
        // is -- see the comment on CardCopyService.AZ_LKI_NANOS for why sampling was not enough.
        final long lkiNs = forge.game.card.CardCopyService.AZ_LKI_NANOS.get();
        final long lkiCalls = forge.game.card.CardCopyService.AZ_LKI_CALLS.get();
        if (lkiCalls > 0) {
            System.out.printf("%nLKI copies: %,d outermost calls, %.2f s = %.1f%% of play wall, "
                            + "%.1f us/call, %,d per game%n",
                    lkiCalls, lkiNs / 1e9, 100.0 * (lkiNs / 1e9) / azPlayWallS,
                    lkiNs / 1e3 / lkiCalls, lkiCalls / Math.max(1, completed));
        }
        final double azW = azPlayWallS;
        System.out.printf("%nmainLoopStep, direct nanoTime as %% of play wall:%n"
                        + "  SBA+statics+triggers %5.1f%%%n  apply the move       %5.1f%%%n"
                        + "  resolve stack        %5.1f%%%n  phase advance        %5.1f%%%n",
                100.0 * forge.game.phase.PhaseHandler.AZ_T_SBA.get() / 1e9 / azW,
                100.0 * forge.game.phase.PhaseHandler.AZ_T_APPLY.get() / 1e9 / azW,
                100.0 * forge.game.phase.PhaseHandler.AZ_T_RESOLVE.get() / 1e9 / azW,
                100.0 * forge.game.phase.PhaseHandler.AZ_T_PHASE.get() / 1e9 / azW);
        // A gate that never fired and a gate that fired and found nothing are different results.
        if (EnumScope.STATIC_GATE_AUDIT) {
            System.out.printf("static gate AUDIT: %,d violations "
                            + "(non-zero means the pool scan missed a token/copy static)%n",
                    EnumScope.staticGateViolations());
        }
        System.out.printf("option building: %,d calls, %.2f s, %.1f us/call%n",
                ExternalController.PROF_BUILDOPTS_N.get(),
                ExternalController.PROF_BUILDOPTS.get() / 1e9,
                ExternalController.PROF_BUILDOPTS.get() / 1e3
                        / Math.max(1, ExternalController.PROF_BUILDOPTS_N.get()));
        final long azNp = Math.max(1, forge.game.phase.PhaseHandler.AZ_N_PHASE.get());
        System.out.printf("phase advance:   %,d calls, %.2f s total (%.1f us/call) = "
                        + "onPhaseEnd %.2f s + advanceToNextPhase %.2f s + onPhaseBegin %.2f s "
                        + "| nested decisions excluded: %.2f s%n",
                azNp, forge.game.phase.PhaseHandler.AZ_T_PHASE.get() / 1e9,
                forge.game.phase.PhaseHandler.AZ_T_PHASE.get() / 1e3 / azNp,
                forge.game.phase.PhaseHandler.AZ_T_PHASE_END.get() / 1e9,
                forge.game.phase.PhaseHandler.AZ_T_PHASE_ADV.get() / 1e9,
                forge.game.phase.PhaseHandler.AZ_T_PHASE_BEGIN.get() / 1e9,
                forge.game.phase.PhaseHandler.AZ_T_PHASE_NESTED.get() / 1e9);
        // *** CLOSE THE ACCOUNTING. ***
        // Everything below is measured, not inferred: the residual is whole-step time minus the
        // named blocks, so it cannot absorb setup, mulligans or the corpus writer the way
        // "wall minus the parts I happened to time" did.
        final double stepS = forge.game.phase.PhaseHandler.AZ_T_STEP.get() / 1e9;
        final double sbaS = forge.game.GameAction.AZ_SBA_NANOS.get() / 1e9;
        final double statS = forge.game.GameAction.AZ_STATIC_NANOS.get() / 1e9;
        final double chooseS = (ExternalController.PROF_ENUMERATE.get()
                + ExternalController.PROF_DECIDE.get()) / 1e9;
        final double applyS = forge.game.phase.PhaseHandler.AZ_T_APPLY.get() / 1e9;
        final double resolveS = forge.game.phase.PhaseHandler.AZ_T_RESOLVE.get() / 1e9;
        final double phaseS = forge.game.phase.PhaseHandler.AZ_T_PHASE.get() / 1e9;
        // *** THE DENOMINATOR IS SUMMED GAME-THREAD WALL, NOT THE BATCH'S WALL CLOCK. ***
        // Every counter above is an AtomicLong accumulated across ALL game threads, so at
        // -Daz.threads=N it holds roughly N times one thread's time. Dividing that against a
        // single batch's wall clock made every derived line negative on a multi-threaded run.
        // GameSession.WALL_NANOS is the same sum over the same
        // threads, so the accounting closes at any N. The batch's own wall is printed beside it
        // with the implied thread multiple, because that is the number throughput comes from.
        final double batchWallS = totalWall / 1e9;
        final double threadWallS = GameSession.WALL_NANOS.get() / 1e9;
        final double wallS = threadWallS > 0 ? threadWallS : batchWallS;
        System.out.printf("%nWHERE THE WALL GOES (%.1f s of game-thread wall over %d games; "
                        + "batch wall %.1f s, %.1fx)%n"
                        + "  mainLoopStep total   %6.2f s  (%,d calls)%n"
                        + "    enumerate + decide %6.2f s%n"
                        + "      enumerateLegal   %6.2f s  (Forge: legal moves + option build)%n"
                        + "      decider.decide   %6.2f s  (OURS: encode + net forward + sample)%n"
                        + "    apply the move     %6.2f s%n"
                        + "    resolve stack      %6.2f s%n"
                        + "    phase advance      %6.2f s%n"
                        + "    RESIDUAL in step   %6.2f s%n"
                        + "    (of which SBA + statics %.2f s, NESTED in apply/resolve/phase "
                        + "above -- not a sibling, do not add it to the list)%n"
                        + "  OUTSIDE mainLoopStep %6.2f s%n"
                + "    match.createGame   %6.2f s  (builds every Card in both decks)%n"
                + "    startGame - firstTurn %3.2f s  (shuffle, deal, MULLIGANS)%n"
                + "    firstTurn - loop   %6.2f s  (loop overhead, game-over checks)%n"
                + "    outside both       %6.2f s  (session setup, corpus writer)%n",
                wallS, completed, batchWallS,
                batchWallS > 0 ? wallS / batchWallS : 0.0,
                stepS, forge.game.phase.PhaseHandler.AZ_N_STEP.get(),
                chooseS,
                ExternalController.PROF_ENUMERATE.get() / 1e9,
                ExternalController.PROF_DECIDE.get() / 1e9,
                applyS, resolveS, phaseS,
                stepS - chooseS - applyS - resolveS - phaseS,
                sbaS + statS,
                wallS - stepS,
                GameSession.AZ_T_CREATEGAME.get() / 1e9,
                GameSession.AZ_T_STARTGAME.get() / 1e9
                        - forge.game.phase.PhaseHandler.AZ_T_FIRSTTURN.get() / 1e9,
                forge.game.phase.PhaseHandler.AZ_T_FIRSTTURN.get() / 1e9 - stepS,
                wallS - stepS - GameSession.AZ_T_CREATEGAME.get() / 1e9
                        - (GameSession.AZ_T_STARTGAME.get() / 1e9 - stepS));
        System.out.printf("  startGame breakdown: preOpening %.2f s + deal %.2f s "
                        + "+ MULLIGANS %.2f s + openingHand %.2f s%n",
                forge.game.GameAction.AZ_T_PREOPEN.get() / 1e9,
                forge.game.GameAction.AZ_T_DEAL.get() / 1e9,
                forge.game.GameAction.AZ_T_MULLIGAN.get() / 1e9,
                forge.game.GameAction.AZ_T_OPENING.get() / 1e9);
        System.out.printf("  startGame steps: preOpening %.2f s + deal %.2f s "
                        + "+ MULLIGANS %.2f s + openingHand %.2f s%n",
                forge.game.GameAction.AZ_T_PREOPEN.get() / 1e9,
                forge.game.GameAction.AZ_T_DEAL.get() / 1e9,
                forge.game.GameAction.AZ_T_MULLIGAN.get() / 1e9,
                forge.game.GameAction.AZ_T_OPENING.get() / 1e9);
        System.out.printf("  mulligan split: %,d keep-decisions | controller %.2f s "
                        + "(of which prompt strings %.2f s) | Forge machinery = the rest%n",
                ExternalController.PROF_MULL_N.get(),
                ExternalController.PROF_MULL_CTRL.get() / 1e9,
                ExternalController.PROF_MULL_PROMPT.get() / 1e9);
        long th = 0;
        long tm = 0;
        for (int b = 0; b < 32; b++) {
            th += Net.CARD_HITS.get(b);
            tm += Net.CARD_MISSES.get(b);
        }
        System.out.printf("%n  PER-CARD LAYER 0: "
                        + "%,d of %,d card contributions reused (%.1f%%), %,d computed%n"
                        + "    a miss is one hidden x poolDim matvec -- the SAME cost as a whole "
                        + "block -- so this rate IS what makes it pay.%n",
                th, th + tm, 100.0 * th / Math.max(1, th + tm), tm);
        final StringBuilder cb = new StringBuilder("    misses by block:");
        for (int b = 0; b < 32; b++) {
            if (Net.CARD_HITS.get(b) + Net.CARD_MISSES.get(b) > 0) {
                cb.append(String.format(" b%d=%,d/%.1f%%", b, Net.CARD_MISSES.get(b),
                        100.0 * Net.CARD_HITS.get(b)
                                / (Net.CARD_HITS.get(b) + Net.CARD_MISSES.get(b))));
            }
        }
        System.out.println(cb);
        System.out.printf("    table: SHARED per Net, %d slots/block, 2-way%n", Net.SHARED_CARD_CAP);
        final long ph = Net.L0_MEMO_HITS.get(), pm = Net.L0_MEMO_MISSES.get();
        final long vh = Net.L0_MEMO_HITS_V.get(), vm = Net.L0_MEMO_MISSES_V.get();
        System.out.printf("    BLOCK MEMO (%d entries/block, %d-way buckets): policy %,d / %,d block "
                        + "lookups hit (%.1f%%), solver %,d / %,d (%.1f%%)%n",
                Net.L0_MEMO_SLOTS, Net.L0_MEMO_ASSOC, ph, ph + pm, 100.0 * ph / Math.max(1, ph + pm),
                vh, vh + vm, 100.0 * vh / Math.max(1, vh + vm));
        final long sh = Net.L0_STACK_HITS.get(), sbu = Net.L0_STACK_BUILDS.get();
        System.out.printf("    BOARD ATT STACKS: %,d attention rebuilds served from the zone's stacked vectors, "
                        + "%,d stacks built (%.1f%% reuse)%n", sh, sbu, 100.0 * sh / Math.max(1, sh + sbu));
        System.out.printf("  trunk: %.2f s  <-- THE ARM METRIC. games/s "
                        + "is not comparable across kernels: different summation order flips "
                        + "near-ties, the arms play different games, and game length moves it.%n",
                Net.PROF_TRUNK.get() / 1e9);
        System.out.printf("  Net.encode split: projectSlots %.2f s + edges %.2f s + pool %.2f s "
                        + "+ trunk %.2f s   (trunk layer 1 is trunkIn x hidden)%n",
                Net.PROF_PROJECT.get() / 1e9, Net.PROF_EDGES.get() / 1e9,
                Net.PROF_POOL.get() / 1e9, Net.PROF_TRUNK.get() / 1e9);
        System.out.println(NetAgent.scoreReadout());
        System.out.println("  " + ExternalController.xZeroReadout());
        System.out.println("  " + forge.ai.ComputerUtilMana.manaStateReport());
        System.out.println("  " + ManaTable.report());
        System.out.println("  " + ManaHall.report());
        System.out.println("  " + EncodeRows.report());
        if (TouchCount.ON) {
            System.out.println("  " + TouchCount.report());
        }
        System.out.println("  " + VisibleCounts.report());
        System.out.println("  " + LandsThisTurn.report());
        System.out.println("  " + Threats.report());
        System.out.println("  " + LegalMoves.azPayReport());
        System.out.println("  " + Maintained.report());
        System.out.println("  " + Targets.report());
        System.out.println("  " + LegalMoves.azHostReport());
        System.out.println("  " + LoopBreak.dboardReport());
        if (WalkCensus.ON) {
            System.out.println("  " + WalkCensus.report());
        }
        System.out.println("  " + MStatics.report());
        System.out.println("  " + MStatics.recMovedReport());
        // The engine indexes' own readouts and their audits' totals (each audit also prints every mismatch as it happens).
        System.out.println("  ENGINE INDEXES: " + ZoneIndex.report() + " | " + forge.game.Game.azZoneViewStats() + " | "
                + forge.game.zone.PlayerZone.azCastIndexStats() + " | " + forge.game.Game.azCarrierStats() + " | "
                + forge.game.replacement.ReplacementHandler.azMovedSelfReport() + " | " + ZoneCarriers.speedReport());
        System.out.println("  " + forge.game.trigger.TriggerHandler.azMtReport());
        final java.util.concurrent.atomic.AtomicLong[] rw = forge.game.trigger.TriggerHandler.AZ_MT_RT_WHY;
        System.out.printf("  MTRIG RE-TESTS: %,d named cards with no triggers skipped | by what moved: object %,d, zone %,d, "
                + "controller %,d, trigger list %,d, carrier place %,d, new host %,d, gone %,d%n", forge.game.trigger.TriggerHandler.AZ_MT_EMPTY.get(),
                rw[0].get(), rw[1].get(), rw[2].get(), rw[3].get(), rw[4].get(), rw[5].get(), rw[6].get());
        System.out.printf("  MTRIG COPY SEEDING: %,d copies held their live table, %,d found it moved at first use (built their own), %,d mapped it at their first use; %,d hosts' signatures seeded (not new to the copy), %,d read through from the live table at the copy's first naming; %,d live triggers left out (their host is an unbuilt library slot of the copy); "
                + "%,d removals found by a walk (not at their key: MUST be 0); "
                + "audit: %,d seeded keys checked, %,d not the copy's (MUST be 0)%n",
                forge.game.trigger.TriggerHandler.AZ_MT_DEFERRED.get(), forge.game.trigger.TriggerHandler.AZ_MT_DEFER_MOVED.get(),
                forge.game.trigger.TriggerHandler.AZ_MT_SEEDED.get(), forge.game.trigger.TriggerHandler.AZ_MT_SEED_SIGS.get(),
                forge.game.trigger.TriggerHandler.AZ_MT_SIG_THROUGH.get(),
                forge.game.trigger.TriggerHandler.AZ_MT_SEED_UNBUILT.get(), forge.game.trigger.TriggerHandler.AZ_MT_REMOVE_WALK.get(),
                forge.game.trigger.TriggerHandler.AZ_MT_SEED_KEYS.get(), forge.game.trigger.TriggerHandler.AZ_MT_SEED_KEY_WRONG.get());
        System.out.println("  " + BfLog.report());
        System.out.println("  " + Deltas.report());
        System.out.println("  " + Presence.report());
        if (CopyAudit.ON) {
            System.out.println("  " + CopyAudit.report());
        }
        System.out.println("  " + ZoneCarriers.dzReport());
        if (!forge.game.card.CardCopyService.azLkiWhoReport().isEmpty()) {
            System.out.println("  " + forge.game.card.CardCopyService.azLkiWhoReport());
        }
        System.out.printf("  STATIC MODES: %,d one-mode queries, %,d cards read in all; carrier stamps "
                        + "missed %,d (MUST be 0) | audit %,d compared, %,d WRONG (MUST be 0) | %,d answered 'none' from the "
                        + "maintained counts, %,d of them WRONG under the audit (MUST be 0)%n", forge.game.Game.AZ_SM_READS.get(),
                forge.game.Game.AZ_SM_CARDS.get(), ZoneCarriers.STAMP_MISS.get(), forge.game.Game.AZ_SM_AUDITED.get(),
                forge.game.Game.AZ_SM_WRONG.get(), forge.game.Game.AZ_SM_NONE.get(), forge.game.Game.AZ_SM_NONE_WRONG.get());
        System.out.printf("  ALT-COST ENVIRONMENT: %,d enumerations read the AlternativeCost carriers, "
                + "%,d WRONG against the walk under the audit (MUST be 0)%n", LegalMoves.AZ_ALTENV_CARRIERS.get(),
                LegalMoves.AZ_ALTENV_WRONG.get());
        System.out.printf("  TRIGGER MODES: %,d event reads of one mode's active triggers, %,d triggers visited, "
                + "%,d mid-list inserts placed by a walk%n", forge.game.trigger.TriggerHandler.AZ_TM_READS.get(),
                forge.game.trigger.TriggerHandler.AZ_TM_VISITED.get(), forge.game.trigger.TriggerHandler.AZ_TM_MIDINSERT.get());
        System.out.printf("  SBA ORDER: %,d zones renumbered (a key squeezed out), %,d reads of a card that reached "
                        + "its zone without a key, %,d orders read from the list (a card in no zone's own list) | audit %,d compared, %,d WRONG (MUST be 0)%n",
                forge.game.zone.Zone.AZ_POS_RENUMBERED.get(), forge.game.zone.Zone.AZ_POS_UNSET.get(),
                forge.game.GameAction.AZ_SBA_ORDER_FALLBACK.get(),
                forge.game.GameAction.AZ_SBA_ORDER_AUDITED.get(), forge.game.GameAction.AZ_SBA_ORDER_WRONG.get());
        System.out.printf("  [abilitycache%s] %,d lists served, %,d built and stored, %,d built fresh (read beyond the card), "
                        + "%,d enumerations bypassed%s%n",
                String.format(": %,d lists cleared by deltas; reads-beyond answers %,d held, %,d built%s",
                        LegalMoves.AZ_DENUM_CLEARED.get(), LegalMoves.AZ_BEYOND_HELD.get(),
                        LegalMoves.AZ_BEYOND_BUILT.get(), LegalMoves.AZ_BEYOND_AUDIT
                                ? String.format(" (audit: %,d held answers wrong, MUST be 0)", LegalMoves.AZ_BEYOND_WRONG.get())
                                : ""),
                LegalMoves.AZ_ABIL_HITS.get(),
                LegalMoves.AZ_ABIL_MISSES.get(), LegalMoves.AZ_ABIL_FRESH.get(),
                LegalMoves.AZ_ABIL_BYPASS.get(), LegalMoves.AZ_ABILITY_AUDIT
                        ? String.format(" | audit: %,d served lists rebuilt, %,d STALE, %,d ORPHAN",
                        LegalMoves.AZ_ABIL_AUDITED.get(), LegalMoves.AZ_ABIL_STALE.get(),
                        LegalMoves.AZ_ABIL_ORPHAN.get()) : "");
        final double cpuS = GameSession.CPU_NANOS.get() / 1e9;
        final double gwS = GameSession.WALL_NANOS.get() / 1e9;
        System.out.printf("  game thread: %.1f s CPU of %.1f s wall = %.1f%% RUNNING "
                        + "(a low number means dead time no CPU profiler can see)%n",
                cpuS, gwS, gwS > 0 ? 100.0 * cpuS / gwS : 0.0);
        System.out.printf("  sleeps on the game path: %,d calls, %,d ms requested "
                        + "(MUST be 0 in-process -- a sleep is invisible to a CPU profiler)%n",
                GameSession.SLEPT_N.get(), GameSession.SLEPT_MS.get());
        System.out.println(ExternalController.azPolicyPurityReport());
        final long azCn = Math.max(1, ExternalController.PROF_COMBAT_N.get());
        System.out.printf("declare attackers: %,d calls | initConstraints %.2f s (%.1f us) "
                        + "+ our option builder %.2f s (%.1f us), net time excluded%n",
                azCn, ExternalController.PROF_COMBAT_CONSTRAINTS.get() / 1e9,
                ExternalController.PROF_COMBAT_CONSTRAINTS.get() / 1e3 / azCn,
                ExternalController.PROF_COMBAT_HELPER.get() / 1e9,
                ExternalController.PROF_COMBAT_HELPER.get() / 1e3 / azCn);
        if (ExternalController.AZ_WINDOW_STATS) {
            System.out.print(ExternalController.windowStats());
        }
        final long azSbaN = Math.max(1, forge.game.GameAction.AZ_SBA_N.get());
        System.out.printf("SBA block:       %,d calls, %.2f s (statics sweep excluded), %.1f us/call; "
                        + "entered with unchanged epoch+stack on %,d (%.1f%%)%n",
                azSbaN, forge.game.GameAction.AZ_SBA_NANOS.get() / 1e9,
                forge.game.GameAction.AZ_SBA_NANOS.get() / 1e3 / azSbaN,
                forge.game.GameAction.AZ_SBA_SAMEKEY.get(),
                100.0 * forge.game.GameAction.AZ_SBA_SAMEKEY.get() / azSbaN);
        System.out.println(forge.game.phase.PhaseHandler.azPhaseBreakdown());
        final String azLc = forge.game.card.CardCopyService.azLkiCacheReport();
        if (!azLc.isEmpty()) {
            System.out.println(azLc);
        }
        final String azLm = forge.game.card.CardCopyService.azLkiMissProbeReport();
        if (!azLm.isEmpty()) {
            System.out.println(azLm);
        }
        final String azLk = forge.game.card.CardCopyService.azLkiProbeReport();
        if (!azLk.isEmpty()) {
            System.out.println(azLk);
        }
        final String azEp = MutationEpoch.report();
        if (!azEp.isEmpty()) {
            System.out.println(azEp);
        }
        final String azRi = RepIndex.report();
        if (!azRi.isEmpty()) {
            System.out.println(azRi);
        }
        System.out.println(LoopGuard.report() + String.format("; games whose thread died: %,d; time draws (-Daz.drawsec): %,d", DIED.get(), TIME_DRAWS.get()));
        // every swallowed exception and fallback of this JVM, by site (Failures): read before any score
        System.out.println(Failures.readout());
        if (DEAL_PLANS != null) {
            System.out.println(Deal.readout());
        }
        System.out.println(PairMemo.report());
        System.out.println(EnumScope.repTypeStats());
        final String azMp = forge.game.replacement.ReplacementHandler.azMovedProbeReport();
        if (!azMp.isEmpty()) {
            System.out.println(azMp);
        }
        final String azRl = LiveMemo.legalReport();
        if (!azRl.isEmpty()) {
            System.out.println(azRl);
        }
        final String azBl = BlockLegal.report();
        if (!azBl.isEmpty()) {
            System.out.println(azBl);
        }
        final String azFt = FightTable.report();
        if (!azFt.isEmpty()) {
            System.out.println(azFt);
        }
        final String azCs = CardStats.report();
        if (!azCs.isEmpty()) {
            System.out.println(azCs);
        }
        final long stNs = forge.game.GameAction.AZ_STATIC_NANOS.get();
        final long stCalls = forge.game.GameAction.AZ_STATIC_CALLS.get();
        if (stCalls > 0) {
            System.out.printf("statics sweep: %,d outermost calls, %.2f s = %.1f%% of play wall, "
                            + "%.1f us/call, %,d per game%n",
                    stCalls, stNs / 1e9, 100.0 * (stNs / 1e9) / azPlayWallS,
                    stNs / 1e3 / stCalls, stCalls / Math.max(1, completed));
        }
        if (EnumScope.SWEEP_STATS) {
            System.out.println(EnumScope.sweepStats());
        }
        System.out.printf("%nallocation: %.2f GiB over %d games, %.0f MiB/game%n",
                gib, completed, allocated / (1024.0 * 1024) / Math.max(1, completed));
        // *** TM'S BYTES-PER-GAME CEILING MODEL OVER-PREDICTS THIS WORKLOAD SEVERAL-FOLD. ***
        // It reads throughput ~= allocation bandwidth / bytes-per-game. But that is the BANDWIDTH
        // wall, and allocation stops scaling long before reaching it: per-worker throughput falls
        // steeply as workers are added, because allocation contends on a shared cache,
        // not bandwidth: each worker's eden is a write stream evicting every other worker's
        // working set from the shared L3. Reading a large footprint is far cheaper: dependent
        // loads with no allocation still scale well.
        //
        // Measured aggregate allocation at the throughput ceiling sits far below that wall, while the
        // model predicts several times the real ceiling. Report the model's number as an UPPER BOUND
        // that is not approached, never as a target.
        System.out.printf("  allocation-bandwidth upper bound (12 GiB/s / bytes-per-game): "
                        + "%.0f games/s -- NOT a target.%n"
                        + "  Allocation stops scaling near N=2 from cache pollution, far below "
                        + "that wall. The ~11.5 games/s figure this line used to quote was the "
                        + "PROCESS-parallel ceiling, where N workers meant N private card "
                        + "databases; in-process threading passed it (22.7 games/s at N=8, 99.3%% "
                        + "of linear), so it is history, not a limit.%n"
                        + "  Single-threaded here: %.2f games/s.%n",
                12.0 / Math.max(1e-9, gib / Math.max(1, completed)),
                completed / (totalWall / 1e9));

        // The empty-statics precheck's own accounting (CardState). A precheck that never FIRES and one that fires and buys
        // nothing are different failures with different fixes, and a timing delta cannot separate
        // them -- the patch author left these counters for exactly this question.
        final long fh = forge.game.card.CardState.AZ_FAST_HIT.get();
        final long fm = forge.game.card.CardState.AZ_FAST_MISS.get();
        if (fh + fm > 0) {
            System.out.printf("  staticfast: %,d of %,d getStaticAbilities calls took the empty "
                    + "fast path (%.1f%%)%n", fh, fh + fm, 100.0 * fh / (fh + fm));
        }

        // HEAP AFTER THE BATCH, so growth across a long-lived JVM is visible rather than inferred
        // from an eventual pause. Reported, not acted on: retention here costs collector time, not
        // correctness.
        final Runtime rt = Runtime.getRuntime();
        final long usedMb = (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024);
        System.out.printf("  heap after batch: %,d MB used of %,d MB committed%n",
                usedMb, rt.totalMemory() / (1024 * 1024));

        if (HandSolver.MULL_SEAT >= 0 || HandSolver.DISCARD_SEAT >= 0) {
            System.out.println(HandSolver.readout());
        }
        if (MulliganHead.ACTIVE != null && MulliganHead.SEAT >= 0) {
            System.out.println(MulliganHead.readout());
        }
        if (CombatSolver.SEAT >= 0) {
            System.out.println(CombatSolver.readout());
            if (Valuer.SOLVER_CHECK) {
                System.out.println(Valuer.checkReadout());
            }
        }
        System.out.print(AltAnswers.report());
        System.out.print(Protect.report());
        System.out.print(CombatTricks.payoffReport());
        System.out.print(UntapRamp.report());
        if (serve == null) {
            // a one-batch run reports the leak guard too, so every test run shows games kept past their end, not only
            // a serve JVM's journal a generation later
            LeakProbe.report(System.out);
            break;
        }
        // this batch's nets are done with the GPU: a later batch on the same weights reuses the instance, one on other
        // weights frees it (GpuNetJ.acquire)
        if (net != null) {                         // null: a batch where no seat is the net's loaded none
            net.releaseGpu();
        }
        if (netB != null && netB != net) {
            netB.releaseGpu();
        }
        if (solverValueNet != null) {
            solverValueNet.releaseGpu();
        }
        if (ownJudge != null) {
            ownJudge.releaseGpu();
        }
        Ablation.report();
        if (GpuClient.ON) {
            System.out.println(GpuNetJ.lifetimeReadout());
            System.out.println(GpuClient.readout());
        }
        if (OppNetEstimate.ON) {
            System.out.println(OppNetEstimate.readout());
            System.out.println(KnownHand.readout());
            System.out.print(Ambush.report());
            System.out.print(DefenderTokens.readout());
            System.out.print(CombatSolver.gangReadout());
            System.out.print(NetAgent.eotRuleReadout());
            System.out.print(NetAgent.pwMain2Readout());
            System.out.print(NetAgent.sorcMain2Readout());
            System.out.print(NetAgent.harmVetoReadout());
            System.out.print(NetAgent.sacVetoReadout());
            System.out.print(CombatTricks.stackReadout());
            System.out.print(Bind.readout());
            System.out.print(LkiAudit.report());
            System.out.print(AltCostGate.report());
            System.out.print(StaticDeps.report());
            System.out.print(IncStatics.sbaReport());
            System.out.print(Sampler.report());
            System.out.print(LkiView.report());
            System.out.println(HoldOptions.readout() + String.format(" | hold curriculum: weight %s, %,d hold deviations",
                    ROLL_HOLD, ROLL_HOLD_POINTS.get())
                    + String.format(" | other holds: share %s, %,d deviations", ROLL_HOLD_OTHER,
                    ROLL_HOLD_OTHER_POINTS.get())
                    + String.format(" | end-step curriculum: weight %s, %,d end-step deviations", ROLL_EOT, ROLL_EOT_POINTS.get())
                    + String.format(" | every end step: up to %d per base game, %,d extra end-step replays", ROLL_EOT_ALL,
                    ROLL_EOT_ALL_POINTS.get())
                    + String.format(" | every idle cast (wasted enters trigger, Lotus cracked) replayed as a pass that "
                    + "keeps the card this turn: up to %d per base game, %,d extra replays, %,d cards withheld, %,d "
                    + "casts of them replaced", ROLL_IDLE_ALL, ROLL_IDLE_ALL_POINTS.get(), NetAgent.IDLE_WITHHELD.get(),
                    NetAgent.IDLE_WITHHOLD_REPLACED.get())
                    + String.format(" | every creature cast into our own sweeper replayed as the best non-creature option "
                    + "that keeps the creature to our next turn: up to %d per base game, %,d extra replays, %,d bans "
                    + "started, %,d casts of them replaced, %,d leaked", ROLL_SWEEP_HOLD,
                    ROLL_SWEEP_HOLD_POINTS.get(), NetAgent.SWEEP_HELD.get(), NetAgent.SWEEP_BAN_REPLACED.get(),
                    ExternalController.SWEEP_BAN_LEAKED.get())
                    + String.format(" | every sweep passed on replayed as the cast: up to %d per base game, %,d extra "
                    + "replays", ROLL_SWEEP_NOW, ROLL_SWEEP_NOW_POINTS.get())
                    + String.format(" | legend-rule casts vetoed: %,d", Fizzle.LEGEND_VETOED.get()));
            System.out.println(String.format("LAND UNLOCK FEATURE: %,d land options, %,d unlock a card this turn, %,d failed, %,d land-type grants modelled", ManaPlans.LAND_UNLOCK_COMPUTED.get(), ManaPlans.LAND_UNLOCK_POSITIVE.get(), ManaPlans.LAND_UNLOCK_FAILED.get(), ManaPlans.LAND_TYPE_GRANTS.get()));
            System.out.println("TOP ZONES: " + (ZoneEncode.TOP_ZONES ? "ON, library zones " + ZoneEncode.NUM_LIB_ZONES + ", " + ZoneEncode.TOP_FILLED.get() + " known-top cards encoded" : "off (az.topzones=0)"));
        }
        // *** THE LEAK GUARD, EVERY BATCH (LeakProbe). *** With no game running, every Game this
        // batch created must now be garbage. A serve JVM once filled its heap over a long run
        // (throughput collapsing as it did) through two caches whose values reached their keys, and
        // nothing in its journal showed it; the draft loop has carried these counts since. This JVM
        // lives for a whole R-NaD run too, so it carries them as well. heap_used_mb below is read
        // AFTER the probe's GC, so it is live data rather than GC timing.
        final int[] live = LeakProbe.report(System.out);
        final long usedMbLive = (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024);
        final java.util.Properties done = new java.util.Properties();
        done.setProperty("live_games", Integer.toString(live[0]));
        done.setProperty("live_games_after_clear", Integer.toString(live[1]));
        done.setProperty("live_threads", Integer.toString(live[2]));
        done.setProperty("heap_used_mb_pre_gc", Long.toString(usedMb));
        done.setProperty("games_completed", Integer.toString(completed));
        done.setProperty("games_drawn", Integer.toString(gamesDrawn.get()));
        // Rollout mode plays FEWER games than asked when a base game has fewer eligible decisions than
        // K (or does not finish), so "requested" is what was attempted -- a shortfall then still
        // means games that did not finish, which is what the caller's tolerance is for.
        done.setProperty("games_requested", Integer.toString(rollK > 0 ? rollAttempted.get() : games));
        if (rollK <= 0) {
            // *** A NON-ROLLOUT BATCH IS ASKED FOR MATCHES. *** A match's later games (-Daz.bo3) add
            // games, so games_completed can exceed the request while matches went unplayed.
            // A match counts once its first game finished.
            done.setProperty("matches_completed",
                    Integer.toString(MATCHES_FIRST_DONE.get() + MatchResume.keptMatches()));
        }
        done.setProperty("lethal_burn", Long.toString(NetAgent.LETHAL_BURN.get()));
        done.setProperty("lethal_pump", Long.toString(NetAgent.LETHAL_PUMP.get()));
        done.setProperty("lethal_refuted", Long.toString(NetAgent.LETHAL_REFUTED.get()));
        done.setProperty("lethal_pass", Long.toString(NetAgent.LETHAL_PASS.get()));
        done.setProperty("lethal_reach_burn", Long.toString(Lethal.REACH_BURN.get()));
        done.setProperty("lethal_reach_death", Long.toString(Lethal.REACH_DEATH.get()));
        done.setProperty("lethal_reach_forced", Long.toString(Lethal.REACH_FORCED.get()));
        done.setProperty("lethal_target", Long.toString(Lethal.TARGET_LETHAL.get()));
        if (rollK > 0) {
            done.setProperty("rollout_bases", Integer.toString(rollBases.get()));
            done.setProperty("rollout_replays", Integer.toString(rollDevs.get()));
            done.setProperty("rollout_diverged", Integer.toString(rollDiverged.get()));
            done.setProperty("rollout_changed", Integer.toString(rollChanged.get()));
            done.setProperty("rollout_truncated", Integer.toString(rollTruncated.get()));
            // base games stopped by design before they played (-Daz.rollneedabil): requested, never meant to finish
            done.setProperty("rollout_skipped", Integer.toString(writer.skippedGames.get()));
            done.setProperty("rollout_redealt", Long.toString(LabelRedeal.APPLIED.get()));
            done.setProperty("rollout_aim_probed", Long.toString(NetAgent.AIM_PROBED.get()));
            done.setProperty("probe_targeted", Long.toString(NetAgent.PROBE_TARGETED.get()));
            done.setProperty("probe_unbundled", Long.toString(NetAgent.PROBE_UNBUNDLED.get()));
            done.setProperty("probe_foreign_target", Long.toString(NetAgent.PROBE_FOREIGN_TARGET.get()));
            done.setProperty("probe_choice", Long.toString(NetAgent.PROBE_CHOICE.get()));
            done.setProperty("probe_target_lost", Long.toString(NetAgent.PROBE_TARGET_LOST.get()));
            done.setProperty("probe_plan_lost", Long.toString(NetAgent.PROBE_PLAN_LOST.get()));
            done.setProperty("probe_planned", Long.toString(NetAgent.PROBE_PLANNED.get()));
            done.setProperty("probe_pool_left", Long.toString(NetAgent.PROBE_POOL_LEFT.get()));
            done.setProperty("rollout_aim_found", Long.toString(NetAgent.AIM_FOUND.get()));
            done.setProperty("rollout_aim_ms", Long.toString(NetAgent.AIM_NANOS.get() / 1_000_000L));
            done.setProperty("rollout_trunc_turns", Integer.toString(rollTrunc));
            done.setProperty("rollout_decided_picked", Integer.toString(rollDecidedPicked.get()));
        }
        done.setProperty("idle_replays", Long.toString(ROLL_IDLE_ALL_POINTS.get()));
        done.setProperty("idle_withheld", Long.toString(NetAgent.IDLE_WITHHELD.get()));
        done.setProperty("idle_withhold_replaced", Long.toString(NetAgent.IDLE_WITHHOLD_REPLACED.get()));
        done.setProperty("sweep_replays", Long.toString(ROLL_SWEEP_HOLD_POINTS.get()));
        done.setProperty("sweep_held", Long.toString(NetAgent.SWEEP_HELD.get()));
        done.setProperty("sweep_ban_replaced", Long.toString(NetAgent.SWEEP_BAN_REPLACED.get()));
        done.setProperty("sweep_ban_leaked", Long.toString(ExternalController.SWEEP_BAN_LEAKED.get()));
        done.setProperty("sweep_now_replays", Long.toString(ROLL_SWEEP_NOW_POINTS.get()));
        done.setProperty("fizzle_checked", Long.toString(Fizzle.CHECKED.get()));
        done.setProperty("fizzle_vetoed", Long.toString(Fizzle.VETOED.get()));
        System.out.println(Fizzle.report());
        System.out.println(XTargets.report());
        System.out.print(PreCombat.report());
        System.out.print(RespondSearch.report());
        System.out.print(OppPreCombat.report());
        System.out.print(CombatSolver.BLUFF.isEmpty() ? "" : CombatSolver.readReport());
        System.out.print(StackCopy.report());
        done.setProperty("crack_rely_decls", Long.toString(CombatSolver.REL_DECLS.get()));
        System.out.println("CRACKBACK PLAN: "
                + CombatSolver.REL_DECLS.get()
                + " attacks safe only by the hand; creatures cast " + NetAgent.CRACK_CAST_DONE.get() + " / not "
                + NetAgent.CRACK_CAST_MISSED.get() + " (forced " + NetAgent.CRACK_CAST_FORCED.get()
                + "); sorcery answers cast " + NetAgent.CRACK_AIM_DONE.get() + " / not "
                + NetAgent.CRACK_AIM_MISSED.get() + " (forced " + NetAgent.CRACK_AIM_FORCED.get()
                + "); instant answers held with their mana " + NetAgent.CRACK_HOLD_KEPT.get() + " / not "
                + NetAgent.CRACK_HOLD_BROKEN.get() + " (casts replaced to keep them "
                + NetAgent.CRACK_RESERVED.get() + ")");
        done.setProperty("decisions", Long.toString(totalDecisions));
        done.setProperty("corpus", outDir.toString());
        done.setProperty("weights_sha256", weightsSha);
        done.setProperty("weights_b_sha256", weightsShaB);
        done.setProperty("temperature", Float.toString(temp));
        done.setProperty("dropped_games", Integer.toString(writer.droppedGames.get()));
        done.setProperty("partial_games", Integer.toString(writer.partialGames.get()));
        done.setProperty("heap_used_mb", Long.toString(usedMbLive));
        done.setProperty("play_s", String.format("%.1f", elapsedNanos / 1e9));
        writeAtomic(serve.resolve("done.properties"), done);
        }
    }

    /**
     * A rollout side file (aimed.tsv, probed.tsv, rollkeys.tsv): continued by a resumed batch, started empty by a fresh
     * one (MatchResume.openLog's rule), its header only into an empty file. A failed write throws: a resume reads them.
     */
    private static AppendLog sideLog(java.nio.file.Path p, boolean resume, String header) throws java.io.IOException {
        final String name = p.getFileName().toString();
        return AppendLog.at(p).header(header).resume(resume).onFail(e -> {
            throw new RuntimeException("cannot append to " + name, e);
        }).open();
    }

    /**
     * The rollout's PLAUSIBLE alternatives to the greedy pick: within the policy's top {@code topK},
     * probability at least {@code minP}, and not tied with the pick (tied candidates are the same move
     * to the net -- byte-identical inputs -- so replaying one measures nothing). Blunders the policy
     * already rules out are never tried; that is the point of rolling out instead of sampling.
     */
    static int[] plausibleAlternatives(float[] p, int chosen, int topK, float minP) {
        if (p == null || p.length < 2 || chosen < 0 || chosen >= p.length) {
            return new int[0];
        }
        final Integer[] order = new Integer[p.length];
        for (int i = 0; i < p.length; i++) {
            order[i] = i;
        }
        java.util.Arrays.sort(order, (a, b) -> Float.compare(p[b], p[a]));
        final java.util.List<Integer> out = new java.util.ArrayList<>();
        for (int r = 0; r < Math.min(topK, p.length); r++) {
            final int j = order[r];
            if (j != chosen && p[j] >= minP && p[j] < p[chosen] * (1f - 1e-5f)) {
                out.add(j);
            }
        }
        final int[] a = new int[out.size()];
        for (int i = 0; i < a.length; i++) {
            a[i] = out.get(i);
        }
        return a;
    }

    /** Block until the caller drops a command file in, then consume it. */
    private static java.util.Properties awaitCommand(java.nio.file.Path serve) throws Exception {
        final java.nio.file.Path cmd = serve.resolve("cmd.properties");
        while (!java.nio.file.Files.exists(cmd)) {
            Thread.sleep(50);
        }
        final java.util.Properties p = new java.util.Properties();
        try (java.io.InputStream in = java.nio.file.Files.newInputStream(cmd)) {
            p.load(in);
        }
        // Consumed, so the next poll cannot re-run this batch if the caller is slow to write the
        // following one.
        java.nio.file.Files.delete(cmd);
        return p;
    }

    /** Write via a temp file and an atomic rename, so a poller never reads a half-written file. */
    private static void writeAtomic(java.nio.file.Path dst, java.util.Properties p) throws Exception {
        final java.nio.file.Path tmp = dst.resolveSibling(dst.getFileName() + ".tmp");
        try (java.io.OutputStream out = java.nio.file.Files.newOutputStream(tmp)) {
            p.store(out, "az selfplay batch result");
        }
        try {
            java.nio.file.Files.move(tmp, dst,
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE);
        } catch (java.nio.file.AtomicMoveNotSupportedException e) {
            Failures.fail("SelfPlay.writeAtomic.plainMove", e);
            java.nio.file.Files.move(tmp, dst, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }
    }

    /** SHA-256 of the bytes actually loaded, so a stale-weights reload cannot pass unnoticed. */
    private static String sha256(java.nio.file.Path f) throws Exception {
        final java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
        final byte[] buf = new byte[1 << 16];
        try (java.io.InputStream in = java.nio.file.Files.newInputStream(f)) {
            for (int n; (n = in.read(buf)) > 0; ) {
                md.update(buf, 0, n);
            }
        }
        final StringBuilder sb = new StringBuilder();
        for (final byte b : md.digest()) {
            sb.append(String.format("%02x", b));
        }
        return sb.toString();
    }

    /** What a deal's replays need from its base game (read-only once queued). */
    private static final class RollBase {
        /** The base game's solver declarations: {decl, attack?1:0, options, chosen, runnerUp} + {vChosen, vAlt}. */
        java.util.List<int[]> combatRows = java.util.List.of();
        java.util.List<float[]> combatVals = java.util.List.of();
        /** Every counted solver declaration of the base game, {attack?1:0, options, chosen}: the combat piano. */
        int[][] combatLog;
        /** The base game's attack declarations' trigger answers and crack-back plans (NetAgent.attackLog); null for a
         *  base restored from a record written before they were kept. */
        int[][] attackLog;
        /** The base game's damage divisions (NetAgent.damageLog); null for a record written before they were kept. */
        int[][] damageLog;
        /** The base game's pre-combat lines (NetAgent.lineLog); null for a record written before they were kept. */
        int[][] lineLog;
        /** The base game's staged pre-combat choices (NetAgent.stageLog); null for a record written before they were kept. */
        int[][] stageLog;
        final int[] chosen;
        final int[] nCand;
        final int[] move;
        final int[] seat;
        final String[] type;
        final float[][] probs;
        /** Each decision's game turn; null for a base restored from a record written before turns were kept
         *  (its replays then play to the end). */
        int[] turn;
        int game;
        int winner;
        double seconds;

        RollBase(int n) {
            chosen = new int[n];
            turn = new int[n];
            nCand = new int[n];
            move = new int[n];
            seat = new int[n];
            type = new String[n];
            probs = new float[n][];
        }
    }

    /** A decision of a seat that is winning (its own V past {@code v}, or past {@code pos} of an {@code n}-decision base
     * game with V above 0): the only kind the decided-position weight thins. A losing seat is never thinned. */
    static boolean wonPosition(double value, int t, int n, double v, double pos) {
        return value > v || (t >= pos * n && value > 0);
    }

    /** A rollout work item: a deal's base game (cls 0) or one replay of it (cls 1, longest base first). */
    /**
     * *** A ROLLOUT BATCH THAT WAS STOPPED RESUMES; IT DOES NOT START OVER. ***
     *
     * <p>What a restart must know, and where it lives:
     * <ul>
     *   <li>which games are DONE: the game ids in the corpus at its last checkpoint (CorpusWriter cuts every column
     *       back to it), intersected with rollouts.tsv, which names each game's deal and role;</li>
     *   <li>what a finished BASE decided and which replays it scheduled: bases.tsv, one line per base, written and
     *       flushed BEFORE its replays are queued. A replay forces its base's decisions up to its deviation, and
     *       those live only in memory -- replaying the base instead would not reproduce them across threads.</li>
     * </ul>
     * A kept deal re-queues only its missing replays, from its base's record; every other deal is queued whole. A
     * base kept in the corpus without a record (killed between the two writes) is played again, and its old rows,
     * no longer named by rollouts.tsv, are never read -- the trainer selects rows through rollouts.tsv.
     */
    private static final class ResumeState {
        static final String BASES = "bases.tsv";
        static final String ROLL_HEADER = "deal\trole\tgame\twinner\tdev_t\tdev_seat\tdev_alt\tbase_pick\tp_alt"
                + "\tp_base\tdiverged\tbase_game\ttype\tn_decisions\tdecl_turn\n";

        static final class Base {
            final RollBase rb;
            final java.util.List<int[]> items;             // {role, dev0, dev1}
            final String line;

            Base(RollBase rb, java.util.List<int[]> items, String line) {
                this.rb = rb;
                this.items = items;
                this.line = line;
            }
        }

        final java.util.Map<Integer, Base> bases = new java.util.HashMap<>();
        final java.util.Set<Long> done = new java.util.HashSet<>();
        final java.util.List<String> keptLines = new java.util.ArrayList<>();
        int lines;
        int diverged;
        int changed;

        static long key(int di, int role) {
            return ((long) di << 32) | (role & 0xffffffffL);
        }

        /** Every base record in {@code dir}/bases.tsv by deal, whatever the corpus kept (branch mode reads a source). */
        static java.util.Map<Integer, Base> loadAllBases(java.nio.file.Path dir) throws java.io.IOException {
            final java.util.Map<Integer, Base> out = new java.util.HashMap<>();
            for (String ln : java.nio.file.Files.readAllLines(dir.resolve(BASES), java.nio.charset.StandardCharsets.UTF_8)) {
                if (ln.isBlank()) {
                    continue;
                }
                try {
                    out.put(Integer.parseInt(ln.substring(0, ln.indexOf('\t'))), decode(ln));
                } catch (RuntimeException e) {
                    // expected: the torn last line a kill leaves: that base cannot be branched
                    Failures.expected("SelfPlay.loadAllBases.tornLine", e);
                    // a torn last line: that base cannot be branched
                }
            }
            return out;
        }

        static ResumeState load(java.nio.file.Path dir, java.util.Set<Integer> kept) throws java.io.IOException {
            final ResumeState r = new ResumeState();
            final java.nio.file.Path bp = dir.resolve(BASES);
            if (java.nio.file.Files.exists(bp)) {
                for (String ln : java.nio.file.Files.readAllLines(bp, java.nio.charset.StandardCharsets.UTF_8)) {
                    if (ln.isBlank()) {
                        continue;
                    }
                    final Base b;
                    try {
                        b = decode(ln);
                    } catch (RuntimeException e) {
                        // expected: the torn last line a kill leaves: that base is played again
                        Failures.expected("SelfPlay.loadBases.tornLine", e);
                        continue;                              // a torn last line: that base is played again
                    }
                    if (kept.contains(b.rb.game)) {
                        r.bases.put(Integer.parseInt(ln.substring(0, ln.indexOf('\t'))), b);
                    }
                }
            }
            final java.nio.file.Path rp = dir.resolve("rollouts.tsv");
            final java.util.List<String[]> rows = new java.util.ArrayList<>();
            final java.util.List<String> raw = new java.util.ArrayList<>();
            if (java.nio.file.Files.exists(rp)) {
                final java.util.List<String> all = java.nio.file.Files.readAllLines(rp, java.nio.charset.StandardCharsets.UTF_8);
                for (int i = 1; i < all.size(); i++) {
                    final String[] f = all.get(i).split("\t", -1);
                    if (f.length < 15) {
                        continue;                              // a torn last line
                    }
                    rows.add(f);
                    raw.add(all.get(i));
                }
            }
            // A base is kept only with its record AND its line; its replays only while their base is kept.
            final java.util.Set<Integer> baseLine = new java.util.HashSet<>();
            for (String[] f : rows) {
                final int di = Integer.parseInt(f[0]);
                final Base b = r.bases.get(di);
                if ("0".equals(f[1]) && b != null && b.rb.game == Integer.parseInt(f[2])) {
                    baseLine.add(di);
                }
            }
            r.bases.keySet().retainAll(baseLine);
            for (int i = 0; i < rows.size(); i++) {
                final String[] f = rows.get(i);
                final int di = Integer.parseInt(f[0]);
                final int role = Integer.parseInt(f[1]);
                final int game = Integer.parseInt(f[2]);
                final Base b = r.bases.get(di);
                if (b == null || !kept.contains(game)) {
                    continue;
                }
                if (role == 0 ? b.rb.game != game : b.rb.game != Integer.parseInt(f[11])) {
                    continue;
                }
                if (!r.done.add(key(di, role))) {
                    continue;                                  // one line per (deal, role)
                }
                r.keptLines.add(raw.get(i));
                r.lines++;
                if (role != 0) {
                    final int w = Integer.parseInt(f[3]);
                    if ("1".equals(f[10])) {
                        r.diverged++;
                    } else if (!isSampleLeg(role) && decided(w) && w != b.rb.winner) {
                        r.changed++;
                    }
                }
            }
            return r;
        }

        /** rollouts.tsv and bases.tsv cut back to exactly what is kept, before anything is appended. */
        void rewrite(java.nio.file.Path dir) throws java.io.IOException {
            final StringBuilder sb = new StringBuilder(ROLL_HEADER);
            for (String ln : keptLines) {
                sb.append(ln).append('\n');
            }
            atomic(dir.resolve("rollouts.tsv"), sb.toString());
            final StringBuilder bb = new StringBuilder();
            for (Base b : bases.values()) {
                bb.append(b.line).append('\n');
            }
            atomic(dir.resolve(BASES), bb.toString());
        }

        private static void atomic(java.nio.file.Path p, String text) throws java.io.IOException {
            final java.nio.file.Path tmp = p.resolveSibling(p.getFileName() + ".tmp");
            java.nio.file.Files.writeString(tmp, text, java.nio.charset.StandardCharsets.UTF_8);
            java.nio.file.Files.move(tmp, p, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }

        // ---- one base per line: tab-separated fields; arrays comma-separated; lists of arrays ';'; null "N" ----

        static String encode(int di, RollBase rb, java.util.List<RollItem> items) {
            final StringBuilder it = new StringBuilder();
            for (RollItem x : items) {
                it.append(it.length() == 0 ? "" : ";").append(x.role).append(':').append(x.dev[0]).append(':')
                        .append(x.dev[1]);
            }
            final String[] types = new String[rb.type.length];
            for (int i = 0; i < types.length; i++) {
                final String t = rb.type[i] == null ? "N" : rb.type[i];
                if (t.indexOf(',') >= 0 || t.indexOf(';') >= 0 || t.indexOf('\t') >= 0) {
                    throw new IllegalStateException("decision type '" + t + "' holds a separator of the base record");
                }
                types[i] = t;
            }
            final java.util.List<float[]> probs = java.util.Arrays.asList(rb.probs);
            return di + "\t" + rb.game + "\t" + rb.winner + "\t" + rb.seconds + "\t" + rb.chosen.length
                    + "\t" + ints(rb.chosen) + "\t" + ints(rb.nCand) + "\t" + ints(rb.move) + "\t" + ints(rb.seat)
                    + "\t" + String.join(",", types) + "\t" + floatRows(probs) + "\t" + intRows(rb.combatRows)
                    + "\t" + floatRows(rb.combatVals)
                    + "\t" + intRows(rb.combatLog == null ? null : java.util.Arrays.asList(rb.combatLog))
                    + "\t" + it + "\t" + (rb.turn == null ? "" : ints(rb.turn))
                    + "\t" + intRows(rb.attackLog == null ? null : java.util.Arrays.asList(rb.attackLog))
                    + "\t" + intRows(rb.damageLog == null ? null : java.util.Arrays.asList(rb.damageLog))
                    + "\t" + intRows(rb.lineLog == null ? null : java.util.Arrays.asList(rb.lineLog))
                    + "\t" + intRows(rb.stageLog == null ? null : java.util.Arrays.asList(rb.stageLog));
        }

        static Base decode(String ln) {
            final String[] f = ln.split("\t", -1);
            if (f.length < 15 || f.length > 20) {
                throw new IllegalArgumentException("base record has " + f.length + " fields");
            }
            final int n = Integer.parseInt(f[4]);
            final RollBase rb = new RollBase(n);
            rb.game = Integer.parseInt(f[1]);
            rb.winner = Integer.parseInt(f[2]);
            rb.seconds = Double.parseDouble(f[3]);
            copy(parseInts(f[5]), rb.chosen);
            copy(parseInts(f[6]), rb.nCand);
            copy(parseInts(f[7]), rb.move);
            copy(parseInts(f[8]), rb.seat);
            if (f.length >= 16 && !f[15].isEmpty()) {
                copy(parseInts(f[15]), rb.turn);
            } else {
                rb.turn = null;                       // an older record: no turns, so no truncation
            }
            final String[] ty = n == 0 ? new String[0] : f[9].split(",", -1);
            for (int i = 0; i < n; i++) {
                rb.type[i] = "N".equals(ty[i]) ? null : ty[i];
            }
            final java.util.List<float[]> pr = parseFloatRows(f[10]);
            for (int i = 0; i < n; i++) {
                rb.probs[i] = pr.get(i);
            }
            rb.combatRows = parseIntRows(f[11]);
            rb.combatVals = parseFloatRows(f[12]);
            final java.util.List<int[]> log = parseIntRows(f[13]);
            rb.combatLog = log == null ? null : log.toArray(new int[0][]);
            final java.util.List<int[]> attacks = f.length >= 17 ? parseIntRows(f[16]) : null;
            rb.attackLog = attacks == null ? null : attacks.toArray(new int[0][]);
            final java.util.List<int[]> damages = f.length >= 18 ? parseIntRows(f[17]) : null;
            rb.damageLog = damages == null ? null : damages.toArray(new int[0][]);
            final java.util.List<int[]> lines = f.length >= 19 ? parseIntRows(f[18]) : null;
            rb.lineLog = lines == null ? null : lines.toArray(new int[0][]);
            final java.util.List<int[]> stages = f.length >= 20 ? parseIntRows(f[19]) : null;
            rb.stageLog = stages == null ? null : stages.toArray(new int[0][]);
            final java.util.List<int[]> items = new java.util.ArrayList<>();
            if (!f[14].isEmpty()) {
                for (String x : f[14].split(";")) {
                    final String[] q = x.split(":");
                    items.add(new int[]{Integer.parseInt(q[0]), Integer.parseInt(q[1]), Integer.parseInt(q[2])});
                }
            }
            return new Base(rb, items, ln);
        }

        private static void copy(int[] src, int[] dst) {
            if (src.length != dst.length) {
                throw new IllegalArgumentException("array of " + src.length + ", record says " + dst.length);
            }
            System.arraycopy(src, 0, dst, 0, src.length);
        }

        private static String ints(int[] a) {
            final StringBuilder sb = new StringBuilder();
            for (int i = 0; i < a.length; i++) {
                sb.append(i == 0 ? "" : ",").append(a[i]);
            }
            return sb.toString();
        }

        private static int[] parseInts(String s) {
            if (s.isEmpty()) {
                return new int[0];
            }
            final String[] p = s.split(",");
            final int[] a = new int[p.length];
            for (int i = 0; i < p.length; i++) {
                a[i] = Integer.parseInt(p[i]);
            }
            return a;
        }

        private static String intRows(java.util.List<int[]> rows) {
            if (rows == null) {
                return "N";
            }
            final StringBuilder sb = new StringBuilder();
            for (int i = 0; i < rows.size(); i++) {
                sb.append(i == 0 ? "" : ";").append(rows.get(i) == null ? "N" : ints(rows.get(i)));
            }
            return sb.toString();
        }

        private static java.util.List<int[]> parseIntRows(String s) {
            if ("N".equals(s)) {
                return null;
            }
            final java.util.List<int[]> out = new java.util.ArrayList<>();
            if (s.isEmpty()) {
                return out;
            }
            for (String r : s.split(";", -1)) {
                out.add("N".equals(r) ? null : parseInts(r));
            }
            return out;
        }

        private static String floatRows(java.util.List<float[]> rows) {
            if (rows == null) {
                return "N";
            }
            final StringBuilder sb = new StringBuilder();
            for (int i = 0; i < rows.size(); i++) {
                sb.append(i == 0 ? "" : ";");
                final float[] a = rows.get(i);
                if (a == null) {
                    sb.append('N');
                    continue;
                }
                for (int j = 0; j < a.length; j++) {
                    sb.append(j == 0 ? "" : ",").append(Float.toString(a[j]));   // round-trips exactly
                }
            }
            return sb.toString();
        }

        private static java.util.List<float[]> parseFloatRows(String s) {
            if ("N".equals(s)) {
                return null;
            }
            final java.util.List<float[]> out = new java.util.ArrayList<>();
            if (s.isEmpty()) {
                return out;
            }
            for (String r : s.split(";", -1)) {
                if ("N".equals(r)) {
                    out.add(null);
                    continue;
                }
                final String[] p = r.isEmpty() ? new String[0] : r.split(",");
                final float[] a = new float[p.length];
                for (int j = 0; j < p.length; j++) {
                    a[j] = Float.parseFloat(p[j]);
                }
                out.add(a);
            }
            return out;
        }
    }

    private static final class RollItem implements Comparable<RollItem> {
        private static final java.util.concurrent.atomic.AtomicLong SEQ = new java.util.concurrent.atomic.AtomicLong();
        final int cls;
        final double expect;
        final long seq = SEQ.getAndIncrement();
        final int di;
        final int role;
        final int[] dev;
        final RollBase base;
        /** Branch-pair replays only: the branch seed (-1 = an ordinary replay) and the arm (0 base, 1 alternative). */
        long branchK = -1L;
        int branchArm;

        RollItem(int cls, double expect, int di, int role, int[] dev, RollBase base) {
            this.cls = cls;
            this.expect = expect;
            this.di = di;
            this.role = role;
            this.dev = dev;
            this.base = base;
        }

        @Override
        public int compareTo(RollItem o) {
            if (cls != o.cls) {
                return Integer.compare(cls, o.cls);
            }
            if (expect != o.expect) {
                return Double.compare(o.expect, expect);
            }
            return Long.compare(seq, o.seq);
        }
    }

    /**
     * awaitGameOver({@link #GAME_CAP_MS}), REPORTING a slow game instead of dropping it silently. At 120 s and again at the cap it
     * prints turn / phase / the parked decision, the battlefield and sampled stacks of the game thread: two
     * snapshots separate a game that is slow but ADVANCING (turn moved) from one stuck on the same question. A pilot
     * run once lost several games per generation to the cap -- one stuck making few decisions -- and one kept
     * running after it (see GameSession.retire); nothing said why.
     */
    /**
     * Wall-clock cap on one game, -Daz.gamecapsec (seconds). Some deals cannot end under the rules -- Platinum
     * Angel against Elixir of Immortality: one side cannot lose, the other never decks -- and Forge enforces no turn
     * limit, so such a game runs until this cap while holding a worker thread, and the batch cannot finish before
     * it does. A capped game records nothing and its deal drops out of the pairs. Keep the cap well above the
     * longest REAL game at the thread count in use: capping real games drops the long tail and biases what is left
     * toward short games.
     */
    static final long GAME_CAP_MS = 1000L * Job.l("gamecapsec", 180L);

    /** -Daz.drawsec (seconds, default 30; 0 = off): a game still running this long is a draw (GameSession.declareTimeDraw). */
    static final long DRAW_MS = 1000L * Job.l("drawsec", 30L);
    static final java.util.concurrent.atomic.AtomicLong TIME_DRAWS = new java.util.concurrent.atomic.AtomicLong();

    /** The game ran to -Daz.drawsec: scored a draw, one short line (no stack dump: it is a rule, not a fault). */
    static boolean timeDrawLine(GameSession session, String label, int gid) {
        TIME_DRAWS.incrementAndGet();
        System.out.printf("TIMEDRAW %s (game id %d) at turn %d: %d s (-Daz.drawsec), a draw%n", label, gid,
                session.turnNumber(), DRAW_MS / 1000);
        return false;
    }

    /**
     * -Daz.bo3: every pairing is a best-of-3 MATCH (the match loop in the plain self-play worker). Game 1 is exactly
     * the game a run without the flag plays; games 2 and 3 use seeds BO3_SEED_STRIDE apart, so no game of a match
     * shares a deal with any game-1 deal of the run. Game 3 is played only at 1-1. Each game, its seats, the winner
     * and both seats' end-of-game estimates of the opponent go to MatchLog (match.tsv beside the corpus).
     */
    static final boolean BO3 = Job.flag("bo3");

    /**
     * dealplans=FILE (run file): recorded deals (Deal), each played again on its pairing's game 1 (a single game, so run
     * without bo3). Tab-separated, written by tools/playtest_deals.py from a playtest log:
     * {@code P pair first-role seat0-role seat1-role} and {@code L pair role mulligan card card ...} (top first;
     * mulligan 0 is the opening library, k the k-th reshuffle). A pairing with no plan is dealt as usual.
     */
    static final Map<Integer, Deal.Plan> DEAL_PLANS = loadDealPlans(Job.str("dealplans", ""));

    private static Map<Integer, Deal.Plan> loadDealPlans(String file) {
        if (file.isEmpty()) {
            return null;
        }
        final Map<Integer, String[]> heads = new java.util.HashMap<>();
        final Map<Integer, Map<String, List<String>>> opening = new java.util.HashMap<>();
        final Map<Integer, Map<String, List<List<String>>>> mulls = new java.util.HashMap<>();
        try {
            for (String line : java.nio.file.Files.readAllLines(java.nio.file.Path.of(file),
                    java.nio.charset.StandardCharsets.UTF_8)) {
                final String[] f = line.split("\t");
                if (f.length < 2 || line.startsWith("#")) {
                    continue;
                }
                final int pair = Integer.parseInt(f[1]);
                if (f[0].equals("P")) {
                    heads.put(pair, new String[]{f[2], f[3], f[4]});
                } else if (f[0].equals("L")) {
                    final String role = f[2];
                    final int k = Integer.parseInt(f[3]);
                    final List<String> cards = new java.util.ArrayList<>(java.util.Arrays.asList(f).subList(4, f.length));
                    if (k == 0) {
                        opening.computeIfAbsent(pair, x -> new java.util.HashMap<>()).put(role, cards);
                    } else {
                        final List<List<String>> l = mulls.computeIfAbsent(pair, x -> new java.util.HashMap<>())
                                .computeIfAbsent(role, x -> new java.util.ArrayList<>());
                        while (l.size() < k) {
                            l.add(null);
                        }
                        l.set(k - 1, cards);
                    }
                }
            }
        } catch (java.io.IOException e) {
            throw new IllegalStateException("dealplans=" + file + " unreadable", e);
        }
        final Map<Integer, Deal.Plan> out = new java.util.HashMap<>();
        for (var en : heads.entrySet()) {
            final String[] h = en.getValue();
            out.put(en.getKey(), new Deal.Plan(h[0], opening.getOrDefault(en.getKey(), Map.of()),
                    mulls.getOrDefault(en.getKey(), Map.of()), new String[]{h[1], h[2]}));
        }
        System.out.println("DEAL PLANS: " + out.size() + " recorded deals from " + file);
        return out;
    }
    /**
     * -Daz.fillgroups=FILE: PAIRED FILL MATCHES (the constructed builder's update from games). FILE lines are
     * "deckIndex group k": which decklist entries are fills (75s), the group (one anchor's fills) and the fill's index in
     * it. Every pairing holds exactly one fill and carries "key K with P": a fill pair is TWO ordinary best-of-3 matches,
     * fill a and fill b against the same opponent with the fill on the same seat, both seeded from the shared key K, so
     * they play the same seeds; game 1's libraries are slot-held, the pair's higher deck aligned slot for slot to the
     * lower (GameSession.alignedSlots), on a deal searched so a slot where they differ is in the top
     * SlotDeals.BOARD_TOPN. Both seats board between games (the pilot's sideboarder); game 3 is played as in any match,
     * because the match's result is what is paired. Each
     * match's line goes to fill_matches.tsv ({@link FillMatches}). Needs -Daz.bo3.
     */
    /** Matches whose first game finished (over or drawn), this run: the batch's completion count with replays. */
    static final java.util.concurrent.atomic.AtomicInteger MATCHES_FIRST_DONE = new java.util.concurrent.atomic.AtomicInteger();
    static final String FILL_GROUPS = Job.str("fillgroups", "");
    static final boolean FILL_ON = !FILL_GROUPS.isEmpty();
    static final java.util.concurrent.atomic.AtomicLong FILL_SEARCHED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FILL_FOUND = new java.util.concurrent.atomic.AtomicLong();

    private static String deckId(String path) {
        final String f = java.nio.file.Path.of(path).getFileName().toString();
        return f.endsWith(".dck") ? f.substring(0, f.length() - 4) : f;
    }
    static final long BO3_SEED_STRIDE = 1L << 40;

    /** The cards seat `seat` has shown publicly at the end of a game (battlefield, graveyard, exile), by name. */
    static Map<String, Integer> revealed(GameSession session, int seat) {
        final Map<String, Integer> out = new java.util.TreeMap<>();
        try {
            final forge.game.Game g = session.liveGame();
            if (g == null || seat < 0 || seat >= g.getRegisteredPlayers().size()) {
                return out;
            }
            final forge.game.player.Player p = g.getRegisteredPlayers().get(seat);
            for (forge.game.zone.ZoneType z : new forge.game.zone.ZoneType[]{forge.game.zone.ZoneType.Battlefield,
                    forge.game.zone.ZoneType.Graveyard, forge.game.zone.ZoneType.Exile}) {
                for (forge.game.card.Card c : p.getCardsIn(z)) {
                    if (!c.isToken() && !c.isFaceDown() && c.getOwner() != null && c.getOwner().equals(p)) {
                        out.merge(c.getName(), 1, Integer::sum);
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("SelfPlay.revealed", e);
            // a game that ended oddly leaves what was read
        }
        return out;
    }

    /** rollouts.tsv winner of a DRAWN game (GameSession.isDrawn): a known outcome, unlike -1 (unfinished) and -2
     *  (retired at the label horizon). train_rollout scores it 0 for either seat. */
    static final int ROLL_DRAW = -3;

    /**
     * How a game ended, by GameSession's rules, for a driver that waits on its own (DraftPlay, DraftRollout): its winner's
     * seat; ROLL_DRAW for a draw (Forge's own, a proven lock -- both libraries empty, a loop, the turn limit -- or a time
     * draw already declared; a game still running at its cap is offered declareStalemate, as GameRunner offers it); -1
     * when it was still running and is no draw (unfinished). {@code over}: the wait saw the game end.
     */
    static int outcomeOf(GameSession s, boolean over) {
        if (s.isDrawn() || (!over && s.declareStalemate())) {
            return ROLL_DRAW;
        }
        return over ? s.winnerSeat() : -1;
    }

    /** A finished game's score for {@code seat}: +1 won, 0 drawn (ROLL_DRAW), -1 lost. */
    static int scoreFor(int winner, int seat) {
        return winner == seat ? 1 : winner == ROLL_DRAW ? 0 : -1;
    }


    /**
     * -Daz.rollhold=W: the HOLD CURRICULUM. A decision that CAST a card offering that card's holds (HoldOptions) is a deviation point with
     * sampling weight W, and its deviation is one of its holds (any, whatever the policy's probability: a timing the
     * policy never tries is exactly what this is for). 0 = off: hold candidates are then ordinary alternatives under the
     * top-k and probability floor.
     */
    static final double ROLL_HOLD = Double.parseDouble(Job.str("rollhold", "0"));
    /**
     * -Daz.rolleot=W: the END-STEP CURRICULUM. A pass in the opponent's end step with a card castable from hand (or a
     * fetchland to crack) is a deviation point with sampling weight W, and its deviation is one of those, uniformly,
     * whatever the policy's probability: instant-speed plays the policy gives almost nothing never clear the ordinary
     * probability floor, so no replay ever tested one. 0 = off.
     */
    static final double ROLL_EOT = Double.parseDouble(Job.str("rolleot", "0"));
    /**
     * -Daz.rolleotall=K: EVERY end-step point, as extra replays. Each pass in the opponent's end step with a card castable
     * (the end-step curriculum's points, same exclusions) gets its own replay casting one of them, uniformly, up to K per
     * base game, ON TOP OF the ordinary replays. 0 = off.
     */
    static final int ROLL_EOT_ALL = Job.i("rolleotall", 0);
    /**
     * -Daz.rollneedabil (default off): a base game is played only if its deal can offer the end-step curriculum an
     * ability -- some player's opening hand or next three library cards hold a card with one
     * (NetAgent.dealOffersEndStepAbility); any other is stopped at its first decision, discarded and counted
     * (done.properties rollout_skipped): a deal without such a card costs a whole game and yields no end-step label.
     */
    static final boolean ROLL_NEED_ABIL = Job.flag("rollneedabil");
    /** End-step deviation candidates that were an ability of a permanent of ours (counted per candidate offered). */
    static final java.util.concurrent.atomic.AtomicLong ROLL_EOT_ALL_POINTS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong ROLL_EOT_POINTS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong ROLL_HOLD_POINTS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** A HOLD DEVIATES ONLY FROM CASTING ITS CARD. *** A hold of X is a curriculum alternative only where the decision
     * cast X (the same card, spell vs ability as the hold); pass the turn only where the decision cast anything. The
     * question a hold answers is "this card now, or later?": deviating to it from a pass compared two lines that both
     * kept the card (a replay that measured nothing), and from a land drop it compared an ordering, not the card's timing.
     */
    static boolean holdAnswersCast(NetAgent.Decision d, int k) {
        if (d.castName == null) {
            return false;
        }
        if (d.holdWindow[k] == HoldOptions.PASS_TURN) {
            return true;
        }
        if (d.holdWindow[k] == HoldOptions.MAIN2) {
            // *** NEVER FORCED. *** Forced, it mostly tested holding back creatures that attack. A second-main hold
            // learns from the games that played it anyway: a plain pass followed by the card cast first thing in our
            // second main phase is credited to it (tools/hold_relabel.py effective picks, train_rollout).
            return false;
        }
        return d.castName.equals(d.holdNames[k]) && d.castSpell == d.holdSpell[k];
    }

    /**
     * -Daz.rollidleall=K (default 2): EVERY IDLE CAST, as extra replays. A cast whose own enters trigger is removal with
     * nothing of the opponent's to aim at (Nekrataal into an empty board), or that every payment of which cracks a
     * sacrificed mana source (Black Lotus), is replayed passing instead with that card kept in hand for the rest of the
     * turn (NetAgent.idlePass), up to K per base game ON TOP OF the ordinary replays. The policy rarely gives the pass
     * the probability floor at such a moment, so without this no label ever says whether waiting was better. 0 = off.
     */
    static final int ROLL_IDLE_ALL = Job.i("rollidleall", 2);
    static final java.util.concurrent.atomic.AtomicLong ROLL_IDLE_ALL_POINTS = new java.util.concurrent.atomic.AtomicLong();
    /**
     * -Daz.rollsweephold=K (default 0, off): EVERY CREATURE CAST INTO OUR OWN SWEEPER, as extra replays. A creature
     * spell cast while our hand holds a sweeper that would take it with the rest (NetAgent.sweepHold) is replayed
     * playing the policy's best option that casts no creature, with that creature kept in hand until our next turn by
     * every pick, the policy's and the solvers' (ExternalController.sweepBanName), up to K per base game ON TOP OF the
     * ordinary replays. The policy almost never gives the hold the probability floor, so without this no label ever
     * says whether keeping the creature back for the sweeper was better.
     */
    static final int ROLL_SWEEP_HOLD = Job.i("rollsweephold", 0);
    static final java.util.concurrent.atomic.AtomicLong ROLL_SWEEP_HOLD_POINTS = new java.util.concurrent.atomic.AtomicLong();
    /**
     * -Daz.rollsweepnow=K (default 0, off): EVERY SWEEP THE POLICY PASSED ON, as extra replays. A spell decision where a
     * sweeper that takes at least one of their creatures AND whose filter covers ours (a wrath, not a one-sided sweeper)
     * was castable and the pick was something else
     * (NetAgent.sweepNow) is replayed casting it, up to K per base game ON TOP OF the ordinary replays: does the pilot
     * fire its sweeper too seldom?
     */
    static final int ROLL_SWEEP_NOW = Job.i("rollsweepnow", 0);
    static final java.util.concurrent.atomic.AtomicLong ROLL_SWEEP_NOW_POINTS = new java.util.concurrent.atomic.AtomicLong();
    /** The hold candidates a curriculum deviation may take at this decision (not the one chosen). */
    static int[] holdAlternatives(NetAgent.Decision d) {
        if (ROLL_HOLD <= 0 || d.holdIdx == null) {
            return new int[0];
        }
        final java.util.List<Integer> out = new java.util.ArrayList<>();
        for (int k = 0; k < d.holdIdx.length; k++) {
            if (d.holdIdx[k] != d.chosen && holdAnswersCast(d, k)) {
                out.add(d.holdIdx[k]);
            }
        }
        return out.stream().mapToInt(Integer::intValue).toArray();
    }

    /**
     * -Daz.rollholdother=S: holds OUTSIDE the hold curriculum (all of them when -Daz.rollhold is off), our-second-main
     * holds and pass the turn included. At a deviation point offering any, the deviation is one of them with probability S (always, if
     * the point has no ordinary alternative), whatever the policy's probability. A point whose only alternatives are
     * such holds is sampled at weight S, so they stay about that share of all deviations. 0 = off: they are then ordinary alternatives under the top-k and probability floor.
     */
    static final double ROLL_HOLD_OTHER = Double.parseDouble(Job.str("rollholdother", "0"));
    static final java.util.concurrent.atomic.AtomicLong ROLL_HOLD_OTHER_POINTS = new java.util.concurrent.atomic.AtomicLong();

    /** The hold candidates outside the curriculum's cards a deviation may take at this decision (not the one chosen). */
    static int[] otherHoldAlternatives(NetAgent.Decision d) {
        if (ROLL_HOLD_OTHER <= 0 || d.holdIdx == null) {
            return new int[0];
        }
        final java.util.List<Integer> out = new java.util.ArrayList<>();
        for (int k = 0; k < d.holdIdx.length; k++) {
            if (d.holdIdx[k] != d.chosen && holdAnswersCast(d, k) && !(ROLL_HOLD > 0)) {
                out.add(d.holdIdx[k]);
            }
        }
        return out.stream().mapToInt(Integer::intValue).toArray();
    }

    /**
     * A role of 100 or more: a branch-pair replay (role * 1000 + k * 2 + arm). It is redealt at its deviation
     * (LabelRedeal, seeded from {@code role % 100}), stops at the label horizon whatever its base did, and is never
     * counted as an outcome its base changed. Ordinary replays and curricula number their roles from 1 and stay below.
     */
    static boolean isSampleLeg(int role) {
        return role >= 100;
    }

    /** A game whose outcome is known: a winning seat, or a draw. */
    static boolean decided(int winner) {
        return winner >= 0 || winner == ROLL_DRAW;
    }

    /** A truncating replay's wait: true when the game ends, false when it reaches its label horizon (the caller
     *  retires it) or the game cap elapses (reported, as awaitReporting reports a timeout). */
    static boolean awaitOrTruncate(GameSession session, NetAgent.Rollout ro, String label, int gid)
            throws InterruptedException {
        final long t0 = System.nanoTime();
        final long end = t0 + GAME_CAP_MS * 1_000_000L;
        while (System.nanoTime() < end) {
            if (DRAW_MS > 0 && System.nanoTime() - t0 >= DRAW_MS * 1_000_000L && session.declareTimeDraw()) {
                return timeDrawLine(session, label, gid);
            }
            if (session.awaitOverOrStalemate(10)) {
                return true;
            }
            if (ro.truncReached) {
                return false;
            }
            if (session.isDrawn()) {
                return stalemateLine(session, label, gid);
            }
            if (session.threadDied()) {
                return diedLine(session, label, gid);
            }
        }
        System.out.printf("TIMEOUT %s (game id %d) at %d s before its label horizon: %s%n", label, gid,
                GAME_CAP_MS / 1000, session.stuckSummary());
        return false;
    }

    /** A game whose thread ended without a game over (GameSession.threadDied): unfinished, and never waited for. */
    static final java.util.concurrent.atomic.AtomicLong DIED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** A BATCH REPORTS ITS OWN COUNTS, NOT THE JVM'S. *** Zeroes every static counter that done.properties returns or
     * that the batch readout prints beside them (rollout curricula, deaths and time draws, sideboard pairs, lethal, aim,
     * probe, idle, crack-back, fizzle, redeal), before the batch's first game. A serve JVM plays many batches; without
     * this each batch's done.properties and log carried the sum of every batch before it. In a one-shot JVM they are
     * already zero here. Measurement only: nothing in play reads them. The profiling epilogue's counters of other
     * classes are outside this set and stay per JVM.
     */
    static void resetBatchCounters() {
        for (java.util.concurrent.atomic.AtomicLong a : new java.util.concurrent.atomic.AtomicLong[]{
                ROLL_EOT_ALL_POINTS, ROLL_EOT_POINTS, ROLL_HOLD_POINTS, ROLL_IDLE_ALL_POINTS, ROLL_HOLD_OTHER_POINTS, ROLL_SWEEP_HOLD_POINTS, ROLL_SWEEP_NOW_POINTS,
                ExternalController.SWEEP_BAN_LEAKED, DIED, TIME_DRAWS,
                LabelRedeal.APPLIED, CombatSolver.REL_DECLS, RolloutController.SOLVER_DISCARDS}) {
            a.set(0);
        }
        NetAgent.resetBatchCounters();
        Lethal.resetCounters();
        Fizzle.resetCounters();
    }

    /**
     * *** THE ENCODER/NET/SCORE SPLIT SUMS EVERY WORKER'S GAMES. *** An agent's timers are cumulative over its worker's
     * games, so each game adds only what grew since this worker last added ({@code seen}). Setting the totals to one
     * agent's cumulative value instead kept only the last worker to finish a game (threads > 1) and, after the warmup
     * reset, put the warmup games back in; the rollout and variant paths never added at all, so their split read zero.
     */
    static void addTimers(NetAgent agent, long[] seen, java.util.concurrent.atomic.AtomicLong enc,
                          java.util.concurrent.atomic.AtomicLong net, java.util.concurrent.atomic.AtomicLong score) {
        final long e = agent.encoderNanos();
        final long n = agent.netNanos();
        final long s = agent.scoreNanos();
        enc.addAndGet(e - seen[0]);
        net.addAndGet(n - seen[1]);
        score.addAndGet(s - seen[2]);
        seen[0] = e;
        seen[1] = n;
        seen[2] = s;
    }

    static boolean diedLine(GameSession session, String label, int gid) {
        DIED.incrementAndGet();
        System.out.printf("DIED %s (game id %d) at turn %d: its game thread ended without a game over (the UNCAUGHT "
                + "trace on stderr says why); unfinished, not waited for%n", label, gid, session.turnNumber());
        return false;
    }

    /** A game ended early as a proven lock (GameSession.awaitOverOrStalemate): not a timeout, so no stack dump. */
    static boolean stalemateLine(GameSession session, String label, int gid) {
        System.out.printf("STALEMATE %s (game id %d) at turn %d: %s%n", label, gid, session.turnNumber(),
                session.loopDrawn() ? "a loop (" + NetAgent.LOOP_FORCED + " forced windows in a row), a draw"
                        : session.pastTurnLimit() ? "turn limit (" + GameSession.TURN_LIMIT + "), a draw"
                        : "both libraries empty, nobody can lose");
        return false;
    }

    static boolean awaitReporting(GameSession session, NetAgent agent, String label, int gid, long seedForLog,
                                  String decksForLog) throws InterruptedException {
        final long cap = GAME_CAP_MS;
        if (DRAW_MS > 0 && DRAW_MS < cap) {
            if (session.awaitOverOrStalemate(DRAW_MS)) {
                return true;
            }
            if (session.isDrawn()) {
                return stalemateLine(session, label, gid);
            }
            if (session.threadDied()) {
                return diedLine(session, label, gid);
            }
            if (session.declareTimeDraw()) {
                return timeDrawLine(session, label, gid);
            }
            return true;                                 // it ended between the wait and the check
        }
        final long slow = GameTimes.SLOW_MS <= 0 ? cap : Math.min(GameTimes.SLOW_MS, cap);
        if (session.awaitOverOrStalemate(slow)) {
            return true;
        }
        if (session.isDrawn()) {
            return stalemateLine(session, label, gid);
        }
        if (session.threadDied()) {
            return diedLine(session, label, gid);
        }
        final int d1 = agent.decisions().size();
        if (slow < cap) {
            GameTimes.dumpSlow(session, label + " (game id " + gid + ")", slow, d1, seedForLog, decksForLog);
            if (session.awaitOverOrStalemate(cap - slow)) {
                System.out.printf("SLOW %s finished after %d s: %s%n", label, slow / 1000, session.resultSummary());
                return true;
            }
            if (session.isDrawn()) {
                return stalemateLine(session, label, gid);
            }
            if (session.threadDied()) {
                return diedLine(session, label, gid);
            }
        }
        System.out.printf("TIMEOUT %s (game id %d) at %d s: %s, %d decisions (+%d since the slow dump)%nBATTLEFIELD%n%s%n"
                        + "STACKS%n%s%n", label, gid, cap / 1000, session.stuckSummary(), agent.decisions().size(),
                agent.decisions().size() - d1, session.battlefieldSummary(), session.sampledStacks(4, 30, 200));
        System.out.flush();
        return false;
    }

    /**
     * The combat solver's value net, read through ITS OWN card matrix when the pilot has one (solver_matrix.bin and
     * solver_card_index.txt), else a sidecar {@code <weights>.matrix} (line 1 the matrix, line 2 its card index, absolute
     * paths), else the pilot's. A solver kept frozen across a card-vector change keeps the representation it was
     * trained on this way; the sidecar travels with the weights, so every launcher that names the solver agrees.
     * The second index must list the same rows as the encoder's; only its matrix identity may differ.
     */
    static Net loadSolverValueNet(java.nio.file.Path pv, java.nio.file.Path defaultMatrix, String indexSig)
            throws java.io.IOException {
        String svm = Pilot.file(Pilot.SOLVER_MATRIX);
        String svi = Pilot.file(Pilot.SOLVER_CARD_INDEX);
        final java.nio.file.Path side = java.nio.file.Paths.get(pv.toString() + ".matrix");
        if (svm.isEmpty() && java.nio.file.Files.exists(side)) {
            final java.util.List<String> l = java.nio.file.Files.readAllLines(side, java.nio.charset.StandardCharsets.UTF_8);
            svm = l.size() > 0 ? l.get(0).trim() : "";
            svi = l.size() > 1 ? l.get(1).trim() : "";
        }
        final java.nio.file.Path m = svm.isEmpty() ? defaultMatrix : java.nio.file.Paths.get(svm);
        final String sig = svi.isEmpty() ? indexSig
                : sameRowsSig(java.nio.file.Paths.get(Pilot.cardIndex()),
                              java.nio.file.Paths.get(svi));
        // the judge's censored rows (a card with the activated abilities a Pithing Needle stops taken out), for
        // TargetSearch.pinName's overlays; nothing reads them otherwise
        final String censor = Pilot.file(Pilot.SOLVER_CENSOR);
        final Net n = Net.load(pv, m, CorpusFormat.layoutHash(), sig,
                censor.isEmpty() ? null : java.nio.file.Paths.get(censor));
        if (!svm.isEmpty()) {
            System.out.println("SOLVER VALUE NET reads its own matrix " + m + " (sig " + sig + ")");
        }
        return n;
    }

    /**
     * The matrix identity recorded in {@code other}, after checking that it lists exactly the rows of {@code main}: a
     * second matrix is only usable through the one index the encoder resolves names with if every name keeps its row.
     */
    static String sameRowsSig(java.nio.file.Path main, java.nio.file.Path other) throws java.io.IOException {
        final java.util.List<String> a = java.nio.file.Files.readAllLines(main, java.nio.charset.StandardCharsets.UTF_8);
        final java.util.List<String> b = java.nio.file.Files.readAllLines(other, java.nio.charset.StandardCharsets.UTF_8);
        final java.util.List<String> ra = a.stream().filter(l -> !l.startsWith("#")).collect(java.util.stream.Collectors.toList());
        final java.util.List<String> rb = b.stream().filter(l -> !l.startsWith("#")).collect(java.util.stream.Collectors.toList());
        if (!ra.equals(rb)) {
            throw new IllegalStateException(other + " does not list the same rows as " + main
                    + "; its matrix would embed different cards under the encoder's row numbers");
        }
        for (String l : b) {
            if (l.startsWith("# matrix ")) {
                return l.substring("# matrix ".length()).trim();
            }
        }
        throw new IllegalStateException(other + " records no matrix identity");
    }
}
