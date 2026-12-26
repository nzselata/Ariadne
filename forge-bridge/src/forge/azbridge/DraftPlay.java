package forge.azbridge;

import forge.deck.CardPool;
import forge.deck.Deck;
import forge.deck.DeckSection;
import forge.gamemodes.limited.BoosterDraft;
import forge.card.ColorSet;
import forge.card.MagicColor;
import forge.gamemodes.limited.DeckColors;
import forge.gamemodes.limited.LimitedDeckBuilder;
import forge.gamemodes.limited.LimitedPlayer;
import forge.gamemodes.limited.LimitedPoolType;
import forge.item.PaperCard;
import forge.model.CardBlock;
import forge.model.FModel;
import forge.card.CardEdition;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Draft a pod with ALL EIGHT SEATS on one decider, build the eight decks, play the round robin.
 *
 * <p>*** WHAT THIS MEASURES FIRST, AND WHY THAT COMES BEFORE ANY TRAINING. ***
 * The target is R-NaD over draft picks: a pod is one episode, 8 seats x ~45 picks on an interleaved
 * timeline, reward = win share over the pod, zero-sum by construction because every game has one
 * winner. The whole design rests on a number nobody has measured -- HOW FAR APART are the eight
 * seats' win shares, against the standard error of measuring one? If the between-seat spread beats
 * the within-seat error the reward carries signal; if not, no R-NaD machinery rescues it and the
 * design dies here for the price of a harness.
 *
 * <p>So it runs with a RANDOM decider first, deliberately. Cold start is where training begins, and
 * it is the regime the project's pick-importance curve explicitly does NOT cover -- that curve
 * assumes good drafters. A random drafter makes incoherent pools and LimitedDeckBuilder will make
 * poor decks from all eight, so the spread may be dominated by which seat stumbled into a playable
 * colour pair rather than by pick quality. That is exactly what has to be read before anything is
 * trained on it.
 *
 * <p>*** THE ROUND ROBIN IS FORGE vs FORGE. *** The drafter is what is being measured, so the
 * gameplay policy stays out of the loop: both seats are Forge's AI. It is also several times faster --
 * the repaired profile puts decider.decide at most of game-thread wall.
 *
 * <p>{@code -Daz.pods -Daz.gpp -Daz.block -Daz.seed}
 */
public final class DraftPlay {
    private DraftPlay() {}

    static final int SEATS = 8;

    public static void main(String[] args) throws Exception {
        System.out.println(AzFlags.describe());   // what this run resolved every switch to
        // the reproducers are program arguments (ToolArgs), not -D properties: no run sets them by accident
        final ToolArgs ta = ToolArgs.parse("draftplay", args, "onegame", "onegamereps", "onlygame", "onlygames",
                "loaddecks");
        final String one = ta.str("onegame", "");
        ONE_GAME_REPS = ta.i("onegamereps", 1);
        ONLY_GAME = ta.str("onlygame", "");
        DraftRollout.ONLY_GAMES = ta.str("onlygames", "");
        LOAD_DECKS = ta.str("loaddecks", "");
        System.out.println(ta.describe());
        JvmCheck.require();
        AllocReport.start();
        // Forge resolves res/ against the process cwd, so the harness asserts that here rather
        // than dying three frames deep in a resource loader. Same contract as SelfPlay.
        if (!new java.io.File("res").isDirectory()) {
            throw new IllegalStateException("DraftPlay must run with the working directory set to "
                    + "the Forge install (the one holding res/). Current dir: "
                    + new java.io.File(".").getAbsolutePath());
        }
        ForgeRuntime.ensureForge();
        if (!one.isEmpty()) {
            oneGame(one);
            return;
        }
        runGeneration();
    }

    /** One generation: draft, build, round robin, report. The whole of a one-shot run. */
    /**
     * --onegame=deck0;deck1;seed: play ONE game -- deck0 on the play -- with the pilot flags of a draft step
     * (-Daz.pilot; slot-held libraries), and nothing else: no draft, no build.
     * Decks are DraftPlay dumps (podP_seatS.deck.txt) or .dck files. For a straggler recorded with its seed and seats
     * (GameTimes), this is the whole reproducer. --onegamereps=N plays it N times (a game is a function of its seed).
     */
    static int ONE_GAME_REPS = 1;

    static void oneGame(String specs) throws Exception {
        for (String spec : specs.split(java.util.regex.Pattern.quote("|"))) {                // several games, in order, in ONE JVM
            oneGameSpec(spec);
        }
        System.out.println(CombatSolver.readout());
        System.out.print(CombatRollout.report());
        System.out.println(Failures.readout());
    }

    private static void oneGameSpec(String spec) throws Exception {
        final String[] p = spec.split(";");
        final Deck d0 = readDeck(p[0]);
        final Deck d1 = readDeck(p[1]);
        final long seed = Long.parseLong(p[2].trim());
        PILOT = DraftPilot.load();
        ExternalController.defaultDeciderFactory = ForgeAiDecider::new;
        final List<String> s0 = GameSession.canonicalSlots(d0);
        final List<String> s1 = GameSession.canonicalSlots(d1);
        for (int r = 0; r < ONE_GAME_REPS; r++) {
            final long t = System.nanoTime();
            final GameSession s = PILOT == null
                    ? GameSession.create("onegame", d0, d1, new boolean[]{true, true}, seed, s0, s1)
                    : PILOT.start("onegame", d0, d1, new boolean[]{false, false}, seed, s0, s1);
            final boolean over = s.awaitGameOver(GAME_TIMEOUT_MS);
            if (!over) {
                s.abandon();
            }
            System.out.printf("ONEGAME %s vs %s seed %d rep %d: %.1f s, %s%n", d0.getName(), d1.getName(), seed, r,
                    (System.nanoTime() - t) / 1e9, s.resultSummary());
        }
    }

    private static Deck readDeck(String path) throws java.io.IOException {
        final java.io.File f = new java.io.File(path.trim());
        if (f.getName().endsWith(".dck")) {
            return forge.deck.io.DeckSerializer.fromFile(f);
        }
        // The deck's NAME seeds its shuffle (GameSession.seedForDeck), so it must be the one the game used:
        // the dump's "# name net-seat-3" line, not the file name.
        Deck d = new Deck(f.getName());
        for (String line : java.nio.file.Files.readAllLines(f.toPath())) {
            if (line.startsWith("# POOL")) {
                break;
            }
            if (line.startsWith("# name ")) {
                final Deck named = new Deck(line.substring("# name ".length()).trim());
                named.getMain().addAll(d.getMain());
                d = named;
                continue;
            }
            final java.util.regex.Matcher m = java.util.regex.Pattern.compile("^(\\d+)\\s+(.+?)\\s*(\\|.*)?$")
                    .matcher(line.trim());
            if (line.startsWith("#") || !m.matches()) {
                continue;
            }
            // The draft pool's printing (-Daz.set, default M10), as the drafted deck held it; basics as NetBuilder
            // adds them (getUniqueByName). The printing reaches the deal through the pool's iteration order.
            final String nm = m.group(2);
            forge.item.PaperCard pc = java.util.Set.of("Plains", "Island", "Swamp", "Mountain", "Forest").contains(nm)
                    ? null : forge.model.FModel.getMagicDb().getCommonCards().getCard(nm, Job.str("set", "M10"));
            if (pc == null) {
                pc = forge.model.FModel.getMagicDb().getCommonCards().getUniqueByName(nm);
            }
            d.getMain().add(pc, Integer.parseInt(m.group(1)));
        }
        return d;
    }

    static void runGeneration() throws Exception {
        final int pods = Job.i("pods", 4);
        final int gpp = Job.i("gpp", 4);
        final String block = Job.str("block", "Core Set 2019");
        final long seed = Job.l("seed", 12345L);

        // *** THE DECIDER IS THE ARM UNDER TEST. ***
        // With no the stack's drafter.bin this runs the uniform-random drafter, which is the CONTROL: a pod
        // of eight identical random policies has a win-share spread that is pure deal luck, and it
        // is what the net's spread has to beat to mean anything.
        // *** MIXED PODS: WHICH SEATS ARE THE AGENT. ***
        // The two evaluations that matter are asymmetric and neither is a round robin between
        // equals: ONE agent against seven Forge bots asks "can it out-draft the field", and SEVEN
        // agents against one Forge bot asks "can the field be exploited by a known-good drafter".
        // A seat not listed here falls through to Forge's own CardRanker for its picks and to
        // LimitedDeckBuilder for its deck -- the stock bot, unchanged.
        //
        // Default: every seat. Self-play needs all eight to be the same policy, or the pod's win
        // share is not zero-sum over a common policy and the transform has nothing to be zero-sum
        // over.
        // "none": NO agent seat -- eight stock Forge bots (CardRanker picks, LimitedDeckBuilder decks), the
        // pure-Forge pods a Forge-vs-Forge Limited corpus draws its decks from (gameplay Phase 2a).
        final String agentSpec = Job.str("agentseats", "");
        final boolean noAgents = "none".equalsIgnoreCase(agentSpec.trim());
        final boolean[] agentSeats = new boolean[SEATS];
        java.util.Arrays.fill(agentSeats, agentSpec.isEmpty());
        if (!agentSpec.isEmpty() && !noAgents) {
            for (String tok : agentSpec.split(",")) {
                final int k = Integer.parseInt(tok.trim());
                if (k < 0 || k >= SEATS) {
                    throw new IllegalArgumentException("agent seat " + k + " is not in 0.." + (SEATS - 1));
                }
                agentSeats[k] = true;
            }
        }
        int nAgent = 0;
        for (boolean b2 : agentSeats) {
            if (b2) {
                nAgent++;
            }
        }
        // *** A MIXED POD PLAYS ONLY AGENT-vs-FORGE PAIRINGS. ***
        // In a 1v7 pod 21 of the 28 pairings are Forge vs Forge, and the 7v1 arm likewise plays 21
        // agent-vs-agent pairings. Those games average 0.5 by construction and say nothing about the agent
        // against Forge -- they were three quarters of every eval's games. Playing only the cross pairings
        // gives the same answer (a seat's share is then its head-to-head rate against the other type) at a
        // quarter of the cost. The game SEED is unchanged: the kept games are the same games. The pools and
        // decks are untouched -- only scheduling.
        final boolean crossOnly = nAgent != SEATS && nAgent != 0;
        final int pairsPerPod = crossOnly ? nAgent * (SEATS - nAgent) : SEATS * (SEATS - 1) / 2;

        // *** SEVERAL SETS IN ONE GENERATION: -Daz.sets=M10,M11,... -Daz.blocks="Magic 2010,Magic 2011,..." ***
        // Pod i plays set i % n. Drafting is per pod anyway, so the sets draft side by side and every pod's
        // games go into the ONE shared queue below -- one pile of games, one straggler tail, one leak
        // probe. Each set gets its OWN corpus pair, in <corpus>/<SET>/, because a corpus is read against
        // one universe (its size, its land slots); the trainer takes them all and makes ONE step, so the
        // update is a compromise across formats rather than a pull toward whichever set came last.
        // Without -Daz.sets nothing changes: one set, corpora written where -Daz.*corpus points.
        final String setsSpec = Job.str("sets", "").trim();
        final boolean multiSet = !setsSpec.isEmpty();
        final String[] sets = multiSet ? setsSpec.split("\\s*,\\s*")
                : new String[]{Job.str("set", "")};
        final String[] blocks = multiSet ? Job.str("blocks", "").split("\\s*,\\s*")
                : new String[]{block};
        if (blocks.length != sets.length) {
            throw new IllegalArgumentException("-Daz.sets names " + sets.length + " sets but -Daz.blocks "
                    + blocks.length + " blocks; they pair up by position");
        }
        final int nSets = sets.length;
        if (multiSet) {
            System.out.printf("  MULTI-SET generation: %s (pod i plays set i %% %d)%n",
                    java.util.Arrays.toString(sets), nSets);
        }

        System.out.println("  " + Stack.describe());
        final String netPath = Stack.on() ? Stack.need(Stack.DRAFTER) : "";
        final float temp = Float.parseFloat(Job.str("drafttemp", "1.0"));
        DraftNet net = null;
        DraftUniverse universe = null;
        final DraftUniverse[] universes = new DraftUniverse[nSets];
        if (!netPath.isEmpty()) {
            final String setCode = sets[0];
            if (setCode.isEmpty()) {
                throw new IllegalStateException("-Daz.stack needs -Daz.set=<CODE> naming the "
                        + "universe. Guessing it from the block name would pair a net with the "
                        + "wrong card table, which embeds different cards and never says so.");
            }
            final CardMatrix matrix = CardMatrix.load(java.nio.file.Paths.get(Stack.need(Stack.DRAFT_MATRIX)));
            final java.util.Map<String, DraftUniverse> allU = DraftUniverse.loadAll(java.nio.file.Paths.get(
                    Stack.need(Stack.DRAFT_UNIVERSE)), matrix);
            for (int k = 0; k < nSets; k++) {
                universes[k] = allU.get(sets[k]);
                if (universes[k] == null) {
                    throw new IllegalStateException("no universe for set " + sets[k]);
                }
            }
            universe = universes[0];
            final DraftNetLoader draftBlob = DraftNetLoader.read(netPath);
            final double parity = DraftNetParity.checkAtLoad(netPath, draftBlob);
            net = draftBlob.build();
            System.out.printf("  drafter: net %s, set %s (U=%d+%d basics, static_dim=%d), "
                    + "temperature %.2f, pick head %s; parity at load: %d cases, worst relative %.2e%n", netPath,
                    setCode, universe.size(), universe.nBasics, universe.staticDim, temp,
                    net.hasPickHead() ? "on" : "off", draftBlob.cases.size(), parity);
        } else {
            System.out.println("  drafter: UNIFORM RANDOM (the control arm)");
        }

        System.out.printf("DraftPlay: %d pods, %d games per pairing, block \"%s\", seed %d%n",
                pods, gpp, block, seed);
        System.out.printf("  %d pairings/pod x %d games = %d games/pod, %d total%s%n",
                pairsPerPod, gpp, pairsPerPod * gpp, pods * pairsPerPod * gpp,
                crossOnly ? " (agent-vs-Forge pairings only)" : "");

        // *** THE CORPUS IS ONLY OPENED FOR A NET DRAFTER. ***
        // A random drafter's picks have a well-defined mu (1/pack_size) and would train something,
        // but not the policy that produced them -- R-NaD's mu must be the LEARNING policy's own
        // behaviour probability. Recording the control arm would produce a corpus that looks valid
        // and is undefined for v-trace.
        // *** THE BUILDER IS A SECOND LEARNED NET, OPT-IN. ***
        // Without a stack the pod uses Forge's LimitedDeckBuilder, which is the CONTROL:
        // it fixes land count and colours competently, so a learned builder has to beat a real
        // baseline rather than an empty one. With it, the pod carries two policies under ONE
        // reward and a bad pick cannot be told from a bad build -- which is the cost of learning
        // both, and the reason the control arm is worth keeping runnable.
        final String builderPath = Stack.on() ? Stack.need(Stack.BUILDER_SPELL) : "";
        BuilderNet builderNet = null;
        BuilderNet landNetB = null;
        float landLogSigma = Float.NaN;
        float landOffset = 0f;
        if (!builderPath.isEmpty()) {
            if (net == null) {
                throw new IllegalStateException("a stack's builder needs its drafter: a learned "
                        + "builder on top of random pools measures the pools, not the builder.");
            }
            final BuilderNetLoader spellBlob = BuilderNetLoader.read(builderPath);
            builderNet = spellBlob.build();
            System.out.printf("  builder: net %s (learned, temperature %.2f), parity at load worst %.3e%n", builderPath,
                    temp, BuilderNetParity.checkAtLoad(builderPath, spellBlob));
            final String landPath = Stack.need(Stack.BUILDER_LAND);
            if (!landPath.isEmpty()) {
                final BuilderNetLoader ll = BuilderNetLoader.read(landPath);
                landLogSigma = ll.landLogSigma();
                landOffset = ll.landOffset();
                landNetB = ll.build();
                System.out.printf("  builder: FACTORED -- land count %s (sigma %.3f, offset %+.3f), spells %s, lands by "
                        + "the limited mana solve (%s); parity at load worst %.3e land%n", landPath,
                        Math.exp(landLogSigma), landOffset, builderPath, NetBuilder.LIMITED_MANA_SOLVE,
                        BuilderNetParity.checkAtLoad(landPath, ll));
                System.out.println("  builder: land count " + (NetBuilder.FIXED_LANDS > 0
                        ? "FIXED at " + NetBuilder.FIXED_LANDS + " (the stack's buildfixedlands)" : "from the land net, counts below "
                        + "probability " + NetBuilder.LAND_FLOOR + " never drawn"));
                System.out.printf("  builder: spell net queried %s; pick heads land %s, spell %s%n",
                        NetBuilder.SPELL_REQUERY ? "before EVERY spell step (the stack's buildspellrequery)"
                                : "once, at the empty prefix",
                        landNetB.hasPickHead() ? "on" : "off", builderNet.hasPickHead() ? "on" : "off");
            }
            if (DraftRollout.BOARD && (landNetB == null || !builderNet.hasSideboard())) {
                throw new IllegalStateException("-Daz.rolloutboard needs the factored builder and a spell net with its "
                        + "sideboard head");
            }
            if (DraftRollout.BOARD && builderNet.hasSbWwd()) {
                NetBuilder.SB_WWD_TABLE = NetBuilder.loadSbWwd(builderPath);
                System.out.println("  builder: sideboard head reads per-card win-when-drawn z for "
                        + NetBuilder.SB_WWD_TABLE.keySet() + " (" + builderPath + ".wwd.tsv)");
            }
            // The honest-view switches, resolved: the same line SelfPlay prints, which pilot_config reads.
            System.out.printf("OPP VIEW: %s%n", OppEstimate.ON ? "estimate" : "oracle");
            System.out.println("  rollout: best-of-3 sideboarding " + (DraftRollout.BOARD ? "ON" : "off")
                    + " (-Daz.rolloutboard)");
        } else {
            System.out.println("  builder: Forge LimitedDeckBuilder (the control arm)");
        }

        final String corpusDir = Job.str("draftcorpus", "");
        DraftCorpus corpus = null;
        final DraftCorpus[] corpora = new DraftCorpus[nSets];
        final BuildCorpus[] buildCorpora = new BuildCorpus[nSets];
        if (!corpusDir.isEmpty()) {
            if (net == null) {
                throw new IllegalStateException("-Daz.draftcorpus needs the stack's drafter.bin. v-trace's "
                        + "importance ratio is pi/mu where mu is the LEARNING policy's own "
                        + "probability; a random drafter has no such distribution, so its rows are "
                        + "undefined for the update rather than merely off-policy.");
            }
            for (int k = 0; k < nSets; k++) {
                corpora[k] = new DraftCorpus(multiSet ? java.nio.file.Paths.get(corpusDir, sets[k])
                        : java.nio.file.Paths.get(corpusDir), universes[k], sets[k], SEATS, gpp);
            }
            corpus = corpora[0];
            System.out.println("  draft corpus: " + corpusDir + (multiSet ? "/<SET>" : ""));
        }
        // The two nets get SEPARATE corpora: different action spaces, different updates, and a row
        // that reached the wrong net's update would train and produce a number.
        final String buildCorpusDir = Job.str("buildcorpus", "");
        BuildCorpus buildCorpus = null;
        if (!buildCorpusDir.isEmpty()) {
            if (builderNet == null) {
                throw new IllegalStateException("-Daz.buildcorpus needs the stack's builder_spell.bin. Forge's "
                        + "builder has no action distribution, so mu would be undefined -- not "
                        + "merely off-policy.");
            }
            for (int k = 0; k < nSets; k++) {
                final java.nio.file.Path bdir = multiSet ? java.nio.file.Paths.get(buildCorpusDir, sets[k])
                        : java.nio.file.Paths.get(buildCorpusDir);
                buildCorpora[k] = landNetB == null
                        ? new BuildCorpus(bdir, universes[k], sets[k], SEATS, temp)
                        : new BuildCorpus(bdir, universes[k], sets[k], SEATS, temp,
                                NetBuilder.landSlots(universes[k]), landLogSigma, landOffset,
                                new BuildCorpus.LandSpec(landNetB.hasLandHead(), landNetB.landHeadMin(),
                                        builderNet.hasLand()));
            }
            buildCorpus = buildCorpora[0];
            System.out.println("  build corpus: " + buildCorpusDir + (multiSet ? "/<SET>" : ""));
        }

        if (nAgent != SEATS) {
            System.out.printf("  MIXED POD: %d agent seat(s) %s, %d Forge bot(s)%n",
                    nAgent, java.util.Arrays.toString(agentSeats), SEATS - nAgent);
        }
        final List<double[]> allShares = new ArrayList<>();
        final List<Pod> podList = new ArrayList<>();
        final int threads = Math.max(1, Job.i("threads", 1));
        int unfinishedTotal = 0;
        int gamesTotal = 0;
        final long t0 = System.nanoTime();

        // *** WARM THE FORMAT CONTEXT ON ONE THREAD, BEFORE ANY POD EXISTS. ***
        // DraftUniverse.formatContext is a lazily-filled cache field guarded by nothing. Racing
        // pods would each see formatCtxNet != net, each pool the whole format, and each publish its
        // own array -- a benign-looking race that can hand a seat a half-published context and so
        // silently change what the net was asked. Warming it here makes every later call a read.
        if (net != null) {
            for (final DraftUniverse uk : universes) {      // one format context per set
                uk.formatContext(net, net.scratch(NetDrafter.MAX_POOL, uk.size(),
                        NetDrafter.MAX_PACK, uk.size(), NetDrafter.MAX_POOL));
            }
        }

        // *** PODS ARE PREPARED IN PARALLEL -- DRAFTING IS N INDEPENDENT FORGE DRAFTS. ***
        // This loop was serial while the games below were pooled, so a generation spent minutes on
        // ONE core with the other N-1 threads idle before the first game was even queued. At 8 pods
        // that was the largest single cost in a generation, and it was invisible because nothing
        // printed until the last pod had been built.
        //
        // Pods share only read-only state: the two nets' weights, the universe, and Forge's card
        // database (in-process threading scales near-linearly precisely because that database
        // is shared rather than copied). Each pod gets its OWN NetDrafter, NetBuilder and Scratch,
        // so no mutable buffer is shared. Both corpus writers buffer per (pod, seat) and are
        // flushed by endPod in POD ORDER after the games, so row order -- which v-trace depends on
        // -- does not depend on which pod finishes first.
        // net/universe/builderNet are assigned across several branches above, so they are not
        // effectively final and a lambda cannot close over them. Alias, do not restructure.
        final DraftNet netF = net;
        final DraftUniverse universeF = universe;
        final BuilderNet builderNetF = builderNet;
        final BuilderNet landNetF = landNetB;
        final float landLogSigmaF = landLogSigma;
        final float landOffsetF = landOffset;
        final Pod[] prepared = new Pod[pods];
        final String[] podLines = new String[pods];
        final int prepThreads = Math.max(1, Math.min(threads, pods));
        final DraftCorpus[] corporaF = corpora;
        final BuildCorpus[] buildCorporaF = buildCorpora;
        final DraftUniverse[] universesF = universes;
        if (!LOAD_DECKS.isEmpty()) {
            loadSavedPods(LOAD_DECKS, pods, seed, nSets, prepared, podLines);
        } else {
            final java.util.concurrent.ExecutorService prep =
                    java.util.concurrent.Executors.newFixedThreadPool(prepThreads);
            try {
                final java.util.List<java.util.concurrent.Future<?>> pfs = new ArrayList<>();
                for (int ii = 0; ii < pods; ii++) {
                    final int i = ii;
                    pfs.add(prep.submit(() -> {
                        final Pod pod = new Pod();
                        final int k = i % nSets;                   // this pod's set
                        final NetDrafter nd = netF == null ? null
                                : new NetDrafter(netF, universesF[k], SEATS, temp, seed + i * 7919L,
                                        corporaF[k], i);
                        if (nd != null) {
                            nd.setAgentSeats(agentSeats);
                        }
                        final DraftDecide.Decider decider = nd == null
                                ? new RandomDecider(seed + i * 7919L) : nd;
                        pod.setIndex = k;
                        if (nd != null && DraftRollout.ENABLED) {
                            nd.trace = (s3, pix, cand, lg, pn, sl) -> pod.picks.add(
                                    new DraftRollout.Pick(s3, pix, cand, lg, pn, sl));
                        }
                        pod.pools.addAll(LOAD_POOLS.isEmpty() ? draftPod(blocks[k], decider, seed + i * 7919L)
                                : loadPools(LOAD_POOLS, i, sets[k]));
                        // *** POOL SIZES BEFORE BUILDING. *** LimitedDeckBuilder throws "Add Lands to
                        // empty deck list!" on an empty pool, and the recorded instance of that was
                        // seat 0 -- whose pool DraftSession says is not read back from Forge. Record
                        // the shape so an empty seat is identified rather than inferred from a trace.
                        final StringBuilder ps = new StringBuilder();
                        for (List<PaperCard> pl : pod.pools) {
                            ps.append(pl.size()).append(' ');
                        }
                        if (builderNetF == null) {
                            pod.decks.addAll(buildDecks(pod.pools));
                        } else {
                            // A Forge SEAT gets a Forge BUILD. Handing the net's builder a bot's pool
                            // would measure a hybrid nobody is proposing to ship, and would make "the
                            // agent won" unattributable between the two nets.
                            final NetBuilder nb = new NetBuilder(builderNetF, landNetF,
                                    landLogSigmaF, landOffsetF, universesF[k], temp, seed + i * 15485863L,
                                    buildCorporaF[k], i);
                            pod.builder = nb;
                            for (int s2 = 0; s2 < pod.pools.size(); s2++) {
                                pod.decks.add(agentSeats[s2] ? nb.build(s2, pod.pools.get(s2))
                                        : new LimitedDeckBuilder(new ArrayList<>(pod.pools.get(s2)),
                                                majorityColors(pod.pools.get(s2))).buildDeck());
                            }
                        }
                        // *** READ THE DECKS BEFORE READING THE WIN SHARES. ***
                        // A limited deck is ~40 cards with ~17 lands. A builder that silently produced
                        // 4-land decks would still play games and still report win shares, and the
                        // shares would be measuring the builder's failure rather than the drafter's
                        // picks -- the repo's standing rule about reading the health metric first.
                        final StringBuilder ds = new StringBuilder();
                        for (Deck dk : pod.decks) {
                            final CardPool main = dk.getMain();
                            int lands = 0;
                            for (java.util.Map.Entry<PaperCard, Integer> e : main) {
                                if (e.getKey().getRules().getType().isLand()) {
                                    lands += e.getValue();
                                }
                            }
                            ds.append(main.countAll()).append('/').append(lands).append(' ');
                        }
                        // Buffered, not printed: eight pods finishing at once would interleave their
                        // lines mid-format. Printed in pod order below.
                        podLines[i] = String.format("pod %2d pools: %s%n", i, ps)
                                + String.format("pod %2d decks (cards/lands): %s%n", i, ds);
                        prepared[i] = pod;
                        return null;
                    }));
                }
                for (java.util.concurrent.Future<?> f : pfs) {
                    f.get();
                }
            } finally {
                prep.shutdown();
            }
        }
        for (int i = 0; i < pods; i++) {
            System.out.print(podLines[i]);
            podList.add(prepared[i]);
        }
        if (!DUMP_DIR.isEmpty()) {
            dumpPods(podList, seed);
        }
        final double prepSec = (System.nanoTime() - t0) / 1e9;
        if (NetBuilder.SHAPE > 0) {
            System.out.printf("BUILD SHAPE %d: %d decks, %d rebuilt to the shape, %d short pools filled with one splash "
                            + "colour, %d short even so (the decode's deck kept); "
                            + "colour-dependent cards (the stack's build_colour_terms.tsv): %d with a needed colour, %d without%n",
                    NetBuilder.SHAPE, NetBuilder.SHAPE_DECKS.get(), NetBuilder.SHAPE_CHANGED.get(),
                    NetBuilder.SHAPE_SPLASH.get(), NetBuilder.SHAPE_SHORT.get(), NetBuilder.PAIR_IN.get(),
                    NetBuilder.PAIR_OUT.get());
            System.out.printf("BUILD PAIR VALUES: %s; %d decks changed by pair swaps, %d swaps%n",
                    NetBuilder.PAIR_VALUES.isEmpty() ? "off (no pair_values.tsv in the stack)" : NetBuilder.PAIR_VALUES,
                    NetBuilder.PAIR_DECKS.get(), NetBuilder.PAIR_SWAPS.get());
            System.out.printf("BUILD JOINT SEARCH: %s; %d decks searched, %d spell swaps, %d land swaps%n",
                    NetBuilder.jointOn() ? NetBuilder.JOINT_WEIGHTS + " + " + NetBuilder.CAST_VALUE
                            : "off (no joint_weights.tsv / cast_value.tsv in the stack)",
                    NetBuilder.JOINT_DECKS.get(), NetBuilder.JOINT_SPELL_SWAPS.get(), NetBuilder.JOINT_LAND_SWAPS.get());
        }
        System.out.printf("DRAFT SYNERGY: %d picks gave their candidates the synergy input (%s)%n", NetDrafter.SYN_PICKS.get(),
                Stack.file(Stack.PAIR_VALUES).isEmpty() ? "the stack has no pair tables" : "the stack's pair tables");
        System.out.printf("DRAFT CASTABILITY: %d picks gave their candidates the curve inputs (%s)%n",
                NetDrafter.CAST_PICKS.get(), Stack.file(Stack.DRAFT_CASTABILITY).isEmpty()
                        ? "the stack has no draft_castability.tsv" : Stack.file(Stack.DRAFT_CASTABILITY));
        System.out.printf("DRAFT PLAY RATE: %d picks gave their candidates the play input (%s)%n",
                NetDrafter.PLAY_PICKS.get(), Stack.file(Stack.PLAY_ONCOLOUR).isEmpty()
                        ? "the stack has no play tables" : Stack.file(Stack.PLAY_ONCOLOUR));
        System.out.printf("DRAFT LATENESS: %d picks gave their candidates the lateness input, %d their passed cards the "
                        + "seen-timing input (%s)%n", NetDrafter.LATE_PICKS.get(), NetDrafter.SEEN_TIMING_PICKS.get(),
                Stack.file(Stack.DRAFT_POSITION).isEmpty() ? "the stack has no " + Stack.DRAFT_POSITION
                        : Stack.file(Stack.DRAFT_POSITION));
        if (NetBuilder.LMS_VALUED.get() + NetBuilder.LMS_MANA_SPENT.get() > 0) {
            System.out.printf("LIMITED MANA SOLVE: %d decks by the stack's values, %d by mana spent (no spell valued); "
                            + "unvalued utility land in the pool: %d played for a basic, %d held out, %d with no basic to give up%n",
                    NetBuilder.LMS_VALUED.get(), NetBuilder.LMS_MANA_SPENT.get(), NetBuilder.LMS_UTILITY_FORCED.get(),
                    NetBuilder.LMS_UTILITY_HELD_OUT.get(), NetBuilder.LMS_UTILITY_NO_BASIC.get());
        }
        if (!NetBuilder.FORCE.isEmpty()) {
            System.out.printf("BUILD FORCE %s: %d decks given it, %d held it already, %d pools holding it built in "
                            + "colours that cannot cast it (or no spell could make room), %d pools without it; a shape-short "
                            + "deck is forced in its own main colours%n", NetBuilder.FORCE, NetBuilder.FORCE_IN.get(),
                    NetBuilder.FORCE_HELD.get(), NetBuilder.FORCE_OFF.get(), NetBuilder.FORCE_NOT_IN_POOL.get());
        }
        System.out.printf("draft+build: %d pods on %d threads in %.1f s (%.2f s/pod)%n",
                pods, prepThreads, prepSec, prepSec / Math.max(1, pods));
        if (gpp == 0 && !DUMP_DIR.isEmpty()) {
            writeGoldfish(podList, agentSeats, prepThreads);
        }
        if (gpp == 0 && !EXTRA_SHAPES.isEmpty() && !DUMP_DIR.isEmpty()) {
            // -Daz.buildshapes=2,3 (build only): the same drafted pools rebuilt with each other forced shape, dumped
            // beside the main dump: <dumpdir>/../../shape<k>/<dumpdir's name>. The decode at T0 is deterministic, so
            // each is the deck a separate -Daz.buildshape=k run would build from these pools.
            final java.nio.file.Path main = java.nio.file.Paths.get(DUMP_DIR).toAbsolutePath();
            for (String spec : EXTRA_SHAPES.split(",")) {
                final int k = Integer.parseInt(spec.trim());
                final long t1 = System.nanoTime();
                // pods in parallel, as the main build ran them (each pod has its own builder)
                final java.util.concurrent.ExecutorService ex = java.util.concurrent.Executors.newFixedThreadPool(prepThreads);
                try {
                    final List<java.util.concurrent.Future<?>> fs = new ArrayList<>();
                    for (Pod pod : podList) {
                        if (pod.builder == null) {
                            continue;
                        }
                        fs.add(ex.submit(() -> {
                            pod.builder.shape = k;
                            for (int s2 = 0; s2 < pod.decks.size(); s2++) {
                                if (agentSeats[s2]) {
                                    pod.decks.set(s2, pod.builder.build(s2, pod.pools.get(s2)));
                                }
                            }
                            return null;
                        }));
                    }
                    for (java.util.concurrent.Future<?> f : fs) {
                        f.get();
                    }
                } finally {
                    ex.shutdown();
                }
                dumpDirOverride = main.getParent().getParent().resolve("shape" + k).resolve(main.getFileName());
                dumpPods(podList, seed);
                writeGoldfish(podList, agentSeats, prepThreads);
                dumpDirOverride = null;
                System.out.printf("BUILD SHAPE %d (extra): rebuilt and dumped in %.1f s%n", k,
                        (System.nanoTime() - t1) / 1e9);
            }
        }
        if (gpp == 0) {
            // -Daz.gpp=0: BUILD ONLY. The pools and decks are dumped above; the pilot is never loaded and no game runs.
            System.out.println("BUILD ONLY (-Daz.gpp=0): decks dumped, no pilot loaded, no game played");
            System.out.flush();
            System.exit(0);
        }

        // *** ONE GAME QUEUE FOR THE WHOLE GENERATION, NOT ONE PER POD. ***
        // Games are pulled dynamically from a shared queue, so a slow game occupies exactly one
        // thread. But the JOIN used to be per pod: every pod waited for its own slowest game
        // before the next pod started drafting, so a single 180 s straggler idled the other
        // threads -- once per pod, four times a generation. Queuing every pod's games together
        // pays that tail ONCE, at the end, and lets pod N's stragglers overlap pod N+1's games.
        // Drafting and building stay serial and up front: they are ~5 s and ~60 s a pod against
        // minutes of games, and doing them first is what makes every game available to the queue.
        final long tGames = System.nanoTime();
        final java.lang.management.OperatingSystemMXBean osb =
                java.lang.management.ManagementFactory.getOperatingSystemMXBean();
        final long cpu0 = osb instanceof com.sun.management.OperatingSystemMXBean
                ? ((com.sun.management.OperatingSystemMXBean) osb).getProcessCpuTime() : -1L;
        PILOT = DraftPilot.load();
        // *** pilotseats: which seats our PILOT plays; the agent seats are still the ones that draft and build with our
        // nets and whose share is reported. *** agent (default): the agent seats, the full stack. forge: the Forge
        // seats -- our decks piloted by Forge's AI against Forge's decks piloted by ours. all: every seat -- both decks
        // piloted by ours. With no pilot loaded (the deck-only eval) Forge's AI plays every seat, whatever this says.
        final String pilotSpec = Job.str("pilotseats", "agent").trim();
        final boolean[] pilotSeats = new boolean[SEATS];
        for (int s2 = 0; s2 < SEATS; s2++) {
            switch (pilotSpec) {
                case "agent" -> pilotSeats[s2] = agentSeats[s2];
                case "forge" -> pilotSeats[s2] = !agentSeats[s2];
                case "all" -> pilotSeats[s2] = true;
                default -> throw new IllegalArgumentException("pilotseats must be agent, forge or all, got '" + pilotSpec + "'");
            }
        }
        if (!pilotSpec.equals("agent")) {
            System.out.println("PILOT SEATS: " + pilotSpec + " -- our pilot plays seats " + java.util.Arrays.toString(pilotSeats)
                    + "; the agent seats (our decks, the reported shares) are " + java.util.Arrays.toString(agentSeats));
        }
        PILOT_SEATS = pilotSeats;
        // *** ROLLOUTS RUN ONLY WHERE THEY MEAN SOMETHING: ALL-AGENT PODS, GREEDY BASE. *** Default ON (the user: test
        // the new machinery, revert it if it does nothing). A mixed pod is an EVAL (1v7 / 7v1) and keeps its round robin;
        // a sampled self-play run is the old outcome-gradient loop, and a deviation measured against a SAMPLED base is
        // not a counterfactual -- so it stops with the fix rather than quietly producing either.
        final boolean rollout = DraftRollout.ENABLED && nAgent == SEATS;
        // T > 0 IS FINE (2026-09-15): the drafter's sampling stream stays aligned through a forced pick (the sample is
        // drawn, then overridden) and the builder draws one stream PER SEAT, so a pod replays exactly and a deviation
        // changes only what it actually changes (common random numbers). The planted self-swap check proves it.
        if (rollout) {
            final DraftRollout.Ctx rc = new DraftRollout.Ctx();
            rc.draftNet = netF;
            rc.universes = universesF;
            rc.blocks = blocks;
            rc.spellNet = builderNetF;
            rc.landNet = landNetF;
            rc.landLogSigma = landLogSigmaF;
            rc.landOffset = landOffsetF;
            rc.seats = SEATS;
            rc.gpp = gpp;
            rc.seed = seed;
            rc.threads = threads;
            rc.temp = temp;
            DraftRollout.run(rc, podList);
        } else {
            runAllGames(podList, gpp, seed, threads, crossOnly ? agentSeats : null);
        }
        final long cpu1 = osb instanceof com.sun.management.OperatingSystemMXBean
                ? ((com.sun.management.OperatingSystemMXBean) osb).getProcessCpuTime() : -1L;
        // *** CPU PER TURN, NOT GAMES PER SECOND, FOR A/B. *** Pod preparation is not yet
        // reproducible, so every run plays different decks and games/s swings 6.3-9.0 on identical
        // code; other work on the box moves it further. Process CPU normalised by turns played is
        // insensitive to both, and is what a cheaper decision actually changes.
        System.out.printf("cpu: %.1f s process CPU over %d turns -> %.2f CPU-ms/turn%n",
                (cpu1 - cpu0) / 1e9, TURNS_TOTAL.get(), (cpu1 - cpu0) / 1e6 / Math.max(1, TURNS_TOTAL.get()));
        System.out.printf("AiCache: %d hits, %d misses (%.1f%% hit)%s%n",
                forge.ai.AiCache.AZ_HITS.get(),
                forge.ai.AiCache.AZ_MISSES.get(), 100.0 * forge.ai.AiCache.AZ_HITS.get()
                        / Math.max(1, forge.ai.AiCache.AZ_HITS.get() + forge.ai.AiCache.AZ_MISSES.get()),
                !AzFlags.on("aicacheaudit") ? ""
                        : String.format(" | audit: %d re-checked, %d STALE",
                        forge.ai.AiCache.AZ_AUDITED.get(), forge.ai.AiCache.AZ_STALE.get()));
        forge.ai.AiCache.AZ_BY_KEY.forEach((k, v) -> System.out.printf(
                "  AiCache[%s]: %d hits, %d misses, %.1f s computing misses (%.2f ms/miss)%n",
                k, v.get(0), v.get(1), v.get(2) / 1e9, v.get(2) / 1e6 / Math.max(1, v.get(1))));
        System.out.printf("boardmemo: %d hits, %d misses%s%n",
                forge.ai.ComputerUtil.AZ_BOARD_HITS.get(),
                forge.ai.ComputerUtil.AZ_BOARD_MISSES.get(),
                !AzFlags.on("boardmemoaudit") ? ""
                        : String.format(" | audit: %d re-checked, %d STALE",
                        forge.ai.ComputerUtil.AZ_BOARD_AUDITED.get(),
                        forge.ai.ComputerUtil.AZ_BOARD_STALE.get()));
        System.out.printf("ability lists: %d hits, %d misses, %d bypassed%s%n",
                LegalMoves.AZ_ABIL_HITS.get(),
                LegalMoves.AZ_ABIL_MISSES.get(), LegalMoves.AZ_ABIL_BYPASS.get(),
                !LegalMoves.AZ_ABILITY_AUDIT ? "" : String.format(
                        " | audit: %d re-checked, %d STALE, %d ORPHAN",
                        LegalMoves.AZ_ABIL_AUDITED.get(), LegalMoves.AZ_ABIL_STALE.get(),
                        LegalMoves.AZ_ABIL_ORPHAN.get()));
        System.out.printf("staticcache: %d hits, %d misses, %d STALE (counts need the audit)%n",
                forge.game.card.CardState.AZ_SC_HITS.get(),
                forge.game.card.CardState.AZ_SC_MISSES.get(), forge.game.card.CardState.AZ_SC_STALE.get());
        System.out.printf("boardmemo RNG: misses that drew %d (total %d draws); audited hits whose fresh "
                        + "recompute drew a DIFFERENT count %d%n",
                forge.ai.ComputerUtil.AZ_BOARD_MISS_DREW.get(), forge.ai.ComputerUtil.AZ_BOARD_DRAWS_TOTAL.get(),
                forge.ai.ComputerUtil.AZ_BOARD_DRAWS_DIFFER.get());
        System.out.println(PairMemo.report());
        // the pre-combat search's counters, its candidate-size histogram among them: a draft step's games use it too
        System.out.print(PreCombat.report());
        System.out.println(EnumScope.repTypeStats());
        System.out.printf("directforgeai: %d spell choices asked of Forge directly%n",
                ExternalController.DIRECT_CHOICES.get());
        System.out.printf("canRegenerate answered from memo: %d%n",
                forge.ai.ComputerUtil.AZ_REGEN_MEMO_LOOKUPS.get());
        if (AzFlags.on("manacacheaudit")) {
            System.out.printf("manacacheaudit: %d hits re-checked, %d STALE%n",
                    forge.ai.ComputerUtilMana.MANA_AUDIT_CHECKED.get(),
                    forge.ai.ComputerUtilMana.MANA_AUDIT_STALE.get());
        }
        if (EnumScope.AUDIT) {
            EnumScope.rollup("audit");
        }
        // the games played (Pod.games), not the schedule's count: under -Daz.bo3 the schedule counts matches
        final int nGames = podList.stream().mapToInt(p -> p.games).sum();
        final double gameSec = (System.nanoTime() - tGames) / 1e9;
        if (!DUMP_DIR.isEmpty()) {
            final java.util.List<String> rows = new ArrayList<>(GAME_ROWS);
            java.util.Collections.sort(rows);
            final StringBuilder tsv = new StringBuilder(
                    "pod\tseat_a\tseat_b\tg\tgame_index\tgame_seed\tresult\tseconds\ton_play_seat\twinner_seat\n");
            for (final String r : rows) {
                tsv.append(r).append('\n');
            }
            java.nio.file.Files.writeString(dumpDir().resolve("games.tsv"), tsv.toString());
            if (ExternalController.AZ_DECISION_LOG) {
                final StringBuilder dl = new StringBuilder("thread\tturn\tphase\tseat\tmyTurn\tkind"
                        + "\toutcome\tmicros\tepoch\tstack\thand\tmyBf\toppBf\tuntappedLands\n");
                synchronized (ExternalController.AZ_DECISION_ROWS) {
                    for (final String r : ExternalController.AZ_DECISION_ROWS) {
                        dl.append(r).append('\n');
                    }
                }
                java.nio.file.Files.writeString(dumpDir().resolve("decisions.tsv"), dl.toString());
            }
            System.out.println("  wrote " + rows.size() + " game rows to games.tsv");
        }
        System.out.printf("games: %d in %.1f s on %d threads -> %.2f games/s%n",
                nGames, gameSec, threads, nGames / Math.max(1e-9, gameSec));
        // every swallowed exception and fallback of this JVM, by site (Failures): read before any score
        System.out.println(Failures.readout());
        // *** A FIX WITH NO COUNTER IS INVISIBLE. *** Non-zero means the runaway priority guard
        // fired, i.e. a Forge AI was re-proposing an ability that changed nothing and would have
        // spun forever under the stock condition. Zero means no seat hit the cap in this run.
        System.out.printf("priority-cap hits: %d (cap=%d) | no-progress bails: %d (after %d "
                        + "idle iterations)%n",
                forge.game.phase.PhaseHandler.AZ_PRIORITY_CAPPED.get(),
                forge.game.phase.PhaseHandler.AZ_PRIORITY_CAP,
                forge.game.phase.PhaseHandler.AZ_NOPROGRESS_BAILS.get(),
                forge.game.phase.PhaseHandler.AZ_NOPROGRESS_CAP);
        System.out.printf("invalid attack declarations: %d | attackprune: pruned %d "
                        + "(same as Forge's fallback %d, different %d), still invalid %d%n",
                forge.game.phase.PhaseHandler.AZ_INVALID_ATTACKS.get(),
                ExternalController.AZ_ATTACK_PRUNED.get(),
                ExternalController.AZ_ATTACK_PRUNE_SAME.get(),
                ExternalController.AZ_ATTACK_PRUNE_DIFFERENT.get(),
                ExternalController.AZ_ATTACK_STILL_INVALID.get());

        for (int i = 0; i < podList.size(); i++) {
            final Pod pod = podList.get(i);
            final double[] sh = new double[SEATS];
            for (int s2 = 0; s2 < SEATS; s2++) {
                sh[s2] = pod.share(s2);
            }
            allShares.add(sh);
            if (corpora[i % nSets] != null) {
                corpora[i % nSets].endPod(i, sh);
            }
            if (buildCorpora[i % nSets] != null) {
                buildCorpora[i % nSets].endPod(i, sh);
            }
            final StringBuilder sb = new StringBuilder();
            for (int s2 = 0; s2 < SEATS; s2++) {
                sb.append(String.format("%5.3f ", sh[s2]));
            }
            if (BO3) {
                sb.append("| match ");
                for (int s2 = 0; s2 < SEATS; s2++) {
                    sb.append(String.format("%5.3f ", pod.matchShare(s2)));
                }
            }
            final int podGames = pod.games;
            System.out.printf("pod %2d: shares %s| sd %.4f | %d/%d unfinished (%.1f%%) | "
                    + "%.2f s/game%n", i, sb, sd(sh), pod.unfinished, podGames,
                    100.0 * pod.unfinished / Math.max(1, podGames),
                    pod.gameNanos / 1e9 / Math.max(1, podGames)
                            / Math.max(1, Job.i("threads", 1)));
            unfinishedTotal += pod.unfinished;
            gamesTotal += podGames;
        }

        // *** THE MEASUREMENT THIS HARNESS EXISTS FOR. ***
        // BETWEEN-seat spread is what a reward signal would be made of. WITHIN-seat error is what
        // measuring one seat with 7*gpp games costs. Their ratio decides whether draft R-NaD is
        // worth building at all -- below 1 the reward is mostly measurement noise.
        // *** THE HEALTH METRIC, BEFORE THE RESULT. ***
        // Every seat's share is a rate over DECIDED games. If a large fraction went undecided the
        // shares rest on a biased subset -- long grindy games are exactly the ones a weak deck
        // loses -- and the spread below is not measuring what it claims. Standing rule in this
        // repo: read the health metric first, every time.
        final double unfinishedPct = 100.0 * unfinishedTotal / Math.max(1, gamesTotal);
        System.out.printf("%nUNFINISHED: %d of %d games (%.1f%%) at a %d s cap; drawn games, scored half a win each and "
                        + "not unfinished: %d (time draws at %d s -Daz.drawsec among them)%n",
                unfinishedTotal, gamesTotal, unfinishedPct, GAME_TIMEOUT_MS / 1000, DRAWS.get(),
                SelfPlay.DRAW_MS / 1000);
        if (unfinishedPct > 10.0) {
            System.out.println("Above 10%: the win shares rest on a biased subset of games and the");
            System.out.println("spread below understates the truth. Raise the run file's gamecapsec before");
            System.out.println("reading anything else here.");
        }

        // *** A MIXED POD IS SCORED AGENT-VS-FIELD, NOT BY SPREAD. ***
        // The between-seat spread answers "do seats differ", which is the self-play question. Here
        // the seats are two known populations, so the quantity is the mean share of the agent
        // seats against the mean share of the Forge seats -- and with unequal group sizes the
        // SHARES are what compare, not the win counts.
        if (nAgent != SEATS && !allShares.isEmpty()) {
            double ag = 0.0;
            double fg = 0.0;
            int na = 0;
            int nf = 0;
            final java.util.List<Double> agentAll = new ArrayList<>();
            for (double[] sh : allShares) {
                for (int s2 = 0; s2 < SEATS; s2++) {
                    if (agentSeats[s2]) {
                        ag += sh[s2];
                        na++;
                        agentAll.add(sh[s2]);
                    } else {
                        fg += sh[s2];
                        nf++;
                    }
                }
            }
            final double am = ag / Math.max(1, na);
            final double fm = fg / Math.max(1, nf);
            double var = 0.0;
            for (double v : agentAll) {
                var += (v - am) * (v - am);
            }
            final double se = agentAll.size() > 1
                    ? Math.sqrt(var / (agentAll.size() - 1) / agentAll.size()) : Double.NaN;
            System.out.printf("%nAGENT seats  mean share %.4f  (n=%d, SE %.4f)%n", am, na, se);
            System.out.printf("FORGE seats  mean share %.4f  (n=%d)%n", fm, nf);
            if (BO3) {
                // MATCH shares, the same way: per pod, each seat's share of its decided matches, averaged by type.
                double mag = 0.0;
                double mfg = 0.0;
                final java.util.List<Double> mAll = new ArrayList<>();
                int undecided = 0;
                for (Pod pd : podList) {
                    undecided += pd.matchUndecided;
                    for (int s2 = 0; s2 < SEATS; s2++) {
                        if (agentSeats[s2]) {
                            mag += pd.matchShare(s2);
                            mAll.add(pd.matchShare(s2));
                        } else {
                            mfg += pd.matchShare(s2);
                        }
                    }
                }
                final double mam = mag / Math.max(1, na);
                final double mfm = mfg / Math.max(1, nf);
                double mvar = 0.0;
                for (double v : mAll) {
                    mvar += (v - mam) * (v - mam);
                }
                final double mse = mAll.size() > 1 ? Math.sqrt(mvar / (mAll.size() - 1) / mAll.size()) : Double.NaN;
                System.out.printf("AGENT seats  mean MATCH share %.4f  (n=%d, SE %.4f)%n", mam, na, mse);
                System.out.printf("FORGE seats  mean MATCH share %.4f  (n=%d)  %d matches undecided%n", mfm, nf,
                        undecided);
            }
            System.out.printf("DIFFERENCE   %+.4f   z %+.2f%n", am - fm, (am - fm) / se);
            System.out.println("A pod's shares are not independent -- the seats play EACH OTHER --");
            System.out.println("so this SE is across pods, and only pods are independent draws.");
        }

        double sdSum = 0.0;
        // The observed between-seat sd is the TRUE spread convolved with the error of measuring it:
        // E[sd_obs^2] = sd_true^2 + SE^2. Reporting sd_obs/SE conflates the two and moves with gpp
        // even when nothing about the drafter changed -- so it cannot answer "does pod win share
        // carry signal", which is a question about sd_true. Subtracting in the VARIANCE and
        // averaging squares (not squaring the average) is the whole of the arithmetic.
        double msSum = 0.0;
        for (double[] sh : allShares) {
            final double d = sd(sh);
            msSum += d * d;
        }
        final double meanSq = msSum / Math.max(1, allShares.size());
        final int gamesPerSeat = (SEATS - 1) * gpp;
        final double within = 0.5 / Math.sqrt(gamesPerSeat);
        final double trueSpread = Math.sqrt(Math.max(0.0, meanSq - within * within));
        System.out.printf("%nOBSERVED between-seat win-share sd (rms over pods): %.4f%n",
                Math.sqrt(meanSq));
        System.out.printf("MEASUREMENT error at %d games/seat:              %.4f%n",
                gamesPerSeat, within);
        System.out.printf("TRUE between-seat spread (variance-subtracted):   %.4f%n", trueSpread);
        System.out.println();
        if (trueSpread < 0.02) {
            System.out.println("The true spread is ~0: at this games-per-pairing the pod's win");
            System.out.println("shares are measurement noise, and a reward built on them is noise.");
        } else {
            System.out.printf("The reward carries a real %.3f win-share spread. Precision costs%n"
                    + "gpp LINEARLY and buys sqrt(gpp):%n", trueSpread);
            for (int g : new int[]{2, 4, 8, 16}) {
                final double se = 0.5 / Math.sqrt((SEATS - 1) * g);
                System.out.printf("   gpp=%-2d  SE %.4f  spread/SE %.2f  cost x%d%n",
                        g, se, trueSpread / se, g / 2);
            }
        }
        for (int k = 0; k < nSets; k++) {
            if (corpora[k] != null) {
                corpora[k].report();
                corpora[k].close();
            }
            if (buildCorpora[k] != null) {
                buildCorpora[k].report();
                buildCorpora[k].close();
            }
        }
        System.out.printf("%ntotal %.1f s%n", (System.nanoTime() - t0) / 1e9);
    }

    /** A repo-relative path, resolved from the Forge cwd this harness runs in. */
    private static String repoFile(String rel) {
        final String repo = Job.str("repo", "");
        if (!repo.isEmpty()) {
            return java.nio.file.Paths.get(repo, rel).toString();
        }
        // The harness runs with cwd = the Forge install, so a bare relative path would not resolve.
        // Refuse rather than reading a file that happens to exist beside Forge.
        throw new IllegalStateException("-Daz.repo=<repo root> is required to locate " + rel
                + " (cwd is the Forge install, not the repo).");
    }

    private static double sd(double[] x) {
        double m = 0.0;
        for (double v : x) {
            m += v;
        }
        m /= x.length;
        double s = 0.0;
        for (double v : x) {
            s += (v - m) * (v - m);
        }
        return Math.sqrt(s / x.length);
    }

    /** Phase 3a: our pilot for this generation's games (null = Forge's AI on every seat), and which seats are agents. */
    static volatile DraftPilot PILOT;
    /** Which seats our pilot plays this generation (pilotseats; by default the agent seats). */
    static volatile boolean[] PILOT_SEATS;



    static final class Pod {
        final List<List<PaperCard>> pools = new ArrayList<>();
        final List<Deck> decks = new ArrayList<>();
        /** DraftRollout: every net pick of the base draft (the trace), the base builder, the pod's set. */
        final List<DraftRollout.Pick> picks = java.util.Collections.synchronizedList(new ArrayList<>());
        NetBuilder builder;
        int setIndex;
        /** Games won per seat, a drawn game half a win to each of its seats (SelfPlay.scoreFor's 0 on the -1..1 scale). */
        final double[] wins = new double[SEATS];
        final int[] played = new int[SEATS];
        /** Best-of-3 (-Daz.bo3): matches won and decided, per seat; matches that ended level are not decided. */
        final int[] matchWins = new int[SEATS];
        final int[] matchPlayed = new int[SEATS];
        int matchUndecided;

        /** A seat's MATCH share over its decided matches (0.5 with none). */
        double matchShare(int s) {
            return matchPlayed[s] == 0 ? 0.5 : (double) matchWins[s] / matchPlayed[s];
        }
        /** Games that hit the wall-clock cap or ended without a winner. See {@link #share}. */
        int unfinished;
        /**
         * Games played, decided or not: the denominator of {@link #unfinished} and of the seconds per game. Counted, not
         * computed from the schedule: under -Daz.bo3 the schedule lists matches, each two or three games.
         */
        int games;
        long gameNanos;

        /**
         * *** DECIDED GAMES ONLY IN THE DENOMINATOR. ***
         * `played` counted every game including the ones that timed out, and an unfinished game
         * incremented BOTH seats without giving either a win -- so it scored as a loss for both.
         * That deflates every share and, worse, SHRINKS the between-seat spread, which is the one
         * quantity this harness exists to measure. An undecided game is not evidence about either
         * pilot; it is dropped, and counted separately so the drop is visible.
         */
        double share(int s) {
            return played[s] == 0 ? 0.5 : wins[s] / played[s];
        }
    }

    /** Uniform over the pack. The cold-start policy, and the control arm for everything later. */
    static final class RandomDecider implements DraftDecide.Decider {
        private final Random rng;

        RandomDecider(long seed) {
            this.rng = new Random(seed);
        }

        @Override
        public PaperCard choose(int seat, List<PaperCard> pack, List<PaperCard> pool) {
            return pack.isEmpty() ? null : pack.get(rng.nextInt(pack.size()));
        }
    }

    /**
     * One 8-seat draft, every seat answered by {@code decider}.
     *
     * <p>Seat 0 is Forge's "human" seat and is driven by this loop; seats 1-7 answer inside the
     * patched {@code LimitedPlayerAI.chooseCard}, which routes to the same decider. Both paths must
     * reach the same policy or the pod is not self-play -- that is why the Decider interface takes
     * flat lists, since one side has a DraftPack and the other a CardPool.
     */
    static List<List<PaperCard>> draftPod(String blockName, DraftDecide.Decider decider) {
        return draftPod(blockName, decider, null);
    }

    /**
     * *** A SEEDED DRAFT OPENS THE SAME PACKS EVERY TIME. *** Forge's generator is per THREAD (MyRandom, an
     * InheritableThreadLocal) and starts as a SecureRandom, so booster generation was never reproducible -- the same
     * -Daz.seed drafted different pools run to run. With a seed the thread's generator is set before the draft is
     * created, so a pod's packs are a function of that seed: DraftRollout's re-draft of a pod with one forced pick
     * sees exactly the base draft's packs, which is what makes the deviation a counterfactual.
     */
    static List<List<PaperCard>> draftPod(String blockName, DraftDecide.Decider decider, Long seed) {
        // *** THE CUBE IS LOADED BEFORE THE SEED IS SET. *** Loading a cube builds a CardPool from its deck file,
        // and CardPool.add draws from MyRandom to spread a card's copies over its arts. The definition is loaded
        // once per JVM, lazily, by whichever pod gets there first -- so with the seed set first, that one pod's
        // packs were dealt from a generator the load had already advanced, and which pod that was depended on
        // thread timing. Its packs then differed from run to run (a resumed step re-drafted it into other decks)
        // and from its own re-drafts (a pick deviation compared different packs).
        final forge.gamemodes.limited.CustomLimited cube =
                blockName.startsWith(CUBE_PREFIX) ? cubeDefinition(blockName.substring(CUBE_PREFIX.length())) : null;
        if (seed != null) {
            forge.util.MyRandom.setRandom(forge.util.MyRandom.seeded(seed));
        }
        DraftDecide.install(decider);
        try {
            final BoosterDraft draft = cube != null ? cubeDraft(cube) : blockDraft(blockName);

            // *** A DEFERRED SEAT-0 PICK IS FORGE'S BOT PICK, NOT THE PACK'S FIRST CARD. ***
            // Seats 1-7 defer inside the patched LimitedPlayerAI.chooseCard, which falls through to
            // CardRanker in the seat's committed colours; seat 0 is Forge's HUMAN seat, driven here, and a
            // null used to take flat.get(0) -- an arbitrary card. That was invisible while seat 0 was always
            // the agent, and made every -Daz.agentseats=none pod's seat 0 a junk drafter (18-23-land decks,
            // measured). Now it replays stock chooseCard: rankCardsInPack in its DeckColors, colours added
            // while it can still choose more.
            final DeckColors seat0Cols = newDeckColors();
            while (draft.hasNextChoice()) {
                final CardPool pack = draft.nextChoice();
                if (pack == null || pack.isEmpty()) {
                    break;
                }
                final List<PaperCard> flat = new ArrayList<>(pack.toFlatList());
                final List<PaperCard> pool0 = seatPool(draft, 0);
                PaperCard pick = decider.choose(0, flat, pool0);
                if (pick == null) {
                    final List<PaperCard> ranked = forge.gamemodes.limited.CardRanker.rankCardsInPack(
                            flat, pool0 == null ? new ArrayList<>() : pool0, seat0Cols.getChosenColors(),
                            seat0Cols.canChoseMoreColors());
                    pick = ranked.isEmpty() ? flat.get(0) : ranked.get(0);
                }
                if (seat0Cols.canChoseMoreColors()) {
                    seat0Cols.addColorsOf(pick);
                }
                draft.setChoice(pick);
            }
            draft.postDraftActions();

            final List<List<PaperCard>> pools = new ArrayList<>();
            for (LimitedPlayer p : draft.getAllPlayers()) {
                pools.add(poolOf(p));
            }
            return pools;
        } finally {
            DraftDecide.clear();
        }
    }

    /** A block name of this form names a CUBE: the rest is a Forge custom draft (res/draft/<name>.draft). */
    static final String CUBE_PREFIX = "cube:";
    private static final java.util.Map<String, forge.gamemodes.limited.CustomLimited> CUBES =
            new java.util.concurrent.ConcurrentHashMap<>();

    private static BoosterDraft blockDraft(String blockName) {
        final CardBlock block = FModel.getBlocks().get(blockName);
        if (block == null) {
            throw new IllegalArgumentException("Unknown block: " + blockName);
        }
        // Booster COUNT, not one entry per distinct set -- an empty array silently generates
        // zero boosters and nextChoice() then recurses until the stack dies. See DraftSession.
        final List<CardEdition> sets = block.getSets();
        if (sets.size() != 1) {
            throw new IllegalArgumentException("only single-set blocks: " + blockName
                    + " has " + sets.size());
        }
        final int boosters = block.getCntBoostersDraft();
        final String[] setCodes = new String[boosters];
        for (int i = 0; i < boosters; i++) {
            setCodes[i] = sets.get(0).getCode();
        }
        final BoosterDraft draft = BoosterDraft.createDraft(LimitedPoolType.Block, block, setCodes);
        if (draft == null) {
            throw new IllegalStateException("createDraft returned null for " + blockName);
        }
        return draft;
    }

    /**
     * A cube draft, opened exactly as Forge's own Custom draft opens it (BoosterDraft.setupCustomDraft: the .draft file's
     * pack template over the cube's cards, a singleton cube's cards dealt once per draft) -- reached by reflection
     * because Forge reaches it only through a GUI chooser. The parsed definition is kept per name: the packs are dealt
     * from the product's own copy of its cards, so the definition is never consumed. A cube with fewer cards than the
     * pod's packs need opens its last pack short, as it does in Forge.
     */
    private static forge.gamemodes.limited.CustomLimited cubeDefinition(String name) {
        return CUBES.computeIfAbsent(name, n -> {
            final java.io.File f = new java.io.File(forge.localinstance.properties.ForgeConstants.DRAFT_DIR + n + ".draft");
            if (!f.isFile()) {
                throw new IllegalArgumentException("no cube draft file " + f);
            }
            return forge.gamemodes.limited.CustomLimited.parse(forge.util.FileUtil.readFile(f),
                    FModel.getDecks().getCubes());
        });
    }

    private static BoosterDraft cubeDraft(forge.gamemodes.limited.CustomLimited cube) {
        try {
            final java.lang.reflect.Constructor<BoosterDraft> c =
                    BoosterDraft.class.getDeclaredConstructor(LimitedPoolType.class);
            c.setAccessible(true);
            final BoosterDraft draft = c.newInstance(LimitedPoolType.Custom);
            final java.lang.reflect.Method setup =
                    BoosterDraft.class.getDeclaredMethod("setupCustomDraft", forge.gamemodes.limited.CustomLimited.class);
            setup.setAccessible(true);
            setup.invoke(draft, cube);
            draft.initializeBoosters();
            return draft;
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("cannot open cube draft " + cube.getName() + " through Forge's custom draft: "
                    + e, e);
        }
    }

    private static List<PaperCard> poolOf(LimitedPlayer p) {
        final Deck d = p == null ? null : p.getDeck();
        final CardPool side = d == null ? null : d.get(DeckSection.Sideboard);
        return side == null ? new ArrayList<>() : new ArrayList<>(side.toFlatList());
    }

    private static List<PaperCard> seatPool(BoosterDraft draft, int seat) {
        final List<LimitedPlayer> all = draft.getAllPlayers();
        return seat < all.size() ? poolOf(all.get(seat)) : new ArrayList<>();
    }

    /** Forge's own limited builder, one deck per pool. Ours is not ported yet on purpose: it keeps
     *  the DRAFTER as the only learned component while the pipeline is being stood up, and the
     *  recorded residual builder defect was card selection with land count and colours already
     *  fixed. */
    static List<Deck> buildDecks(List<List<PaperCard>> pools) {
        final List<Deck> out = new ArrayList<>();
        for (List<PaperCard> pool : pools) {
            // *** THE BUILDER MUTATES THE LIST IT IS HANDED. ***
            // Measured: a pod's pools printed 45 45 45... before building and 9 after, because
            // LimitedDeckBuilder removes from availableList as it selects. The drafted pool is the
            // record of what the drafter did, so it is copied in rather than consumed.
            out.add(new LimitedDeckBuilder(new ArrayList<>(pool), majorityColors(pool)).buildDeck());
        }
        return out;
    }

    /**
     * The two colours a pool is mostly made of, as a DeckColors {@link LimitedDeckBuilder} accepts.
     *
     * <p>*** THE ONE-ARGUMENT BUILDER CANNOT BUILD ANYTHING. *** DeckColors' no-arg constructor
     * leaves {@code chosen} null (it sets only MAX_COLORS=2), so the on-colour predicate matches
     * NOTHING, every card is filtered out, and {@code addLands} throws "Add Lands to empty deck
     * list!" -- on a full 45-card pool, which reads as an empty-pool bug and is not one. Seats 1-7
     * accumulate colours during the draft inside Forge's own player, but constructing a fresh
     * builder from a pool alone discards them.
     *
     * <p>*** AND ALL EIGHT SEATS MUST BE BUILT THE SAME WAY. *** Using each Forge player's own
     * accumulated DeckColors for seats 1-7 and something else for the externally-driven seat 0
     * would put a BUILDER difference inside a measurement whose whole point is comparing seats to
     * each other. So every seat is built from its pool by the identical rule.
     *
     * <p>Counts CARDS per colour, not pips, which is what a two-colour limited deck is actually
     * chosen on. {@code DraftSession.majorityColors} is the same rule for the bridge's seat 0 and
     * goes away with the bridge.
     */
    static DeckColors majorityColors(List<PaperCard> pool) {
        final int[] cnt = new int[5];
        final byte[] codes = {MagicColor.WHITE, MagicColor.BLUE, MagicColor.BLACK,
                              MagicColor.RED, MagicColor.GREEN};
        for (PaperCard pc : pool) {
            final ColorSet cs = pc.getRules().getColor();
            if (cs.hasWhite()) {
                cnt[0]++;
            }
            if (cs.hasBlue()) {
                cnt[1]++;
            }
            if (cs.hasBlack()) {
                cnt[2]++;
            }
            if (cs.hasRed()) {
                cnt[3]++;
            }
            if (cs.hasGreen()) {
                cnt[4]++;
            }
        }
        final List<Byte> chosen = new ArrayList<>();
        for (int k = 0; k < 2; k++) {
            int best = -1;
            for (int i = 0; i < 5; i++) {
                if (cnt[i] >= 0 && (best < 0 || cnt[i] > cnt[best])) {
                    best = i;
                }
            }
            if (best < 0) {
                break;
            }
            chosen.add(codes[best]);
            cnt[best] = -1;
        }
        final DeckColors dc = newDeckColors();
        dc.setColorsByList(chosen);
        return dc;
    }

    /** DeckColors' no-arg constructor is package-private to forge.gamemodes.limited. */
    static DeckColors newDeckColors() {
        try {
            final java.lang.reflect.Constructor<DeckColors> c =
                    DeckColors.class.getDeclaredConstructor();
            c.setAccessible(true);
            return c.newInstance();
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException("cannot construct DeckColors", e);
        }
    }

    /** All unordered pairs, {@code gpp} games each, Forge AI on both seats. Seats alternate who
     *  is on the play across the games of a pairing, because on the draw wins more often in this
     *  engine and an odd count would hand one seat of every pair a systematic edge. */
    /**
     * Wall-clock cap per game.
     *
     * <p>Cold-start pools build 18-23 land decks that durdle, so a run's cost is dominated by how
     * many games reach this cap rather than by the ordinary game: a pod whose games all finish is
     * fast, one with a capped game is many times slower.
     * Raising it buys more decided games at superlinear cost; lowering it censors the LONG games,
     * which filters the corpus toward short ones. It is a property of the measurement, so it is
     * named here and reported alongside the result rather than buried in a call.
     */
    /**
     * *** THE CAP IS A HANG DETECTOR, NOT A PATIENCE SETTING. ***
     * A Forge-vs-Forge limited game is a sub-second job. The old cap was about two orders of
     * magnitude above that, which is not "generous": a single livelocked game burned minutes of a
     * core before anything noticed, and at the straggler rate a generation spent a long stretch of
     * a many-thread box doing nothing but waiting to give up. That is what made a generation look
     * like a slow engine when it was a handful of stuck games.
     *
     * <p>The cap is well above a healthy game and still catches a genuinely long one. Raise it deliberately
     * when you are measuring how long the tail really is; do not raise it to make the unfinished
     * count look better, because a truncated game is a BIASED game -- long grindy games are the
     * ones a weak deck loses, so dropping them flatters exactly the seats the reward is meant to
     * separate.
     */
    /** A pod game's cap, in seconds like SelfPlay's (gamecapsec); a draft pod's default is shorter. */
    static final int GAME_TIMEOUT_MS = 1000 * Job.i("gamecapsec", 10);
    /** Drawn games (GameSession.isDrawn: Forge's draw, a lock, the turn limit, -Daz.drawsec): each half a win to both
     *  seats, never unfinished. */
    static final java.util.concurrent.atomic.AtomicLong DRAWS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Frames of the stuck game thread to print on a timeout. 0 = just the one-line summary.
     *
     * <p>Off by default because a healthy run should have few timeouts and a stack per timeout is
     * noise; turn it on with {@code -Daz.trace=stuckframes} the moment the count is non-trivial.
     */
    static final int STUCK_FRAMES = AzFlags.on("stuckframes") ? 40 : 0;

    /**
     * {@code -Daz.trace=slowms}: dump any game still running after N ms, WITHOUT killing it.
     *
     * <p>A median game here takes well under a second, so a few seconds is already far off the curve.
     * 0 disables. This is the only way to see the slow-but-finishing population.
     */
    static final int SLOW_MS = AzFlags.on("slowms") ? 5000 : 0;

    /**
     * {@code -Daz.gamelog=1}: one line per game with its turn count and wall time.
     *
     * <p>*** THE AGGREGATE CANNOT ANSWER "WHY ONLY SOME GAMES". *** A mean rate and an unfinished
     * count are equally consistent with every game being uniformly slow and with a few games being
     * pathological, and those have completely different fixes. Turns-vs-milliseconds over ALL
     * games separates them: if ms tracks turns, slow games are just long games and the engine is
     * fine; if some games burn seconds at a low turn count, the cost is per-DECISION and belongs to
     * whatever those decks make the AI evaluate.
     */
    static final boolean GAME_LOG = AzFlags.on("gamelog");

    /**
     * {@code --onlygame=<pod>:<a>:<b>}: play exactly one pairing and skip the rest.
     *
     * <p>*** A FAILING GAME IS REPRODUCIBLE, SO IT SHOULD BE INSPECTED, NOT RESAMPLED. ***
     * The game seed is a pure function of (pod, game index) and each pod drafts from its own seed,
     * so pod 1's seat-3-vs-seat-6 game is the SAME game every run -- including under the parallel
     * prepare phase, which changes scheduling and nothing else. Re-running the whole set hoping the
     * pathological game shows up again wastes minutes per attempt and produces a different one
     * each time; naming it turns a stochastic hunt into a single reproducible case that can be
     * traced decision by decision.
     */
    static String ONLY_GAME = "";

    /**
     * {@code -Daz.dumpdir=<path>}: write the whole run down -- decks, seeds, every game's result,
     * and a full report per game that timed out.
     *
     * <p>*** A RUN THAT IS NOT WRITTEN DOWN CANNOT BE INSPECTED, ONLY RE-ROLLED. *** Chasing a
     * pathological game by re-running and hoping it reappears burns minutes per attempt and gives
     * a DIFFERENT game each time -- and it hid a real defect: pod preparation is not reproducible,
     * so "the same game" was three different games with three different results. Dumping the decks
     * and the per-game seed makes a failure a fixed object that can be read, re-run and argued
     * about, instead of a moving target.
     */
    static final String DUMP_DIR = Job.str("dumpdir", "");
    /** -Daz.buildshapes=2,3: with -Daz.gpp=0, also rebuild every pool with each of these forced shapes (NetBuilder
     *  shapePass) and dump each set of decks beside the main dump. */
    static final String EXTRA_SHAPES = Job.str("buildshapes", "").trim();

    /**
     * -Daz.goldfish=N (with -Daz.gpp=0): each dumped set of our seats' decks also gets goldfish.tsv beside it -- every
     * deck's limited cast profile over N sampled orders (ManaSim.limitedProfile: per card the mean copies cast by the end
     * of each of the first six turns and still in hand after them, and the deck's mean mana spent), with its own lands.
     * A value table scores it as a dot product (tools/pool_shape_goldfish --profiles). the stack's goldfish_facts.tsv: the land
     * table (tools/mana_solver.py facts) covering the lands the decks play.
     */
    static final int GOLDFISH = Job.i("goldfish", 0);
    static final String GOLDFISH_FACTS = Stack.file(Stack.GOLDFISH_FACTS);
    private static volatile java.util.Map<String, ManaSim.Fact> goldfishFacts;
    /** Every mana source, filter and checkland the goldfish read from a script, printed for checking by name. */
    private static final java.util.Map<String, String> GOLDFISH_READ = new java.util.concurrent.ConcurrentHashMap<>();

    private static String maskName(int m) {
        final StringBuilder b = new StringBuilder();
        for (int c = 0; c < 5; c++) {
            if ((m >> c & 1) != 0) {
                b.append("WUBRG".charAt(c));
            }
        }
        return b.toString();
    }

    /** The cast profiles of our seats' decks in {@code pods}, written to dumpDir()/goldfish.tsv (one row per card). */
    static void writeGoldfish(List<Pod> pods, boolean[] agentSeats, int threads) throws Exception {
        if (GOLDFISH <= 0) {
            return;
        }
        if (goldfishFacts == null) {
            if (GOLDFISH_FACTS.isEmpty()) {
                throw new IllegalStateException("-Daz.goldfish needs the stack's goldfish_facts.tsv (tools/mana_solver.py facts)");
            }
            goldfishFacts = ManaSim.readFacts(java.nio.file.Paths.get(GOLDFISH_FACTS));
        }
        final long t0 = System.nanoTime();
        final java.util.Map<Integer, int[][]> orders = new java.util.concurrent.ConcurrentHashMap<>();
        final java.util.concurrent.ExecutorService ex = java.util.concurrent.Executors.newFixedThreadPool(threads);
        final List<java.util.concurrent.Future<String>> fs = new ArrayList<>();
        try {
            for (int i = 0; i < pods.size(); i++) {
                final Pod pod = pods.get(i);
                for (int s2 = 0; s2 < pod.decks.size(); s2++) {
                    if (!agentSeats[s2]) {
                        continue;
                    }
                    final int pi = i;
                    final Deck dk = pod.decks.get(s2);
                    final int seat = s2;
                    fs.add(ex.submit(() -> goldfishRows(pi, seat, dk, orders)));
                }
            }
            final StringBuilder sb = new StringBuilder("pod\tseat\tcard\tcopies\tdraws\tx");
            for (int t = 1; t <= ManaSim.TURNS; t++) {
                sb.append("\tcast").append(t);
            }
            sb.append("\thand\tspent\tlands\n");
            for (java.util.concurrent.Future<String> f : fs) {
                sb.append(f.get());
            }
            java.nio.file.Files.writeString(dumpDir().resolve("goldfish.tsv"), sb.toString());
        } finally {
            ex.shutdown();
        }
        System.out.println("GOLDFISH reads: " + new java.util.TreeMap<>(GOLDFISH_READ));
        System.out.printf("GOLDFISH: %d decks x %d orders in %.1f s -> %s%n", fs.size(), GOLDFISH,
                (System.nanoTime() - t0) / 1e9, dumpDir().resolve("goldfish.tsv"));
    }

    private static String goldfishRows(int pod, int seat, Deck dk, java.util.Map<Integer, int[][]> orders) {
        final java.util.TreeMap<String, Integer> lands = new java.util.TreeMap<>();
        final java.util.Map<PaperCard, Integer> spells = new java.util.LinkedHashMap<>();
        final List<PaperCard> landCards = new ArrayList<>();
        int size = 0;
        for (java.util.Map.Entry<PaperCard, Integer> e : dk.getMain()) {
            final PaperCard pc = e.getKey();
            size += e.getValue();
            if (pc.getRules().getType().isLand()) {
                lands.merge(pc.getName().toLowerCase(java.util.Locale.ROOT), e.getValue(), Integer::sum);
                landCards.add(pc);
            } else {
                spells.merge(pc, e.getValue(), Integer::sum);
            }
        }
        final ManaSim.LimitedDeck ld = new ManaSim.LimitedDeck(spells, landCards);
        for (int j = 0; j < ld.sp.names.size(); j++) {
            final ManaSim.Land L = ld.src[j];
            if (L != null) {
                GOLDFISH_READ.putIfAbsent(ld.sp.names.get(j), (L.filter ? "filter" : "source " + L.mana + "x"
                        + (L.mask == 0x1f ? "any" : L.mask == 0 ? "C" : maskName(L.mask)))
                        + (ld.sick[j] ? ", next turn" : ", at once") + (ld.srcNeed[j] != 0 ? ", needs its basic type" : ""));
            }
        }
        for (java.util.Map.Entry<String, int[]> e : ld.landExtra.entrySet()) {
            GOLDFISH_READ.putIfAbsent(e.getKey(), (e.getValue()[0] != 0 ? "checkland " + maskName(e.getValue()[0]) : "")
                    + (e.getValue()[1] != 0 ? "filter land" : ""));
        }
        final ManaSim.Spells sp = ld.sp;
        final int[] draws = ld.draws;
        final boolean[] xs = ld.xs;
        final int sz = size;
        final int[][] ord = orders.computeIfAbsent(sz, k -> ManaSim.orders(GOLDFISH, 1, k));
        final ManaSim.Profile pr = ManaSim.limitedProfile(ld, lands, goldfishFacts, ord);
        final StringBuilder landStr = new StringBuilder();
        for (java.util.Map.Entry<String, Integer> e : lands.entrySet()) {
            landStr.append(landStr.length() == 0 ? "" : " ").append(e.getValue()).append(' ').append(e.getKey());
        }
        final StringBuilder sb = new StringBuilder();
        for (int j = 0; j < sp.names.size(); j++) {
            sb.append(pod).append('\t').append(seat).append('\t').append(sp.names.get(j)).append('\t')
                    .append(sp.counts[j]).append('\t').append(draws[j]).append('\t').append(xs[j] ? 1 : 0);
            for (int t = 0; t < ManaSim.TURNS; t++) {
                sb.append('\t').append(String.format(java.util.Locale.ROOT, "%.4f", pr.castBy[t][j]));
            }
            sb.append('\t').append(String.format(java.util.Locale.ROOT, "%.4f", pr.handEnd[j])).append('\t')
                    .append(String.format(java.util.Locale.ROOT, "%.4f", pr.spent)).append('\t').append(landStr)
                    .append('\n');
        }
        return sb.toString();
    }

    /**
     * {@code --loaddecks=<dump dir>}: play the decks a previous -Daz.dumpdir run saved, instead
     * of drafting and building new ones.
     *
     * <p>*** A STRAGGLER MUST BE A FIXED GAME, NOT A DRAW FROM THE DECK LOTTERY. *** Every run
     * drafts different decks, and stragglers come from particular decks (Royal Assassin, Ant Queen),
     * so an A/B of "the slowest games" compared different games: one pair of runs showed the change
     * removing 32 s stragglers, the next showed the opposite. With the decks saved, the same pod
     * index and base seed give every game the same seed, so the same games replay and a change can
     * be judged game by game.
     */
    static String LOAD_DECKS = "";

    /**
     * {@code -Daz.loadpools=<dump dir>}: no draft -- each pod's eight pools are read from a dump this class wrote
     * (pod{i}_seat{s}.deck.txt, the "# POOL" listing after the deck), and the run's own builders build them. The same
     * pools under another builder and matrix separate what the builder decides from what the drafter drafted. The pods
     * count and sets must be the dump's (pod i plays set i % sets, as when drafted).
     */
    static final String LOAD_POOLS = Job.str("loadpools", "");

    static List<List<PaperCard>> loadPools(String dir, int pod, String setCode) {
        final List<List<PaperCard>> out = new ArrayList<>();
        try {
            for (int s2 = 0; s2 < SEATS; s2++) {
                final java.nio.file.Path f = java.nio.file.Paths.get(dir, String.format("pod%d_seat%d.deck.txt", pod, s2));
                final List<PaperCard> pool = new ArrayList<>();
                boolean in = false;
                for (final String raw : java.nio.file.Files.readAllLines(f)) {
                    if (raw.startsWith("# POOL")) {
                        in = true;
                        continue;
                    }
                    if (!in || !raw.startsWith("#")) {
                        continue;
                    }
                    final String nm = raw.substring(1).trim();
                    // the pod's own set's printing, as a drafted pool holds it; else the card by name
                    PaperCard pc = forge.model.FModel.getMagicDb().getCommonCards().getCard(nm, setCode);
                    if (pc == null) {
                        pc = forge.model.FModel.getMagicDb().getCommonCards().getUniqueByName(nm);
                    }
                    if (pc == null) {
                        throw new IllegalArgumentException(f + ": unknown pool card '" + nm + "'");
                    }
                    pool.add(pc);
                }
                if (pool.isEmpty()) {
                    throw new IllegalArgumentException(f + ": no '# POOL' listing");
                }
                out.add(pool);
            }
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        return out;
    }

    static void loadSavedPods(String dir, int pods, long seed, int nSets, Pod[] prepared, String[] podLines)
            throws java.io.IOException {
        final java.nio.file.Path d = java.nio.file.Paths.get(dir);
        // The game seeds derive from the base seed, so a replay under another seed plays other games.
        for (final String ln : java.nio.file.Files.readAllLines(d.resolve("pods.txt"))) {
            if (ln.startsWith("# base seed ")) {
                final long saved = Long.parseLong(ln.substring("# base seed ".length()).trim());
                if (saved != seed) {
                    throw new IllegalArgumentException("--loaddecks=" + dir + " was dumped with base "
                            + "seed " + saved + " but this run has -Daz.seed=" + seed + ": the games "
                            + "would differ. Pass -Daz.seed=" + saved + ".");
                }
            }
        }
        for (int i = 0; i < pods; i++) {
            final Pod pod = new Pod();
            // The same set a drafted pod i gets: sideboarding and every per-set table read it, and a loaded pod left
            // on set 0 hands another set's deck to that set's builder.
            pod.setIndex = i % nSets;
            final StringBuilder ds = new StringBuilder();
            for (int s2 = 0; s2 < SEATS; s2++) {
                final java.nio.file.Path f = d.resolve(String.format("pod%d_seat%d.deck.txt", i, s2));
                final java.util.List<String> lines = java.nio.file.Files.readAllLines(f);
                String deckName = "saved-pod" + i + "-seat" + s2;       // dumps predating "# name"
                for (final String raw : lines) {
                    if (raw.startsWith("# name ")) {
                        deckName = raw.substring("# name ".length()).trim();
                    }
                }
                final Deck deck = new Deck(deckName);
                int cards = 0;
                int lands = 0;
                for (final String raw : lines) {
                    final String ln = raw.trim();
                    if (ln.isEmpty() || ln.startsWith("#")) {
                        continue;                    // the pool listing is commented out; only the deck
                    }
                    final int sp = ln.indexOf(' ');
                    final int n = Integer.parseInt(ln.substring(0, sp));
                    final String name = ln.substring(sp + 1);
                    final PaperCard card = FModel.getMagicDb().getCommonCards().getUniqueByName(name);
                    if (card == null) {
                        throw new IllegalArgumentException(f + ": unknown card '" + name + "'");
                    }
                    deck.getMain().add(card, n);
                    cards += n;
                    if (card.getRules().getType().isLand()) {
                        lands += n;
                    }
                }
                pod.decks.add(deck);
                // the pool is saved commented out after "# POOL (n cards)", one "# <name>" per card; sideboarding
                // chooses from it, so a loaded pod plays its Bo3 matches the way the drafted pod did
                final List<PaperCard> pool = new ArrayList<>();
                boolean inPool = false;
                for (final String raw : lines) {
                    if (raw.startsWith("# POOL (")) {
                        inPool = true;
                    } else if (inPool && raw.startsWith("# ")) {
                        final PaperCard pc = FModel.getMagicDb().getCommonCards().getUniqueByName(raw.substring(2).trim());
                        if (pc == null) {
                            throw new IllegalArgumentException(f + ": unknown pool card '" + raw.substring(2).trim() + "'");
                        }
                        pool.add(pc);
                    }
                }
                pod.pools.add(pool);
                ds.append(cards).append('/').append(lands).append(' ');
            }
            prepared[i] = pod;
            podLines[i] = String.format("pod %2d decks LOADED from %s (cards/lands): %s%n", i, dir, ds);
        }
    }

    /** One row per game, written to games.tsv. Populated from the game threads. */
    /** Turns played across every game of the generation, for CPU-per-turn. */
    static final java.util.concurrent.atomic.AtomicLong TURNS_TOTAL =
            new java.util.concurrent.atomic.AtomicLong();

    static final java.util.List<String> GAME_ROWS =
            java.util.Collections.synchronizedList(new ArrayList<>());

    /** Where dumpDir points instead of -Daz.dumpdir: a build-only run's extra shapes (-Daz.buildshapes). */
    static volatile java.nio.file.Path dumpDirOverride;

    static java.nio.file.Path dumpDir() throws java.io.IOException {
        final java.nio.file.Path d = dumpDirOverride != null ? dumpDirOverride : java.nio.file.Paths.get(DUMP_DIR);
        java.nio.file.Files.createDirectories(d);
        return d;
    }

    /** Decklists and the seeds that produced them, so a pod can be rebuilt and argued about. */
    static void dumpPods(List<Pod> pods, long seed) throws java.io.IOException {
        final java.nio.file.Path d = dumpDir();
        final StringBuilder idx = new StringBuilder();
        idx.append("# base seed ").append(seed).append('\n');
        idx.append("# pod i draft seed = seed + i*7919, build seed = seed + i*15485863\n");
        idx.append("# game seed        = seed + pod*100003 + game_index\n");
        for (int i = 0; i < pods.size(); i++) {
            idx.append("pod ").append(i)
               .append("  draft_seed=").append(seed + i * 7919L)
               .append("  build_seed=").append(seed + i * 15485863L).append('\n');
            final Pod pod = pods.get(i);
            for (int s2 = 0; s2 < pod.decks.size(); s2++) {
                final StringBuilder dk = new StringBuilder();
                dk.append("# pod ").append(i).append(" seat ").append(s2).append('\n');
                // *** THE NAME AND THE ORDER ARE PART OF THE DEAL. *** GameSession.seedForDeck hashes
                // the deck NAME, and the shuffle permutes main.toFlatList(), whose order is the pool's
                // insertion order. A sorted list under another name replays the same decks with
                // different libraries: nearly every game differed from the run that dumped them.
                dk.append("# name ").append(pod.decks.get(s2).getName()).append('\n');
                int lands = 0;
                int cards = 0;
                final java.util.List<String> lines = new ArrayList<>();
                for (java.util.Map.Entry<forge.item.PaperCard, Integer> e
                        : pod.decks.get(s2).getMain()) {
                    lines.add(e.getValue() + " " + e.getKey().getName());
                    cards += e.getValue();
                    if (e.getKey().getRules().getType().isLand()) {
                        lands += e.getValue();
                    }
                }
                dk.append("# ").append(cards).append(" cards, ").append(lands)
                  .append(" lands\n");
                final NetBuilder.Trace swTr = pod.builder == null ? null : pod.builder.traces.get(s2);
                if (swTr != null && swTr.swaps != null) {
                    dk.append("# swaps: ").append(swTr.swaps).append('\n');
                }
                for (final String ln : lines) {
                    dk.append(ln).append('\n');
                }
                dk.append("\n# POOL (").append(pod.pools.get(s2).size()).append(" cards)\n");
                final java.util.List<String> pl = new ArrayList<>();
                for (final forge.item.PaperCard c : pod.pools.get(s2)) {
                    pl.add(c.getName());
                }
                java.util.Collections.sort(pl);
                for (final String ln : pl) {
                    dk.append("# ").append(ln).append('\n');
                }
                java.nio.file.Files.writeString(
                        d.resolve(String.format("pod%d_seat%d.deck.txt", i, s2)), dk.toString());
            }
        }
        java.nio.file.Files.writeString(d.resolve("pods.txt"), idx.toString());
        System.out.println("  dumped decks + seeds to " + d.toAbsolutePath());
    }

    /**
     * The pod's 28 pairings, {@code gpp} games each, on the run file's {@code threads}.
     *
     * <p>*** THE ROUND ROBIN IS THE WHOLE COST AND IT IS EMBARRASSINGLY PARALLEL. ***
     * Drafting a pod takes ~5 s; its games take minutes. The games are independent -- separate
     * GameSessions over immutable decks -- and in-process threading is already the measured right
     * shape for this engine (near-linear scaling, because N threads share ONE card database
     * instead of N private copies).
     *
     * <p>*** THE DECIDER IS A FACTORY, NOT AN INSTANCE, AND THAT IS NOT A STYLE CHOICE. ***
     * {@code setDefaultDecider} writes an InheritableThreadLocal, so it binds the CALLING thread
     * and the game threads it later spawns. A worker in a pool never inherits from the thread that
     * called it, so a single instance set on main would leave every worker with a null decider --
     * which does not fail, it parks every game until the timeout, exactly the failure ForgeAiDecider
     * was written to fix. {@code defaultDeciderFactory} is consulted once per thread and is the
     * mechanism that exists for this.
     */
    /** "turns=N" for a game we still hold, or "turns=?" once it has been torn down. */
    private static String turnsOf(GameSession s) {
        if (s == null) {
            return "turns=?";
        }
        try {
            return s.resultSummary();
        } catch (RuntimeException e) {
            Failures.fail("DraftPlay.turnsOf", e);
            return "turns=?";
        }
    }

    /**
     * Prefix every stderr line with the thread that wrote it, so Forge's own warnings can be
     * attributed to a game. Forge prints "AI Attack declaration invalid, defaulting to: {}" with no
     * game id; each game runs on a thread named forge-game-pod{p}-{a}v{b}-{g}, so the thread name IS
     * the game. Only when -Daz.dumpdir is set, so a normal run's stderr is untouched.
     */
    private static boolean stderrTagged;

    static synchronized void tagStderrWithThread() {
        if (stderrTagged) {
            return;                  // wrap once
        }
        stderrTagged = true;
        final java.io.PrintStream orig = System.err;
        System.setErr(new java.io.PrintStream(orig, true) {
            @Override
            public void println(String x) {
                orig.println("[" + Thread.currentThread().getName() + "] " + x);
            }
        });
    }

    /**
     * *** A STALL MUST EXPLAIN ITSELF. *** Twice in ~14 runs a whole generation stopped: games
     * reported 21-41 s under a cap that bounds them at cap+2 s, which means not one game but the
     * JVM stopped making progress -- and both times the log was overwritten before anyone looked.
     * If no game completes for STALL_MS while games are outstanding, dump ONCE per episode what
     * separates the explanations: process vs system CPU load (external load vs a spin inside us
     * vs a deadlock or unreachable safepoint), the busiest threads over the last interval with
     * their stacks, and the heap.
     */
    static final int STALL_MS = 20_000;

    static Thread startStallWatchdog(java.util.concurrent.atomic.AtomicLong lastProgress,
                                     java.util.concurrent.atomic.AtomicInteger done, int total) {
        final Thread w = new Thread(() -> {
            final java.lang.management.ThreadMXBean tmx =
                    java.lang.management.ManagementFactory.getThreadMXBean();
            final com.sun.management.OperatingSystemMXBean os =
                    (com.sun.management.OperatingSystemMXBean)
                            java.lang.management.ManagementFactory.getOperatingSystemMXBean();
            java.util.Map<Long, Long> prevCpu = new java.util.HashMap<>();
            boolean inStall = false;
            int episodes = 0;
            while (!Thread.currentThread().isInterrupted() && done.get() < total) {
                try {
                    Thread.sleep(2000);
                } catch (InterruptedException e) {
                    return;
                }
                final java.util.Map<Long, Long> cpu = new java.util.HashMap<>();
                for (final long id : tmx.getAllThreadIds()) {
                    cpu.put(id, tmx.getThreadCpuTime(id));
                }
                final long idle = (System.nanoTime() - lastProgress.get()) / 1_000_000L;
                if (idle < STALL_MS || done.get() >= total) {
                    inStall = false;
                    prevCpu = cpu;
                    continue;
                }
                if (inStall || episodes >= 3) {
                    prevCpu = cpu;
                    continue;
                }
                inStall = true;
                episodes++;
                final StringBuilder sb = new StringBuilder();
                final Runtime rt = Runtime.getRuntime();
                sb.append(String.format("%n[STALL] no game finished for %d ms (%d/%d done). "
                                + "processCpuLoad=%.2f systemCpuLoad=%.2f heapUsed=%dM/%dM%n",
                        idle, done.get(), total, os.getProcessCpuLoad(), os.getCpuLoad(),
                        (rt.totalMemory() - rt.freeMemory()) >> 20, rt.maxMemory() >> 20));
                for (final java.lang.management.GarbageCollectorMXBean gc
                        : java.lang.management.ManagementFactory.getGarbageCollectorMXBeans()) {
                    sb.append(String.format("  gc %s: count=%d time=%dms%n", gc.getName(),
                            gc.getCollectionCount(), gc.getCollectionTime()));
                }
                // busiest threads over the last 2 s
                final java.util.List<long[]> busy = new java.util.ArrayList<>();
                for (final java.util.Map.Entry<Long, Long> e : cpu.entrySet()) {
                    // A thread absent last sample is NEW, not idle: count it from zero. Forge makes a
                    // fresh "Game AI Eval" thread per decision, so skipping new threads hid exactly
                    // the one doing the work while its game thread sat parked waiting for it.
                    final Long before = prevCpu.getOrDefault(e.getKey(), 0L);
                    if (e.getValue() >= 0) {
                        busy.add(new long[]{e.getKey(), e.getValue() - before});
                    }
                }
                busy.sort((a, b) -> Long.compare(b[1], a[1]));
                final java.util.Map<Thread, StackTraceElement[]> all = Thread.getAllStackTraces();
                final java.util.Map<Long, Thread> byId = new java.util.HashMap<>();
                for (final Thread t : all.keySet()) {
                    byId.put(t.getId(), t);
                }
                sb.append("  busiest threads over the last 2 s (ms CPU):" + "\n");
                for (int i = 0; i < Math.min(6, busy.size()); i++) {
                    final Thread t = byId.get(busy.get(i)[0]);
                    sb.append(String.format("    %6.0f  %s [%s]%n", busy.get(i)[1] / 1e6,
                            t == null ? "?" : t.getName(), t == null ? "?" : t.getState()));
                    if (t != null && i < 3) {
                        final StackTraceElement[] st = all.get(t);
                        for (int k = 0; k < Math.min(12, st.length); k++) {
                            sb.append("          at ").append(st[k]).append("\n");
                        }
                    }
                }
                // states of the game threads
                final java.util.Map<Thread.State, Integer> states = new java.util.TreeMap<>();
                for (final Thread t : all.keySet()) {
                    if (t.getName().startsWith("forge-game-") || t.getName().startsWith("Game AI Eval")
                            || t.getName().startsWith("pool-")) {
                        states.merge(t.getState(), 1, Integer::sum);
                    }
                }
                sb.append("  game/eval/pool thread states: ").append(states).append("\n");
                System.out.print(sb);
                System.out.flush();
                if (!DUMP_DIR.isEmpty()) {
                    try {
                        java.nio.file.Files.writeString(dumpDir().resolve("stall_" + episodes + ".txt"),
                                sb.toString());
                    } catch (java.io.IOException ignored) {
                        Failures.fail("DraftPlay.stallDump", ignored);
                        // the stdout copy stands
                    }
                }
                prevCpu = cpu;
            }
        }, "az-stall-watchdog");
        w.setDaemon(true);
        w.start();
        return w;
    }

    /** -Daz.bo3: every pairing plays best-of-three MATCHES (gpp matches per pairing) instead of single games. */
    static final boolean BO3 = Job.flag("bo3");

    /** WUBRG mask of the colours a set of revealed cards shows: spells by their colour, basics by the colour they
     *  make. What an opponent is known to play, for the rollout board's context (DraftRollout.BOARD). */
    static int coloursOf(java.util.Map<String, Integer> revealed) {
        int m = 0;
        for (String n : revealed.keySet()) {
            switch (n.toLowerCase(java.util.Locale.ROOT)) {
                case "plains" -> m |= 1;
                case "island" -> m |= 2;
                case "swamp" -> m |= 4;
                case "mountain" -> m |= 8;
                case "forest" -> m |= 16;
                default -> {
                    final PaperCard pc = forge.model.FModel.getMagicDb().getCommonCards().getUniqueByName(n);
                    if (pc != null && !pc.getRules().getType().isLand()) {
                        m |= pc.getRules().getColor().getColor() & 0x1f;
                    }
                }
            }
        }
        return m;
    }

    static void runAllGames(List<Pod> pods, int gpp, long seed, int threads) throws Exception {
        runAllGames(pods, gpp, seed, threads, null);
    }

    /** {@code crossTypes} non-null: schedule only pairings whose two seats differ in it (agent vs Forge). */
    static void runAllGames(List<Pod> pods, int gpp, long seed, int threads, boolean[] crossTypes)
            throws Exception {
        if (!DUMP_DIR.isEmpty()) {
            tagStderrWithThread();
        }
        final boolean[] bothForge = {true, true};
        // *** EVERY FINISHED MATCH IS ON DISK; A RELAUNCH SKIPS THEM (PodResults -- read its header). ***
        final long[] podDecks = new long[pods.size()];
        for (int pi = 0; pi < pods.size(); pi++) {
            podDecks[pi] = PodResults.fingerprint(pods.get(pi).decks);
        }
        final PodResults results = PodResults.open(DUMP_DIR.isEmpty() ? null : dumpDir(), podDecks);
        ExternalController.defaultDeciderFactory = ForgeAiDecider::new;
        // {pod, a, b, g, gi}. The game SEED stays a pure function of (pod, game index), so
        // scheduling order cannot change any outcome -- a reordered queue must produce the same
        // games, or a timing change would masquerade as a result.
        final java.util.List<int[]> games = new ArrayList<>();
        for (int pi = 0; pi < pods.size(); pi++) {
            int gi = 0;
            for (int a = 0; a < SEATS; a++) {
                for (int b = a + 1; b < SEATS; b++) {
                    for (int g = 0; g < gpp; g++) {
                        // gi++ ALWAYS, inside or outside the filter: it feeds the game seed, so
                        // skipping a game must not renumber the ones that remain or the selected
                        // game would be played with a different seed than the run that found it.
                        final int[] spec = {pi, a, b, g, gi++};
                        if (crossTypes != null && crossTypes[a] == crossTypes[b]) {
                            continue;                 // same-type pairing: 0.5 by construction
                        }
                        if ((ONLY_GAME.isEmpty() || ONLY_GAME.equals(pi + ":" + a + ":" + b))
                                && !results.has(PodResults.key(pi, a, b, g))) {
                            games.add(spec);
                        }
                    }
                }
            }
        }
        if (!ONLY_GAME.isEmpty()) {
            System.out.printf("*** --onlygame=%s: playing %d of %d games ***%n",
                    ONLY_GAME, games.size(), pods.size() * SEATS * (SEATS - 1) / 2 * gpp);
            if (games.isEmpty() && results.kept() == 0) {
                throw new IllegalArgumentException("--onlygame=" + ONLY_GAME + " matched no "
                        + "game. Format is <pod>:<a>:<b> with a < b.");
            }
        }
        final java.util.concurrent.ExecutorService pool =
                java.util.concurrent.Executors.newFixedThreadPool(threads);
        // *** A GENERATION MUST NOT BE A SILENT BLOCK. ***
        // Every pod's shares, the s/game figure and the unfinished percentage print only after the
        // join, so before this counter existed a generation was either "no output" or "finished" --
        // and a run whose games were all hitting the 180 s cap looked exactly like a run that was
        // merely slow. Asking "how long is a generation?" fourteen minutes in had no answer.
        // The counter prints progress with the two numbers that decide whether to keep waiting:
        // the rate, and how many games are timing out rather than being decided.
        final java.util.concurrent.atomic.AtomicInteger done =
                new java.util.concurrent.atomic.AtomicInteger();
        final java.util.concurrent.atomic.AtomicInteger unfin =
                new java.util.concurrent.atomic.AtomicInteger();
        // *** total COUNTS MATCHES UNDER -Daz.bo3, GAMES OTHERWISE. *** A best-of-3 match is two or three games, so the
        // progress clock and the stall watchdog count finished matches there (unitsDone); `done` always counts games,
        // the denominator of the unfinished share. Comparing games done with matches total ended the watchdog while
        // the last matches still ran.
        final int total = games.size();
        final java.util.concurrent.atomic.AtomicInteger unitsDone = BO3
                ? new java.util.concurrent.atomic.AtomicInteger() : done;
        final int every = Math.max(1, Math.min(50, total / 10));
        final long tStart = System.nanoTime();
        final java.util.concurrent.atomic.AtomicLong lastProgress =
                new java.util.concurrent.atomic.AtomicLong(System.nanoTime());
        startStallWatchdog(lastProgress, unitsDone, total);
        try {
            final java.util.List<java.util.concurrent.Future<?>> fs = new ArrayList<>();
            for (int[] spec : games) {
                fs.add(pool.submit(() -> {
                    final Pod pod = pods.get(spec[0]);
                    final int a = spec[1];
                    final int b = spec[2];
                    // *** BEST OF THREE (-Daz.bo3): a pairing's unit is a MATCH. *** Game 1 alternates who is on the
                    // play across a pairing's matches, as single games do; later games put the previous game's
                    // loser on the play. Every game's seed is a pure function of (pod, match, game number), so
                    // scheduling cannot change an outcome. Each seat's evidence of its opponent carries into the
                    // next game (OppEstimate), keyed by the opponent's deck, so it survives the seats swapping.
                    // Without the flag this is one game with the seed, name and tally it always had.
                    final String matchKey = "pod" + spec[0] + "-" + a + "v" + b + "-m" + spec[3] + "-" + seed;
                    final int[] mw = new int[2];
                    final PodResults.Match rec = new PodResults.Match(spec[0], a, b, spec[3], spec[4],
                            podDecks[spec[0]]);
                    int prevLoser = -1;
                    final Deck[] cur = {pod.decks.get(a), pod.decks.get(b)};
                    for (int k = 0; k < (BO3 ? 3 : 1); k++) {
                    final boolean aOnPlay = k == 0 || prevLoser < 0 ? ((spec[3] + k) % 2) == 0 : prevLoser == a;
                    final int p0 = aOnPlay ? a : b;
                    final int p1 = aOnPlay ? b : a;
                    final long gameSeed = BO3 ? seed + spec[0] * 100003L + spec[4] * 3L + k
                            : seed + spec[0] * 100003L + spec[4];
                    final String gname = "pod" + spec[0] + "-" + a + "v" + b + "-" + spec[3] + (BO3 ? "g" + k : "");
                    final Deck d0 = p0 == a ? cur[0] : cur[1];
                    final Deck d1 = p1 == a ? cur[0] : cur[1];
                    if (BO3) {
                        OppEstimate.expectMatch(gname, matchKey);
                    }
                    final long tGame = System.nanoTime();
                        int w = -1;
                        boolean timeDrawn = false;
                        GameSession sess = null;
                        try {
                            final DraftPilot pilot = PILOT;
                            final boolean[] ag = PILOT_SEATS;
                            final GameSession s = pilot == null
                                    ? GameSession.create(
                                            gname,
                                            d0, d1, bothForge,
                                            gameSeed)
                                    : pilot.start(gname,
                                            d0, d1,
                                            new boolean[]{ag != null && !ag[p0], ag != null && !ag[p1]},
                                            gameSeed, null, null);
                            sess = s;
                            // *** SAMPLE THE SLOW GAMES THAT STILL FINISH. ***
                            // The timeout path only ever sees games that never end, so a game running
                            // many times the median seconds-per-turn for its length -- and there are several
                            // -- is completely invisible: it finishes, reports a number, and leaves no
                            // evidence. Wait SLOW_MS first, dump if it is still going, then wait out
                            // the remainder. Costs nothing for a normal game, which is over long
                            // before the first wait elapses.
                            if (SLOW_MS > 0 && !s.awaitOverOrStalemate(SLOW_MS) && !s.isDrawn()) {
                                final String slow = String.format(
                                        "SLOW pod %d %dv%d game_seed %d, still running at %d ms%n"
                                                + "%s%n%nBATTLEFIELD%n%s%nSTACKS%n%s",
                                        spec[0], a, b, gameSeed, SLOW_MS,
                                        s.stuckSummary(), s.battlefieldSummary(),
                                        s.sampledStacks(4, 30, 200));
                                System.out.printf("  [slow] pod %d %dv%d at %d ms: %s%n",
                                        spec[0], a, b, SLOW_MS, s.stuckSummary());
                                System.out.flush();
                                if (!DUMP_DIR.isEmpty()) {
                                    try {
                                        java.nio.file.Files.writeString(dumpDir().resolve(
                                                String.format("slow_pod%d_%dv%d.txt", spec[0], a, b)),
                                                slow);
                                    } catch (java.io.IOException io) {
                                        Failures.fail("DraftPlay.slowDump", io);
                                        System.out.println("  [slow] could not write: " + io);
                                    }
                                }
                            }
                            // -Daz.drawsec: a game still running at that wall-clock time is a draw (no winner, the
                            // match goes on), torn down here; a rule, not a fault, so no hang report
                            // the waits watch for a proven lock (GameSession.awaitOverOrStalemate), so a locked game is a
                            // draw when it locks, not a timeout at the cap
                            timeDrawn = SelfPlay.DRAW_MS > 0 && SelfPlay.DRAW_MS < GAME_TIMEOUT_MS && !s.isDrawn()
                                    && !s.awaitOverOrStalemate(SelfPlay.DRAW_MS) && !s.isDrawn() && s.declareTimeDraw();
                            final boolean over = !timeDrawn && !s.isDrawn() && s.awaitOverOrStalemate(GAME_TIMEOUT_MS);
                            final int outcome = SelfPlay.outcomeOf(s, over);
                            if (timeDrawn) {
                                System.out.printf("  [timedraw] pod %d %dv%d at turn %d: %d s (-Daz.drawsec), a draw%n",
                                        spec[0], a, b, s.turnNumber(), SelfPlay.DRAW_MS / 1000);
                            }
                            if (outcome != -1) {
                                w = outcome;
                                if (outcome == SelfPlay.ROLL_DRAW) {
                                    s.abandon();                 // a locked or timed game still holds its thread
                                }
                            } else {
                                // *** SAY WHAT IT WAS STUCK ON, EVERY TIME. ***
                                // Read BEFORE abandon(), which tears the controllers down. Turn number
                                // is the tell: a high turn is a real game that ran long, a low turn
                                // with a repeated decision type is a livelock, and the aggregate
                                // "unfinished" count cannot tell those apart.
                                final String report = String.format(
                                        "pod %d  %dv%d  game_index %d  game_seed %d%n"
                                                + "cap %d ms%n%s%n%nBATTLEFIELD%n%s%nSTACKS%n%s",
                                        spec[0], a, b, spec[4],
                                        gameSeed, GAME_TIMEOUT_MS,
                                        s.stuckSummary(), s.battlefieldSummary(),
                                        s.sampledStacks(4, 40, 250));
                                System.out.printf("  [timeout] pod %d %dv%d after %d ms: %s%n",
                                        spec[0], a, b, GAME_TIMEOUT_MS, s.stuckSummary());
                                if (STUCK_FRAMES > 0) {
                                    System.out.print(report);
                                }
                                System.out.flush();
                                if (!DUMP_DIR.isEmpty()) {
                                    try {
                                        java.nio.file.Files.writeString(dumpDir().resolve(
                                                String.format("hang_pod%d_%dv%d.txt",
                                                        spec[0], a, b)), report);
                                    } catch (java.io.IOException io) {
                                        Failures.fail("DraftPlay.hangDump", io);
                                        System.out.println("  [timeout] could not write report: " + io);
                                    }
                                }
                                // *** RELEASE THE THREAD, OR IT BURNS A CORE FOR THE WHOLE RUN. ***
                                // awaitGameOver only joins with a timeout; without this the abandoned
                                // game keeps computing and every later game gets slower.
                                s.abandon();
                            }
                        } catch (Exception e) {
                            Failures.fail("DraftPlay.gameThrew", e);
                            // A game that THREW is not a game that was drawn: counted as unfinished
                            // like a timeout, and reported, because a silent catch here would show up
                            // as an unexplained dip in decided games.
                            System.out.println("[rr] pod " + spec[0] + " game " + a + "v" + b
                                    + " threw: " + e);
                        }
                        final long dt = System.nanoTime() - tGame;
                        if (sess != null) {
                            TURNS_TOTAL.addAndGet(sess.turnNumber());
                        }
                        if (GAME_LOG) {
                            System.out.printf("  [game] pod %d %dv%d  %s  %.2f s%n",
                                    spec[0], a, b, turnsOf(sess), dt / 1e9);
                            System.out.flush();
                        }
                        // result's winner= is the PLAY-ORDER index (0 = on the play), not a seat: the seats are
                        // resolved here, where the play order is known, so a reader never has to reconstruct it
                        final PodResults.Game row = new PodResults.Game();
                        row.k = k;
                        row.seed = gameSeed;
                        row.onPlay = p0;
                        row.winner = w == 0 ? p0 : w == 1 ? p1 : -1;
                        row.drawn = w == SelfPlay.ROLL_DRAW;
                        row.seconds = dt / 1e9;
                        row.result = turnsOf(sess).replace('\t', ' ');
                        rec.games.add(row);
                        results.game(rec, row);
                        if (!SelfPlay.decided(w)) {
                            unfin.incrementAndGet();
                        }
                        lastProgress.set(System.nanoTime());
                        final int n = done.incrementAndGet();
                        if (!BO3 && (n % every == 0 || n == total)) {
                            final double el = (System.nanoTime() - tStart) / 1e9;
                            final int uf = unfin.get();
                            System.out.printf("  [games] %d/%d  %.1f s  %.2f games/s  "
                                    + "eta %.0f s  unfinished %d (%.1f%%)%n",
                                    n, total, el, n / Math.max(1e-9, el),
                                    el / Math.max(1, n) * (total - n), uf, 100.0 * uf / n);
                            System.out.flush();
                        }
                        if (BO3 && sess != null) {
                            OppEstimate.stashMatch(sess.gameForMatch());
                        }
                        final int winSeat = w == 0 ? p0 : w == 1 ? p1 : -1;
                        if (winSeat == a) {
                            mw[0]++;
                            prevLoser = b;
                        } else if (winSeat == b) {
                            mw[1]++;
                            prevLoser = a;
                        } else {
                            prevLoser = -1;
                        }
                        if (mw[0] == 2 || mw[1] == 2) {
                            break;
                        }

                    }
                    if (BO3) {
                        OppEstimate.endMatch(matchKey);
                        final int m = unitsDone.incrementAndGet();
                        if (m % every == 0 || m == total) {
                            final double el = (System.nanoTime() - tStart) / 1e9;
                            final int n = done.get();
                            final int uf = unfin.get();
                            System.out.printf("  [games] %d/%d matches, %d games  %.1f s  %.2f games/s  "
                                    + "eta %.0f s  unfinished %d of %d games (%.1f%%)%n",
                                    m, total, n, el, n / Math.max(1e-9, el),
                                    el / Math.max(1, m) * (total - m), uf, n, 100.0 * uf / Math.max(1, n));
                            System.out.flush();
                        }
                    }
                    results.match(rec);
                }));
            }
            for (java.util.concurrent.Future<?> f : fs) {
                f.get();
            }
        } finally {
            pool.shutdownNow();
            ExternalController.clearDefaultDecider();
        }
        // *** THE REPORT IS THE FILE'S. *** Kept and new matches alike are tallied from the rows read back, so a resumed
        // run prints what an uninterrupted one would; games.tsv is written from the same rows.
        final java.util.Collection<PodResults.Match> all = results.finish();
        DRAWS.set(PodResults.tally(pods, all, BO3));
        if (!DUMP_DIR.isEmpty()) {
            for (final PodResults.Match m : all) {
                for (final PodResults.Game x : m.games) {
                    GAME_ROWS.add(String.format("%d\t%d\t%d\t%d\t%d\t%s\t%s\t%.3f\t%d\t%d",
                            m.pod, m.a, m.b, m.g, m.gi, x.seed, x.result, x.seconds, x.onPlay, x.winner));
                }
            }
        }
        if (BO3) {
            System.out.printf("BO3: matches of up to 3 games; evidence stashed %,d times, %,d games started "
                    + "from a carried opponent%n", OppEstimate.MATCH_STASHED.get(), OppEstimate.MATCH_SEEDED.get());
        }
    }
}
