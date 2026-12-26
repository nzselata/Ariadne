package forge.azbridge;

import forge.ai.LobbyPlayerAi;
import forge.deck.Deck;
import forge.deck.io.DeckSerializer;
import forge.game.Game;
import forge.game.GameRules;
import forge.game.GameType;
import forge.game.Match;
import forge.game.player.Player;
import forge.game.player.RegisteredPlayer;

import java.io.File;
import java.util.EnumSet;
import java.util.List;

/**
 * Does our agent play whole games that FORGE's own match code creates and runs -- the path the desktop and mobile
 * apps take -- through the ForgeHost hooks, with no GameSession of ours starting them, and does one JVM's memory
 * stay flat across games the way an app session needs it to?
 *
 * <p>Both seats are {@link LobbyPlayerAi}, as Forge's lobby makes them. Run with {@code -Daz.agent=1
 * -Daz.agentseat=N} so the patched {@code LobbyPlayerAi.createIngamePlayer} gives seat N to our agent and leaves the
 * other to Forge's AI; the harness then does what {@code HostedMatch.startGame} does between creating and starting
 * each game. Each game is a new match, as in the app, and the two decks swap seats every game. After each game it
 * prints a RESULT line with the live heap after a full collection. Headless: it checks the hooks and the attached
 * session, not Forge's screens.
 *
 * <pre>ForgeHostSmoke deck0.dck deck1.dck seed [games]</pre>
 */
public final class ForgeHostSmoke {

    /** -Daz.smokehints=1: all three agent hints on, printed for seat 0 (the human's stand-in) -- HINT lines. */
    private static final boolean HINTS = AzFlags.on("smokehints");
    private static int hintPrints;

    /** Seat 0's play and mulligan hints at its first turns, as the app's prompts would show them. */
    private static void hintGame(Game game) {
        if (!HINTS) {
            return;
        }
        Hints.set(Hints.DRAFT, true);
        Hints.set(Hints.MULLIGAN, true);
        Hints.set(Hints.PLAY, true);
        final Player human = game.getRegisteredPlayers().get(0);
        game.subscribeToEvents(new Object() {
            int shown;

            @com.google.common.eventbus.Subscribe
            public void onPhase(forge.game.event.GameEventTurnPhase e) {
                if (shown < 3 && e.phase() == forge.game.phase.PhaseType.MAIN1 && e.playerTurn() != null
                        && human.getView().equals(e.playerTurn())) {
                    shown++;
                    System.out.println("HINT TURN " + game.getPhaseHandler().getTurn() + " mulligan:"
                            + Hints.mulliganText(human, human).replace('\n', ' ') + " play:"
                            + Hints.playText(human).replace("\n", " | "));
                }
            }
        });
    }

    public static void main(String[] argv) throws Exception {
        // --peak=MB is the smoke's own program argument (ToolArgs); everything else is positional
        final ToolArgs ta = ToolArgs.parse("forgehostsmoke", argv, "peak");
        final String[] args = ta.positional().toArray(new String[0]);
        final int peakMb = ta.i("peak", 0);
        System.out.println(ta.describe());
        if ("both".equals(args[0])) {
            // {@code both <agents dir> <block> <deckA.dck> <deckB.dck> seed}: the packaged app's two pilots in one JVM
            // (AppProfile, registered before any flag is read): a constructed match, a draft and its match, then a
            // constructed match again -- the switch both ways, and a pilot already loaded taken up again.
            final java.util.Map<String, java.util.Map<String, String>> bundles = new java.util.LinkedHashMap<>();
            try (var s = java.nio.file.Files.list(java.nio.file.Path.of(args[1]))) {
                for (java.nio.file.Path d : s.sorted().toList()) {
                    final java.nio.file.Path f = d.resolve("azagent.properties");
                    if (java.nio.file.Files.isRegularFile(f)) {
                        final java.util.Map<String, String> p = AppProfile.read(f);
                        bundles.put(p.get("appmode"), p);
                    }
                }
            }
            AppProfile.install(bundles);
            ForgeRuntime.ensureForge();
            final long seed = Long.parseLong(args[5]);
            constructedMatches(args[3], args[4], seed, 1);
            draft(args[2], seed, 1);
            constructedMatches(args[4], args[3], seed + 1, 1);
            System.exit(0);
        }
        ForgeRuntime.ensureForge();
        if (peakMb > 0) {
            startPeakSampler(peakMb);
        }
        if ("draft".equals(args[0])) {
            draft(args[1], Long.parseLong(args[2]), args.length > 3 ? Integer.parseInt(args[3]) : 1);
            System.exit(0);
        }
        if ("match".equals(args[0])) {
            constructedMatches(args[1], args[2], Long.parseLong(args[3]), args.length > 4 ? Integer.parseInt(args[4]) : 1);
            System.exit(0);
        }
        final Deck da = DeckSerializer.fromFile(new File(args[0]));
        final Deck db = DeckSerializer.fromFile(new File(args[1]));
        final long seed = Long.parseLong(args[2]);
        final int games = args.length > 3 ? Integer.parseInt(args[3]) : 1;
        final Runtime rt = Runtime.getRuntime();
        for (int gi = 0; gi < games; gi++) {
            forge.util.MyRandom.setRandom(new java.util.Random(seed + gi));
            final RegisteredPlayer r0 = new RegisteredPlayer(gi % 2 == 0 ? da : db);
            r0.setPlayer(new LobbyPlayerAi("Seat0", null));
            final RegisteredPlayer r1 = new RegisteredPlayer(gi % 2 == 0 ? db : da);
            r1.setPlayer(new LobbyPlayerAi("Seat1", null));
            final GameRules rules = new GameRules(GameType.Constructed);
            rules.setAppliedVariants(EnumSet.of(GameType.Constructed));
            final Match match = new Match(rules, List.of(r0, r1), "ForgeHostSmoke");
            final Game game = match.createGame();
            ForgeHost.onGameCreated(game, match);
            if (gi == 0) {
                for (final Player p : game.getPlayers()) {
                    System.out.println("SEAT " + game.getPlayers().indexOf(p) + " " + p.getName() + ": "
                            + p.getController().getClass().getSimpleName());
                }
            }
            final long t0 = System.nanoTime();
            match.startGame(game);
            final GameSession s = ForgeHost.lastSession;
            final NetAgent a = ForgeHost.lastAgent;
            final double secs = (System.nanoTime() - t0) / 1e9;
            System.gc();
            System.out.printf("RESULT game=%d over=%s winner_seat=%d turns=%d agent_decisions=%d clone_decisions=%d "
                            + "dropped_card_hits=%d heap_used_mb=%d seconds=%.1f%n",
                    gi, game.isGameOver(), s == null ? -2 : s.winnerSeat(), s == null ? -1 : s.turnNumber(),
                    a == null ? -1 : a.decisions().size(), ExternalController.CLONE_DECISIONS.get(),
                    CardMatrix.DROPPED_HITS.get(), (rt.totalMemory() - rt.freeMemory()) >> 20, secs);
            if (AzFlags.on("smokehisto")) {
                histogram("HISTO g" + gi + " ", 16);
            }
        }
        if (AzFlags.on("leakprobe")) {
            // Which cache pins finished games: LeakProbe clears them one at a time and counts what survives.
            LeakProbe.report(System.out);
            System.gc();
            System.out.printf("LEAK heap_used_mb after every clear=%d%n", (rt.totalMemory() - rt.freeMemory()) >> 20);
        }
        System.exit(0);
    }

    /**
     * {@code draft <block> seed [matches]}: a booster draft of {@code block} as Forge's app runs it -- its BoosterDraft,
     * bot seats 1-7 asking the patched LimitedPlayerAI, so our drafter picks and our builder builds when the bundle
     * names them -- then best-of-3 matches in Forge's own Match against the first {@code matches} bot decks, our pilot
     * on the bot's seat (run with -Daz.agentseat=1), so between-games sideboarding and the match carry take the app's
     * path. Seat 0 stands in for the human: Forge's own pick ranking and LimitedDeckBuilder, played by Forge's AI.
     * Prints each bot deck (DECK lines), then each game (GAME lines) and match (MATCH lines).
     */
    private static void draft(String blockName, long seed, int matches) {
        if (HINTS) {
            Hints.set(Hints.DRAFT, true);
        }
        forge.util.MyRandom.setRandom(new java.util.Random(seed));
        final forge.model.CardBlock block = forge.model.FModel.getBlocks().get(blockName);
        if (block == null || block.getSets().size() != 1) {
            throw new IllegalArgumentException("need a single-set block, got " + blockName);
        }
        final String[] codes = new String[block.getCntBoostersDraft()];
        java.util.Arrays.fill(codes, block.getSets().get(0).getCode());
        final forge.gamemodes.limited.BoosterDraft draft = forge.gamemodes.limited.BoosterDraft.createDraft(
                forge.gamemodes.limited.LimitedPoolType.Block, block, codes);
        final forge.gamemodes.limited.DeckColors humanCols = DraftPlay.newDeckColors();
        final long t0 = System.nanoTime();
        while (draft.hasNextChoice()) {
            final forge.deck.CardPool pack = draft.nextChoice();
            if (pack == null || pack.isEmpty()) {
                break;
            }
            final List<forge.item.PaperCard> flat = new java.util.ArrayList<>(pack.toFlatList());
            if (HINTS && hintPrints++ < 3) {
                final StringBuilder sb = new StringBuilder("HINT DRAFT pack of " + flat.size() + ":");
                for (forge.item.PaperCard c : flat) {
                    sb.append(" ").append(c.getName()).append("=").append(Hints.draftDisplay(c));
                }
                System.out.println(sb);
            }
            final List<forge.item.PaperCard> ranked = forge.gamemodes.limited.CardRanker.rankCardsInPack(flat,
                    humanPool(draft), humanCols.getChosenColors(), humanCols.canChoseMoreColors());
            final forge.item.PaperCard pick = ranked.isEmpty() ? flat.get(0) : ranked.get(0);
            if (humanCols.canChoseMoreColors()) {
                humanCols.addColorsOf(pick);
            }
            draft.setChoice(pick);
        }
        System.out.printf("DRAFT %s done in %.1f s%n", blockName, (System.nanoTime() - t0) / 1e9);
        final Deck[] bots = draft.getComputerDecks();
        for (int i = 0; i < bots.length; i++) {
            final Deck d = bots[i];
            int lands = 0;
            int colours = 0;
            for (final java.util.Map.Entry<forge.item.PaperCard, Integer> e : d.getMain()) {
                if (e.getKey().getRules().getType().isLand()) {
                    lands += e.getValue();
                } else {
                    colours |= e.getKey().getRules().getColor().getColor();
                }
            }
            System.out.printf("DECK seat=%d name=%s main=%d lands=%d sideboard=%d colours=%s%n", i + 1, d.getName(),
                    d.getMain().countAll(), lands,
                    d.has(forge.deck.DeckSection.Sideboard) ? d.get(forge.deck.DeckSection.Sideboard).countAll() : 0,
                    forge.card.ColorSet.fromMask(colours));
        }
        final List<forge.item.PaperCard> hp = humanPool(draft);
        final Deck human = new forge.gamemodes.limited.LimitedDeckBuilder(new java.util.ArrayList<>(hp), humanCols)
                .buildDeck();
        human.setName("human-standin");
        playMatches(human, java.util.Arrays.copyOf(bots, Math.min(matches, bots.length)), GameType.Draft);
    }

    /**
     * {@code match <deckA.dck> <deckB.dck> seed [matches]}: best-of-3 matches of A (seat 0, the human's stand-in) against
     * B in Forge's own constructed Match, so between-games sideboarding takes the app's path (-Daz.sideboarder boards
     * our seat; run with -Daz.agentseat=1 for our pilot on B alone, or -1 for both seats).
     */
    private static void constructedMatches(String a, String b, long seed, int matches) {
        forge.util.MyRandom.setRandom(new java.util.Random(seed));
        final Deck da = DeckSerializer.fromFile(new File(a));
        final Deck db = DeckSerializer.fromFile(new File(b));
        final Deck[] opps = new Deck[matches];
        java.util.Arrays.fill(opps, db);
        playMatches(da, opps, GameType.Constructed);
    }

    /** Best-of-3 matches of {@code human} (seat 0) against each opponent, printing GAME and MATCH lines. */
    private static void playMatches(Deck human, Deck[] bots, GameType type) {
        final Runtime rt = Runtime.getRuntime();
        for (int mi = 0; mi < bots.length; mi++) {
            final RegisteredPlayer r0 = new RegisteredPlayer(new Deck(human));
            r0.setPlayer(new LobbyPlayerAi("Human", null));
            final RegisteredPlayer r1 = new RegisteredPlayer(new Deck(bots[mi]));
            r1.setPlayer(new LobbyPlayerAi("Bot" + (mi + 1), null));
            final GameRules rules = new GameRules(type);
            rules.setAppliedVariants(EnumSet.of(type));
            rules.setGamesPerMatch(3);
            final Match match = new Match(rules, List.of(r0, r1), "ForgeHostSmoke draft");
            int gi = 0;
            while (!match.isMatchOver()) {
                final Game game = match.createGame();
                ForgeHost.onGameCreated(game, match);
                hintGame(game);
                if (mi == 0 && gi == 0) {
                    for (final Player p : game.getPlayers()) {
                        System.out.println("SEAT " + game.getPlayers().indexOf(p) + " " + p.getName() + ": "
                                + p.getController().getClass().getSimpleName());
                    }
                }
                final long tg = System.nanoTime();
                match.startGame(game);
                final GameSession s = ForgeHost.lastSession;
                System.gc();
                System.out.printf("GAME match=%d game=%d winner=%s turns=%d carried=%d seeded=%d livememo_games_max=%d heap_used_mb=%d "
                                + "seconds=%.1f%n", mi, gi++, game.getOutcome() == null ? "?"
                                : game.getOutcome().isDraw() ? "draw" : game.getOutcome().getWinningLobbyPlayer().getName(),
                        s == null ? -1 : s.turnNumber(),
                        OppEstimate.MATCH_STASHED.get(), OppEstimate.MATCH_SEEDED.get(), LiveMemo.MAX_GAMES_HELD.get(),
                        (rt.totalMemory() - rt.freeMemory()) >> 20, (System.nanoTime() - tg) / 1e9);
                if (AzFlags.on("smokehisto")) {
                    try {
                        histogram("HISTOG m" + mi + "g" + (gi - 1) + " ", 60);   // the game just played is still alive
                    } catch (Exception e) {
                        System.out.println("HISTO failed: " + e);
                    }
                }
            }
            if (AzFlags.on("smokehisto")) {
                try {
                    System.out.println("MEMOS " + BlockLegal.report() + " | " + PairMemo.report());
                    histogram("HISTO m" + mi + " ", 30);
                } catch (Exception e) {
                    System.out.println("HISTO failed: " + e);
                }
            }
            System.out.printf("MATCH %d vs %s: %s%n", mi, bots[mi].getName(), match.getWinner() == null ? "none"
                    : match.getWinner().getPlayer().getName());
        }
    }

    private static List<forge.item.PaperCard> humanPool(forge.gamemodes.limited.BoosterDraft draft) {
        final Deck d = draft.getHumanPlayer().getDeck();
        final forge.deck.CardPool side = d == null ? null : d.get(forge.deck.DeckSection.Sideboard);
        return side == null ? new java.util.ArrayList<>() : new java.util.ArrayList<>(side.toFlatList());
    }

    /**
     * --peak=MB: what is LIVE at the heap's peaks, mid-decision. A daemon samples the heap every 200 ms; when
     * use passes the threshold it takes a live class histogram (a full collection first, so garbage does not count) and
     * prints it with the live total if that total is a new maximum, then raises the threshold above the current use.
     * A histogram taken after a game shows what the game left behind; this shows what a declaration holds at once.
     */
    private static void startPeakSampler(int startMb) {
        final Thread t = new Thread(() -> {
            final Runtime rt = Runtime.getRuntime();
            long threshold = (long) startMb << 20;
            long maxLive = 0;
            while (true) {
                try {
                    Thread.sleep(200);
                    final long used = rt.totalMemory() - rt.freeMemory();
                    if (used < threshold) {
                        continue;
                    }
                    final String h = (String) java.lang.management.ManagementFactory.getPlatformMBeanServer().invoke(
                            new javax.management.ObjectName("com.sun.management:type=DiagnosticCommand"),
                            "gcClassHistogram", new Object[]{null}, new String[]{String[].class.getName()});
                    final String[] lines = h.split("\\R");
                    final String total = lines[lines.length - 1].trim();       // "Total  <instances>  <bytes>"
                    final long live = Long.parseLong(total.split("\\s+")[2]);
                    threshold = Math.max(threshold, used) + (64L << 20);
                    if (live > maxLive) {
                        maxLive = live;
                        System.out.printf("PEAK live_mb=%d used_mb=%d%n", live >> 20, used >> 20);
                        for (int i = 2; i < Math.min(lines.length - 1, 27); i++) {
                            System.out.println("PEAK " + lines[i]);
                        }
                        System.out.flush();
                    }
                } catch (InterruptedException e) {
                    return;
                } catch (Exception e) {
                    System.out.println("PEAK sampler failed: " + e);
                    return;
                }
            }
        }, "smoke-peak");
        t.setDaemon(true);
        t.start();
    }

    /** The live heap by class, top {@code n} rows: which objects a session keeps accumulating across games. */
    private static void histogram(String tag, int n) throws Exception {
        final String h = (String) java.lang.management.ManagementFactory.getPlatformMBeanServer().invoke(
                new javax.management.ObjectName("com.sun.management:type=DiagnosticCommand"), "gcClassHistogram",
                new Object[]{null}, new String[]{String[].class.getName()});
        final String[] lines = h.split("\\R");
        for (int i = 2; i < Math.min(lines.length, n + 2); i++) {
            System.out.println(tag + lines[i]);
        }
    }
}
