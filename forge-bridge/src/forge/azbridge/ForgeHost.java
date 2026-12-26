package forge.azbridge;

import forge.LobbyPlayer;
import forge.deck.CardPool;
import forge.deck.Deck;
import forge.game.Game;
import forge.game.Match;
import forge.game.player.Player;
import forge.game.player.RegisteredPlayer;

import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Our pilot in a match FORGE hosts -- its own desktop or mobile app -- in place of Forge's AI.
 *
 * <p>Two hooks in patched Forge classes call here, both in code the desktop and mobile apps share.
 * {@code LobbyPlayerAi.createIngamePlayer} asks {@link #agentPlayer} first: with {@code -Daz.agent=1}, an AI seat of a
 * two-player game becomes an {@link ExternalController} under a lobby player of ours. {@code HostedMatch.startGame}
 * calls {@link #onGameCreated} after {@code Match.createGame} and before the game starts, which is the first moment
 * the game is whole: the session is attached there ({@link GameSession#attach}) and the agent bound to the seat.
 *
 * <p>The pilot is {@link DraftPilot}'s, loaded once per JVM from the same pilot directory ({@code -Daz.pilot}), so
 * a Forge-hosted game is played by exactly the assembly the draft loop plays. Games with more than two players stay
 * Forge's: the session, the encoder and the solvers all assume a one-on-one game.
 */
public final class ForgeHost {

    static {
        AgentConfig.load();   // on Android the flags below come from azagent.properties (AgentConfig)
    }

    /** -Daz.agent=1: AI seats of two-player games Forge hosts are played by our pilot. */
    public static final boolean ON = Job.flag("agent");

    /** -Daz.agentseat=N: only AI seat N becomes the agent, the other stays Forge's (a smoke test); -1, all AI seats. */
    private static final int ONLY_SEAT = Job.i("agentseat", -1);

    /**
     * The sets our agent knows (-Daz.cardsets, from the bundle). In our build of the app these are the only drafts
     * offered -- the patched LimitedPoolType and BoosterDraft ask {@link #restrictDrafts} and {@link #playableBlock}
     * -- because a card outside them reads as unknown to the agent. Empty leaves Forge's menus as they are.
     */
    private static final java.util.Set<String> AGENT_SETS = java.util.Set.of(
            java.util.Arrays.stream(Job.str("draftsets", Job.str("cardsets", "")).split(","))
                    .map(String::trim).filter(x -> !x.isEmpty()).toArray(String[]::new));

    /**
     * Whether Forge's UI should treat a player as a human at the screen. Our agent's controller says it is not an AI
     * (ExternalController.isAI: Forge's priority passing must treat it as a player that decides), so with the agent on
     * a "not AI" test would count it as a second human -- the face-to-face layout, its full-control menu offered to
     * the real human. A human at the screen is a LOCAL player; with the agent off this is Forge's own test.
     */
    public static boolean uiHuman(boolean isAI, boolean isLocal) {
        return ON ? isLocal : !isAI;
    }

    /**
     * -Daz.appmode: the ways to play that an app built around our agent offers -- {@code draft} (Forge's booster
     * draft of the sets it knows), {@code constructed} (constructed and gauntlet matches with the user's decks, which
     * hold the format's lists it plays), or {@code all}, both, each game played by its own pilot (AppProfile). Empty
     * leaves Forge's home menu whole.
     */
    static final String APP_MODE = Job.str("appmode", "");

    private static final java.util.Set<String> SETTINGS_MENUS = java.util.Set.of(
            "HOME_PREFERENCES", "HOME_AVATARS", "HOME_UTILITIES");
    private static final java.util.Map<String, java.util.List<String>> MODE_MENUS = java.util.Map.of(
            "draft", java.util.List.of("HOME_DRAFT"),
            "constructed", java.util.List.of("HOME_GAUNTLETQUICK", "HOME_CONSTRUCTED", "HOME_GAUNTLETBUILD",
                    "HOME_GAUNTLETLOAD"),
            "all", java.util.List.of("HOME_DRAFT", "HOME_GAUNTLETQUICK", "HOME_CONSTRUCTED", "HOME_GAUNTLETBUILD",
                    "HOME_GAUNTLETLOAD"));

    /** Whether the desktop home menu is cut down to the app's mode (the patched VHomeUI asks). */
    public static boolean restrictsHomeMenu() {
        return ON && MODE_MENUS.containsKey(APP_MODE);
    }

    /** Whether the desktop home menu offers the submenu with this EDocID name. */
    public static boolean homeMenu(String docId) {
        return !restrictsHomeMenu() || SETTINGS_MENUS.contains(docId) || MODE_MENUS.get(APP_MODE).contains(docId);
    }

    /** The submenu a restricted home menu opens on (its EDocID name). */
    public static String firstHomeMenu() {
        return restrictsHomeMenu() ? MODE_MENUS.get(APP_MODE).get(0) : "HOME_CONSTRUCTED";
    }

    /** Constructed mode: every deck chooser lists the user's decks only (the patched DeckType and FDeckChooser ask). */
    public static boolean onlyUserDecks() {
        return ON && ("constructed".equals(APP_MODE) || "all".equals(APP_MODE));
    }

    /** Whether this game boards with the constructed sideboarder: its pilot is the constructed one. */
    private static boolean constructedBoards() {
        return Sideboarder.ON && (!AppProfile.hosting() || "constructed".equals(AppProfile.active()));
    }

    /** True in our build with the agent on: drafts are limited to the sets it knows. */
    public static boolean restrictDrafts() {
        return ON && !AGENT_SETS.isEmpty();
    }

    /** A block is offered only if every one of its sets is one our agent knows (always true when not restricting). */
    public static boolean playableBlock(forge.model.CardBlock b) {
        if (!restrictDrafts()) {
            return true;
        }
        if (b.getSets().isEmpty() || b.getMetaSetNames().iterator().hasNext()) {
            return false;
        }
        for (final forge.card.CardEdition e : b.getSets()) {
            if (!AGENT_SETS.contains(e.getCode())) {
                return false;
            }
        }
        return true;
    }

    /**
     * Our drafter and deckbuilder for the bot seats of a draft Forge hosts, installed for every draft of the session
     * when the bundle names a drafter (the stack's drafter.bin); null leaves drafting and building to Forge.
     */
    private static final AppDraft APP_DRAFT = ON && AppDraft.configured() ? new AppDraft() : null;

    static {
        if (APP_DRAFT != null) {
            DraftDecide.installGlobal(APP_DRAFT);
            DraftDecide.installGlobalBuilder(APP_DRAFT);
        }
    }

    /**
     * Runs ForgeHost's static setup, which installs our draft agent. DraftDecide calls it from its own static setup,
     * so a draft started before anything else touched this class -- Forge's app reaches a draft through menus our
     * patches may never have asked -- still drafts and builds with our nets.
     */
    static void ensureLoaded() {
    }

    private static final AtomicInteger GAMES = new AtomicInteger();
    private static DraftPilot pilot;
    /** The most recently attached session and its agent, for ForgeHostSmoke's readout. */
    static volatile GameSession lastSession;
    static volatile NetAgent lastAgent;

    private ForgeHost() {
    }

    /** The in-game player for AI seat {@code id}, played by our agent; null leaves the seat to Forge's AI. */
    public static Player agentPlayer(LobbyPlayer ai, Game game, int id) {
        if (!ON || id < 0 || id > 1 || (ONLY_SEAT >= 0 && id != ONLY_SEAT)) {
            return null;
        }
        final Match match = game.getMatch();
        if (match == null || match.getPlayers().size() != 2) {
            return null;
        }
        // *** NO REGISTRY OF CONVERTED SEATS. *** Forge's game COPIES (combat roll-forwards, X lines) create their
        // players through this same call, and never reach onGameCreated; a Game-keyed map filled here kept every copy,
        // and through the copies their live games, because its values reached its keys. onGameCreated finds the seats
        // on the game itself instead.
        final ExternalLobbyPlayer ext = new ExternalLobbyPlayer(ai.getName(), id);
        ext.setAvatarIndex(ai.getAvatarIndex());
        ext.setSleeveIndex(ai.getSleeveIndex());
        return ext.createIngamePlayer(game, id);
    }

    /** Called once the game is whole and before it starts: attach the session and bind the agent to its seats. */
    public static void onGameCreated(Game game, Match match) {
        final ExternalLobbyPlayer[] seats = new ExternalLobbyPlayer[2];
        boolean any = false;
        final List<Player> players = game.getPlayers();
        for (int i = 0; i < players.size() && i < 2; i++) {
            if (players.get(i).getController() instanceof ExternalController ec
                    && ec.getLobbyPlayer() instanceof ExternalLobbyPlayer ext) {
                seats[i] = ext;
                any = true;
            }
        }
        if (!any) {
            return;
        }
        try {
            if (AppProfile.hosting()) {
                // before the pilot loads and the agent is made: this game's nets and buffers take its pilot's layout
                AppProfile.activate(AppProfile.modeFor(match.getRules().getGameType()));
            }
            final DraftPilot p = pilot();
            final List<RegisteredPlayer> rps = match.getPlayers();
            final Deck[] decks = {rps.get(0).getDeck(), rps.get(1).getDeck()};
            final String id = "forge-" + GAMES.incrementAndGet();
            // The next game of a match starts from what its earlier games revealed (OppEstimate), as DraftPlay's.
            // Registered before attach, whose bindSession keys each player's evidence by match and deck name; the
            // game's own evidence is stashed when it ends, for the match's next game and its boarding.
            OppEstimate.expectMatch(id, matchKey(match));
            game.subscribeToEvents(new Object() {
                @com.google.common.eventbus.Subscribe
                public void onOutcome(forge.game.event.GameEventGameOutcome e) {
                    OppEstimate.stashMatch(game);
                }
            });
            final GameSession s = GameSession.attach(id, match, game, seats, decks);
            final NetAgent a = p.newAgent(new CardPool[]{decks[0].getMain(), decks[1].getMain()});
            if (constructedBoards()) {
                carryForBoard(match, game, s, a, seats);
            }
            final DecisionRecord rec = Deal.decisionsOf(match);
            for (final ExternalLobbyPlayer e : seats) {
                if (e != null) {
                    e.getController().setInProcessDecider(a);
                    e.getController().setDecisionRecord(rec);
                }
            }
            a.beginGame(s);
            lastSession = s;
            lastAgent = a;
        } catch (Exception e) {
            // Loud rather than a silent fall back to Forge's AI: a tester must never think they beat our agent when
            // they beat Forge.
            throw new IllegalStateException("could not seat our agent: " + e, e);
        }
    }

    /**
     * A human seat's hint scorer (Hints): a controller for that seat that is NOT its controller, so it only enumerates,
     * and its own agent, so our seat's agent and what it remembers of the game are untouched.
     */
    record HintSeat(Game game, Player human, ExternalController ctl, NetAgent agent) {
    }

    /** The current game's only: a finished game is not kept alive by its hint scorer. */
    private static volatile HintSeat hintSeat;

    /** The hint scorer for {@code human}'s seat in the game our agent is playing; null outside one. */
    static synchronized HintSeat hintSeat(Player human) throws Exception {
        final Game g = human.getGame();
        final HintSeat h = hintSeat;
        if (h != null && h.game() == g && h.human() == human) {
            return h;
        }
        final GameSession s = lastSession;
        if (s == null || s.liveGame() != g || g.getMatch() == null) {
            return null;
        }
        final int idx = g.getRegisteredPlayers().indexOf(human);
        if (idx < 0 || idx > 1) {
            return null;
        }
        final ExternalLobbyPlayer lob = new ExternalLobbyPlayer(human.getName() + " (hints)", idx);
        lob.setSession(s);
        final List<RegisteredPlayer> rps = g.getMatch().getPlayers();
        final NetAgent a = pilot().newAgent(new CardPool[]{rps.get(0).getDeck().getMain(), rps.get(1).getDeck().getMain()});
        a.beginGame(s);
        final HintSeat made = new HintSeat(g, human, new ExternalController(g, human, lob), a);
        hintSeat = made;
        return made;
    }

    /** The human's draft pack, scored by our drafter for the human's seat (Hints); nothing outside our sets. */
    public static void humanDraftPack(List<forge.item.PaperCard> pack) {
        if (APP_DRAFT != null) {
            APP_DRAFT.humanPack(pack);
        }
    }

    /** The human's pick, so the drafter's view of the human's seat follows the draft. */
    public static void humanDraftPick(List<forge.item.PaperCard> pack, forge.item.PaperCard pick) {
        if (APP_DRAFT != null) {
            APP_DRAFT.humanPicked(pack, pick);
        }
    }

    /** A Forge match's key for OppEstimate's carry: one per match object, which lives for all of its games. */
    private static String matchKey(Match match) {
        return "forge-match-" + System.identityHashCode(match);
    }

    /**
     * Between games of a match Forge hosts ({@code Match} asks each seat's controller to sideboard before the next game
     * starts): our seat's new main, or null to keep its deck. The board reads what the match has REVEALED of the
     * opponent -- the colours of the cards OppEstimate carried from the earlier games -- never the opponent's
     * decklist, whether we won the last game, and whether game 3 is next.
     */
    static List<forge.item.PaperCard> sideboard(Player me, Deck deck) {
        if (me == null || deck == null) {
            return null;
        }
        final Match match = me.getGame().getMatch();
        final RegisteredPlayer mine = me.getRegisteredPlayer();
        if (match == null || mine == null || match.getLastOutcome() == null) {
            return null;
        }
        if (constructedBoards()) {
            return constructedBoard(match, mine);
        }
        // a drafted deck plays every game of its match as built: no between-games board for a limited deck
        return null;
    }

    /** What our seat knew of its opponent when a game of the match ended: the inputs SelfPlay boards on (-Daz.bo3). */
    private record Known(java.util.Map<String, Double> unseen, java.util.Map<String, Integer> shown) {
    }

    /**
     * Per registered player of a match Forge hosts: its list as the match began, and what it knew when its last game
     * ended. Weak keys: a finished match's players go with it. The list is kept because Forge boards IN PLACE (the
     * registered deck's main becomes the last board), while the sideboarder rebuilds from the list's own main, as
     * SelfPlay's games 2 and 3 do.
     */
    private static final java.util.Map<RegisteredPlayer, Deck> LIST = java.util.Collections.synchronizedMap(
            new java.util.WeakHashMap<>());
    private static final java.util.Map<RegisteredPlayer, Known> KNOWN = java.util.Collections.synchronizedMap(
            new java.util.WeakHashMap<>());

    private static void carryForBoard(Match match, Game game, GameSession s, NetAgent a, ExternalLobbyPlayer[] seats) {
        // Each seat's registered player, taken NOW: by the outcome a player who lost has left game.getPlayers().
        final RegisteredPlayer[] rps = new RegisteredPlayer[2];
        for (int i = 0; i < 2; i++) {
            rps[i] = game.getPlayers().get(i).getRegisteredPlayer();
            if (seats[i] != null && rps[i] != null && match.getOutcomes().isEmpty()) {
                LIST.put(rps[i], new Deck(rps[i].getDeck()));
            }
        }
        game.subscribeToEvents(new Object() {
            @com.google.common.eventbus.Subscribe
            public void onOutcome(forge.game.event.GameEventGameOutcome e) {
                for (int i = 0; i < 2; i++) {
                    final RegisteredPlayer rp = rps[i];
                    if (seats[i] != null && rp != null) {
                        // the estimate of this seat's last live decision, and the cards the opponent showed this game
                        KNOWN.put(rp, new Known(a.lastOppPool(i), SelfPlay.revealed(s, 1 - i)));
                    }
                }
            }
        });
    }

    /**
     * The constructed board (-Daz.sideboarder): the 60 rebuilt from the list's 75 against what the last game showed,
     * greedy, as SelfPlay presents it in games 2 and 3. The seat that lost the last game plays first, as Forge's loser
     * chooses to; the play/draw input reads that.
     */
    private static List<forge.item.PaperCard> constructedBoard(Match match, RegisteredPlayer mine) {
        final Deck list = LIST.get(mine);
        if (list == null) {
            return null;
        }
        final Known k = KNOWN.get(mine);
        final boolean onPlay = !match.getLastOutcome().isWinner(mine);
        final int game = match.getOutcomes().size() + 1;
        final Sideboarder.Board b = Sideboarder.board(list, list.getName(), k == null ? null : k.unseen(),
                k == null ? null : k.shown(), onPlay, game, 0L, false);
        // what the board saw of the opponent: none would be a board made blind, which must show here
        final double est = k == null || k.unseen() == null ? 0
                : k.unseen().values().stream().mapToDouble(Double::doubleValue).sum();
        final int shown = k == null || k.shown() == null ? 0 : k.shown().values().stream().mapToInt(Integer::intValue).sum();
        System.out.printf("BOARD game %d (%s, %s; opponent: %d cards shown, %.1f estimated unseen): %s%n", game,
                list.getName(), onPlay ? "on the play" : "on the draw", shown, est,
                b.diff().isEmpty() ? "the main as is" : b.diff());
        return b.deck().getMain().toFlatList();
    }

    /** An app hosting two pilots (AppProfile): each profile's pilot, loaded under that profile once. */
    private static final java.util.Map<String, DraftPilot> PILOTS = new java.util.HashMap<>();

    private static synchronized DraftPilot pilot() throws Exception {
        if (AppProfile.hosting()) {
            pilot = PILOTS.get(AppProfile.active());
        }
        if (pilot == null) {
            pilot = DraftPilot.load();
            if (pilot == null) {
                throw new IllegalStateException("-Daz.agent=1 needs a pilot: -Daz.pilot=<dir> with a pilot.bin");
            }
            if (AppProfile.hosting()) {
                PILOTS.put(AppProfile.active(), pilot);
                System.out.println("APP PILOT LOADED: the " + AppProfile.active() + " pilot");
            }
            // The honest-view switches, resolved: the same line SelfPlay and DraftPlay print. Against a human it is
            // what keeps our seat off their hidden cards, so the app's log states it rather than assuming defaults.
            System.out.printf("OPP VIEW: %s | library zones %d (handzone=%s) | oppnet=%s%n",
                    OppNetEstimate.ON ? "estimator nets" : OppEstimate.ON ? "estimate" : "oracle",
                    ZoneEncode.NUM_LIB_ZONES,
                    ZoneEncode.HAND_ZONE, OppNetEstimate.ON ? OppNetEstimate.DIR : "OFF");
            System.out.println("LETHAL: ON (a net seat takes face burn/life loss that covers the opponent's life, copy-confirmed, and after blocks a pump whose repeatable total does)");
            printPilotSettings();
            if (constructedBoards()) {
                Sideboarder.init();
            }
        }
        return pilot;
    }

    /**
     * The resolved settings that do not depend on a harness's seats, in SelfPlay's own line formats, so that
     * {@code tools/pilot_config.py check} verifies an app log against the pilot as it ran: the solver value net by
     * content, the X modes, greedy play and the whole roll-forward line with its bounds. A format change in SelfPlay
     * that is not made here shows as a mismatch, never as a silent pass. The seat lines (combat and hand solver,
     * mulligan head) describe self-play's two net seats and have no counterpart in a game with one agent seat.
     */
    private static void printPilotSettings() {
        System.out.println(AzFlags.describe());   // what this app resolved every switch to, as SelfPlay and DraftPlay print
        final String sv = Pilot.file(Pilot.SOLVER_VALUE);
        if (!sv.isEmpty()) {
            System.out.println("SOLVER VALUE NET " + sv + "  sha256 " + sha256(java.nio.file.Paths.get(sv)));
        }
        System.out.println("GREEDY: temperature 0, argmax -- the pilot always plays its policy's best move");
        System.out.printf("X MODES: xexpand=%s%n", XExpand.MODE);
        System.out.println("COMBAT ROLL-FORWARD: max " + CombatRollout.MAX_PER_DECL + " per declaration"
                + (CombatSolver.ROLL_AUDIT ? ", AUDITED" : "")
                + ", approximate bounds up/down " + (CombatSolver.APPROX ? CombatSolver.boundsInfo() : "OFF"));
        // What a screen draws from: a headless default here leaves the app without combat arrows or keyword icons.
        System.out.println("UI VIEWS: combat view " + (forge.game.Game.AZ_NO_COMBAT_VIEW ? "OFF" : "ON")
                + ", keyword display " + (HeadlessView.SUPPRESS_KEYWORDS ? "OFF" : "ON"));
    }

    private static String sha256(java.nio.file.Path f) {
        try (java.io.InputStream in = java.nio.file.Files.newInputStream(f)) {
            final java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            final byte[] buf = new byte[1 << 16];
            for (int n; (n = in.read(buf)) > 0; ) {
                md.update(buf, 0, n);
            }
            final StringBuilder sb = new StringBuilder();
            for (final byte b : md.digest()) {
                sb.append(String.format("%02x", b));
            }
            return sb.toString();
        } catch (Exception e) {
            return "unreadable (" + e + ")";
        }
    }
}
