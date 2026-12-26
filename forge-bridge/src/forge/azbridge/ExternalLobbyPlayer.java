package forge.azbridge;

import forge.LobbyPlayer;
import forge.game.Game;
import forge.game.player.IGameEntitiesFactory;
import forge.game.player.Player;
import forge.game.player.PlayerController;

/**
 * Forge {@code LobbyPlayer} for one bridge-controlled seat: builds and re-attaches
 * {@link ExternalController} instances for its {@code Player}. Forge only calls
 * createIngamePlayer once at game start, but restore and simulation-halt paths (see
 * {@link GameSession}) need to rebuild or reattach a controller afterward without going through
 * Forge's own lobby/match machinery. Tracks slot and the owning GameSession so a controller can
 * look up its session for generation checks and pending-restore signaling.
 */
public final class ExternalLobbyPlayer extends LobbyPlayer implements IGameEntitiesFactory {
    private final int slot;
    private ExternalController controller;
    private GameSession session;

    public ExternalLobbyPlayer(String name, int slot) {
        super(name);
        this.slot = slot;
    }

    void setSession(GameSession session) {
        this.session = session;
    }

    GameSession getSession() {
        return session;
    }

    public ExternalController getController() {
        return controller;
    }

    void clearController() {
        controller = null;
    }

    void setController(ExternalController controller) {
        this.controller = controller;
    }



    public int getSlot() {
        return slot;
    }

    /**
     * *** ONLY THE SESSION'S OWN GAME RE-POINTS THIS SEAT'S CONTROLLER. *** A lookahead copy built from the live lobby
     * players creates its players here too; when that re-pointed {@link #controller} at the copy's controller, the seat's
     * controller as the session and Forge read it belonged to a copy: Sorin Markov's "control target player during that
     * player's next turn" handed the live opponent a copy's controller, whose decisions nobody answers, and the game
     * hung until its time cap; a halted game aborted a copy's controller instead of its own. The session's game is the
     * one being created when the session has none yet (it is set from match.createGame's result).
     */
    @Override
    public Player createIngamePlayer(Game game, int id) {
        Player player = new Player(getName(), game, id);
        // *** A FORGE SEAT IS FORGE'S OWN CONTROLLER. *** A forgeai seat used to be our ExternalController handing
        // decisions to Forge's AI; every path its delegation did not cover ran the bridge's code instead (our option
        // filters, payment, X search, fallbacks), so "Forge" was Forge plus the bridge. It is now the plain
        // PlayerControllerAi Forge's lobby creates, the same as stockseats kind forge.
        final String stock = session == null ? null
                : session.usesForgeAi(slot) ? "forge" : session.stockKind(slot);
        if (stock != null) {
            // a stock seat has no ExternalController: the session's per-seat code null-checks this lobby's controller
            // and type-checks the game's, and a stock seat decides on the game thread as a Forge-AI seat does
            if (stock.equals("random")) {
                player.setFirstController(new RandomController(game, player, this));
            } else {
                // Forge's own heuristic AI, untouched by the bridge
                player.setFirstController(new forge.ai.PlayerControllerAi(game, player, this));
            }
            return player;
        }
        final ExternalController created = new ExternalController(game, player, this);
        player.setFirstController(created);
        final Game live = session == null ? null : session.liveGame();
        if (live == null || live == game) {
            controller = created;
        }
        return player;
    }

    /** The master's own controller, in the master's game (a copy's master in a copy): never a controller of another game. */
    @Override
    public PlayerController createMindSlaveController(Player master, Player slave) {
        if (master.getController() instanceof ExternalController own) {
            return own;
        }
        if (master.getController() instanceof RandomController) {
            return new RandomController(slave.getGame(), slave, this);
        }
        if (master.getController() instanceof forge.ai.PlayerControllerAi) {
            // a Forge seat's master: Forge's AI controls the slave, as LobbyPlayerAi does
            return new forge.ai.PlayerControllerAi(slave.getGame(), slave, this);
        }
        return controller;
    }

    @Override
    public void hear(LobbyPlayer sender, String message) {
        // no-op for headless bridge
    }
}
