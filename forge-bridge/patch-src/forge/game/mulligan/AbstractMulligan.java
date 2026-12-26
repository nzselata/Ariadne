package forge.game.mulligan;

import forge.game.GameLogEntryType;
import forge.game.event.GameEventAddLog;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.player.Player;
import forge.game.zone.ZoneType;
import forge.util.Localizer;

public abstract class AbstractMulligan {
    Player player;
    int timesMulliganed = 0;
    boolean firstMulliganFree = false;
    boolean kept = false;

    public AbstractMulligan(Player p, boolean firstMullFree) {
        player = p;
        firstMulliganFree = firstMullFree;
    }

    public Player getPlayer() { return player; }

    public void beforeFirstMulligan() {}
    public abstract boolean canMulligan();
    public abstract int handSizeAfterNextMulligan();

    public int tuckCardsDuringMulligan() {
        return 0;
    }


    public void mulligan() {
        CardCollection toMulligan = new CardCollection(player.getCardsIn(ZoneType.Hand));
        if (toMulligan.isEmpty()) return;
        revealPreMulligan(toMulligan);
        for (final Card c : toMulligan) {
            player.getGame().getAction().moveToLibrary(c, null);
        }
        // *** a pause: THIS SLEEP WAS A LARGE SHARE OF WALL CLOCK. ***
        // Stock Forge pauses 100 ms here so a human can watch the hand go back to the library.
        // Headless self-play has no viewer, and it runs a mulligan in a large share of games, so
        // the pause was pure idling. Found by elimination: nearly all of the mulligan phase's time
        // sat in Forge's machinery rather than our controller, and a mulligan iteration cost far
        // more than playing a spell; the difference was not work.
        //
        // Default 0. Set a pause=100 to restore the pacing for a human-watched run.
        //
        // THE INTERRUPT CHECK SURVIVES THE SLEEP'S REMOVAL, deliberately. This sleep was the only
        // interruptible point in the mulligan phase, and GameSession.haltGameThread stops a game
        // by interrupt() + join(5000) -- a RUNNABLE thread cannot be force-stopped. Dropping the
        // sleep without this would make a halt during mulligans leak the thread, which is exactly
        // the failure the patched catch below was written for (a leaked RUNNABLE thread per
        // halted game, starving the machine).
        try {
            if (Thread.interrupted()) {
                throw new InterruptedException("halt requested during mulligan");
            }
        } catch (InterruptedException e) {
            // *** PATCHED FOR THE BRIDGE -- DO NOT RESTORE THE ORIGINAL CATCH. ***
            // Stock Forge printed the trace and carried on, which SWALLOWS the interrupt: catching
            // InterruptedException clears the interrupted flag, so the thread kept running and
            // nothing downstream could tell it had been asked to stop.
            //
            // GameSession.haltGameThread has exactly one way to stop a game thread -- interrupt()
            // then join(5000) -- and Java cannot force-stop a RUNNABLE thread. With the interrupt
            // swallowed here, every halted game leaked its thread, alive and CPU-bound, pinning its
            // whole Game. On a search workload nearly every halted game leaked a RUNNABLE thread,
            // and the "forge game thread did not exit after halt" warnings matched the
            // InterruptedException traces from this line one for one. The leaked threads starved
            // the machine -- a concurrent collection slowed sharply and its partial-replay rate
            // jumped. It never occurred on the forge_ai collection path, where games finish
            // normally and no halt lands mid-mulligan.
            //
            // Re-assert the flag and unwind. The game thread body is `() -> match.startGame(game)`
            // with no catch, so an unchecked throw terminates it -- precisely what the halt asked
            // for. This can only fire on a deliberate halt: the only interrupt() calls against this
            // thread are GameSession's halt/teardown paths, and Forge never interrupts it itself.
            //
            // Typed rather than a bare RuntimeException so the uncaught-exception handler can tell
            // this apart from a real crash. It could not before, and Forge's ExceptionHandler
            // answered every halt with a modal BugReportDialog on the desktop -- see
            // ForgeRuntime.installQuietExceptionHandler.
            Thread.currentThread().interrupt();
            throw new forge.azbridge.GameHaltedException(
                    "forge-bridge: game thread halted during mulligan", e);
        }
        player.shuffle(null);
        // AZ BRIDGE: a recorded deal's k-th reshuffle (Deal): recorded on the playtest server, imposed in its replay.
        // A no-op in any match without a deal.
        forge.azbridge.Deal.afterMulliganShuffle(player, timesMulliganed + 1);
        timesMulliganed++;
        mulliganDraw();
        player.onMulliganned();
    }

    public void keep() {
        kept = true;
    }

    public boolean hasKept() {
        return kept;
    }

    public void revealPreMulligan(CardCollection toMulligan) {}

    public void mulliganDraw() {
        player.drawCards(handSizeAfterNextMulligan());
    }

    public void afterMulligan() {
        player.getGame().fireEvent(new GameEventAddLog(GameLogEntryType.MULLIGAN, Localizer.getInstance().getMessage("lblPlayerKeepNCardsHand", player.getName(), String.valueOf(player.getZone(ZoneType.Hand).size()))));
    }
}