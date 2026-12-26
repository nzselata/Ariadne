package forge.azbridge.web;

import forge.Singletons;
import forge.deck.Deck;
import forge.game.GameRules;
import forge.game.GameState;
import forge.game.GameType;
import forge.game.player.RegisteredPlayer;
import forge.gamemodes.match.HostedMatch;
import forge.gui.GuiBase;
import forge.player.GamePlayerUtil;

import javax.imageio.ImageIO;
import javax.swing.JFrame;
import javax.swing.SwingUtilities;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * What does Forge's own desktop screen look like on the position the play server's browser page is showing?
 *
 * <p>Takes a game state the play server wrote (PlaySession "dumpstate", Forge's {@link GameState} format), starts
 * Forge's real desktop UI, sets that position up the way Forge's puzzle mode does (empty decks, no opening hands, the
 * state applied in the match's start hook), waits for the screen to settle and paints the window to a PNG. The
 * browser page and this image then show one position through both front ends.
 *
 * <pre>ForgeScreenshot state.txt out.png [width height settleMs]</pre>
 *
 * Forge's desktop {@code Main} also starts crash reporting to Forge's servers; this starts only the UI. Run it with
 * {@code -Daz.forgeuserdir} pointing at a scratch folder so the user's own Forge preferences are not touched.
 * The seat without a GUI is Forge's AI and acts if it holds priority, so dump a position where the human is to act.
 */
public final class ForgeScreenshot {

    private ForgeScreenshot() {
    }

    public static void main(String[] args) throws Exception {
        final Path state = Path.of(args[0]);
        final Path out = Path.of(args[1]);
        final int width = args.length > 2 ? Integer.parseInt(args[2]) : 1600;
        final int height = args.length > 3 ? Integer.parseInt(args[3]) : 1000;
        final long settle = args.length > 4 ? Long.parseLong(args[4]) : 4000;

        System.setProperty("java.util.Arrays.useLegacyMergeSort", "true");
        System.setProperty("sun.java2d.d3d", "false");
        // Forge reports errors it catches with a modal "Report a crash" dialog; a screenshot run has nobody to answer
        // it (it reappears per error until dismissed by hand), so the report goes to stderr only. Its desktop start-up
        // reports one for its gauntlet files under our runtime, which does not open java.util to its XML reader the
        // way Forge's own launcher does; nothing on the match screen depends on them.
        GuiBase.setInterface(new forge.GuiDesktop() {
            @Override
            public void showBugReportDialog(String title, String text, boolean showExitAppBtn) {
                System.err.println("SHOT forge reported an error (dialog suppressed): " + title);
            }
        });
        Singletons.initializeOnce(true);
        PlayServer.silence();
        System.out.println("SHOT forge model up");
        Singletons.getControl().initialize();
        System.out.println("SHOT forge control initialised");

        final JFrame frame = waitForFrame();
        System.out.println("SHOT main window showing");
        SwingUtilities.invokeAndWait(() -> {
            frame.setExtendedState(JFrame.NORMAL);
            frame.setSize(width, height);
        });

        final GameState gs = new GameState();
        gs.parse(Files.readAllLines(state));
        SwingUtilities.invokeAndWait(() -> {
            final HostedMatch hm = GuiBase.getInterface().hostMatch();
            hm.setStartGameHook(() -> gs.applyToGame(hm.getGame()));
            final List<RegisteredPlayer> players = new ArrayList<>();
            final RegisteredPlayer human = new RegisteredPlayer(new Deck()).setPlayer(GamePlayerUtil.getGuiPlayer());
            human.setStartingHand(0);
            players.add(human);
            final RegisteredPlayer ai = new RegisteredPlayer(new Deck()).setPlayer(GamePlayerUtil.createAiPlayer());
            ai.setStartingHand(0);
            players.add(ai);
            final GameRules rules = new GameRules(GameType.Puzzle);
            rules.setGamesPerMatch(1);
            hm.startMatch(rules, null, players, human, GuiBase.getInterface().getNewGuiGame());
        });
        System.out.println("SHOT match started, settling " + settle + " ms");
        Thread.sleep(settle);

        final BufferedImage img = new BufferedImage(frame.getWidth(), frame.getHeight(), BufferedImage.TYPE_INT_RGB);
        SwingUtilities.invokeAndWait(() -> {
            final Graphics2D g = img.createGraphics();
            frame.getRootPane().printAll(g);
            g.dispose();
        });
        Files.createDirectories(out.toAbsolutePath().getParent());
        ImageIO.write(img, "png", out.toFile());
        System.out.println("FORGE SCREENSHOT " + out + " " + img.getWidth() + "x" + img.getHeight());
        System.exit(0);
    }

    private static JFrame waitForFrame() throws InterruptedException {
        for (int i = 0; i < 600; i++) {
            if (i % 50 == 49) {
                // what is on screen instead, every five seconds: a dialog Forge opened blocks the main window
                final StringBuilder sb = new StringBuilder("SHOT waiting for the main window; windows:");
                for (java.awt.Window w : java.awt.Window.getWindows()) {
                    sb.append(" [").append(w.getClass().getSimpleName()).append(w.isShowing() ? " showing" : " hidden");
                    if (w instanceof java.awt.Dialog d) {
                        sb.append(" '").append(d.getTitle()).append("'");
                    }
                    sb.append(']');
                }
                System.out.println(sb);
            }
            try {
                final JFrame f = Singletons.getView() == null ? null : Singletons.getView().getFrame();
                if (f != null && f.isShowing()) {
                    Thread.sleep(1500);                       // let the home screen finish its first layout
                    return f;
                }
            } catch (RuntimeException ignored) {
                // the view is still being built
            }
            Thread.sleep(100);
        }
        throw new IllegalStateException("Forge's main window never appeared");
    }
}
