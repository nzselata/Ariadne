package forge.azbridge;

import javax.swing.JCheckBoxMenuItem;
import javax.swing.JMenu;

/** The Forge menu's "Agent hints" submenu: one toggle per kind of hint (Hints), saved between sessions. */
public final class HintsMenu {

    private HintsMenu() {
    }

    public static JMenu getMenu() {
        final JMenu menu = new JMenu("Agent hints");
        menu.setToolTipText("What our agent thinks of YOUR choices, from your seat's view (it never sees hidden cards)");
        menu.add(item("Draft pick scores (0-100 on each card's rank badge and in the Ranking column)", Hints.DRAFT));
        menu.add(item("Mulligan advice (win estimates for keep and mulligan)", Hints.MULLIGAN));
        menu.add(item("Play suggestions (your options at priority, scored 0-100)", Hints.PLAY));
        return menu;
    }

    private static JCheckBoxMenuItem item(String label, String kind) {
        final JCheckBoxMenuItem it = new JCheckBoxMenuItem(label, Hints.on(kind));
        it.addActionListener(e -> Hints.set(kind, it.isSelected()));
        return it;
    }
}
