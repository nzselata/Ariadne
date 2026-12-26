package forge.azbridge.web;

import forge.card.MagicColor;
import forge.game.GameEntityView;
import forge.game.GameLogEntry;
import forge.game.GameView;
import forge.game.card.CardView;
import forge.game.card.CounterType;
import forge.game.combat.CombatView;
import forge.game.player.PlayerView;
import forge.game.spellability.StackItemView;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;

import java.util.List;
import java.util.Set;

/**
 * The game as the human may see it, as JSON for the browser.
 *
 * <p>*** EVERY CARD GOES THROUGH {@link #card}, WHICH ASKS FORGE WHETHER THE HUMAN MAY SEE IT. *** A card the
 * human may not see (the opponent's hand, any library, a face-down card they do not control) is written as its id
 * and the public facts of its zone, never its name, text or image. A new field added here must be added inside the
 * visible branch, or it leaks the opponent's hidden cards to anyone who opens the page's network tab.
 */
final class ViewJson {

    private ViewJson() {
    }

    /** Whether the human may see this card's face. Before the human's seat is known, nothing is visible. */
    static boolean visible(CardView cv, WebGuiGame gui) {
        return cv != null && gui.me() != null && gui.mayView(cv);
    }

    static void card(Json.W w, CardView cv, WebGuiGame gui) {
        if (cv == null) {
            w.nul();
            return;
        }
        final boolean vis = visible(cv, gui);
        final ZoneType zone = cv.getZone();
        final boolean publicPlace = zone == ZoneType.Battlefield || zone == ZoneType.Stack || zone == ZoneType.Exile
                || zone == ZoneType.Command;
        if (!vis && !publicPlace) {
            // A hidden card in a hand or a library gets no id either: a card keeps its id across zones, so an id
            // would let the page follow a known card into the opponent's hand or through a shuffle.
            w.obj().kv("hidden", true).endObj();
            return;
        }
        w.obj().kv("id", cv.getId());
        if (zone == ZoneType.Battlefield || zone == ZoneType.Stack || zone == ZoneType.Exile) {
            // public facts of a permanent or a spell, true of a face-down card as of any other
            w.kv("tapped", cv.isTapped()).kv("faceDown", cv.isFaceDown());
            if (cv.getController() != null) {
                w.kv("controller", cv.getController().getId());
            }
        }
        if (!vis) {
            w.kv("hidden", true);
            if (zone == ZoneType.Battlefield && cv.isFaceDown() && cv.getCurrentState() != null) {
                // a face-down permanent's current state IS its face-down 2/2 (or other) state: public
                w.kv("power", cv.getCurrentState().getPower()).kv("toughness", cv.getCurrentState().getToughness());
            }
            w.endObj();
            return;
        }
        final CardView.CardStateView st = cv.getCurrentState();
        w.kv("name", cv.getName());
        if (st != null) {
            w.kv("set", st.getSetCode() == null ? "" : st.getSetCode())
                    .kv("cost", st.getManaCost() == null ? "" : st.getManaCost().toString())
                    .kv("type", st.getType() == null ? "" : st.getType().toString());
            if (st.isCreature() || st.hasPrintedPT()) {
                w.kv("power", st.getPower()).kv("toughness", st.getToughness());
            }
            if (st.isPlaneswalker()) {
                w.kv("loyalty", st.getLoyalty() == null ? "" : st.getLoyalty());
            }
            w.kv("land", st.isLand()).kv("creature", st.isCreature());
        }
        String text = "";
        try {
            text = cv.getText();
        } catch (RuntimeException ignored) {
            // a card's rules text is display only; a card Forge cannot render keeps an empty one
        }
        w.kv("text", text == null ? "" : text);
        w.kv("tapped", cv.isTapped()).kv("sick", cv.isSick()).kv("token", cv.isToken())
                .kv("damage", cv.getDamage()).kv("faceDown", cv.isFaceDown());
        if (cv.getController() != null) {
            w.kv("controller", cv.getController().getId());
        }
        if (cv.getOwner() != null) {
            w.kv("owner", cv.getOwner().getId());
        }
        if (cv.getAttachedTo() != null) {
            w.kv("attachedTo", cv.getAttachedTo().getId());
        }
        counters(w, cv);
        w.kv("selectable", gui.isSelectable(cv)).kv("highlighted", gui.isHighlighted(cv));
        w.endObj();
    }

    private static void counters(Json.W w, GameEntityView e) {
        final com.google.common.collect.Multiset<CounterType> cs = e.getCounters();
        if (cs == null || cs.isEmpty()) {
            return;
        }
        w.key("counters").obj();
        for (com.google.common.collect.Multiset.Entry<CounterType> c : cs.entrySet()) {
            w.kv(c.getElement().toString(), c.getCount());
        }
        w.endObj();
    }

    /** A card outside any game (a pack, a pool, a sideboard): always visible to the human it belongs to. */
    static void paper(Json.W w, PaperCard p) {
        w.obj().kv("name", p.getName()).kv("set", p.getEdition())
                .kv("number", p.getCollectorNumber() == null ? "" : p.getCollectorNumber())
                .kv("rarity", p.getRarity() == null ? "" : p.getRarity().toString());
        final forge.card.CardRules r = p.getRules();
        if (r != null) {
            w.kv("cost", r.getManaCost() == null ? "" : r.getManaCost().toString())
                    .kv("cmc", r.getManaCost() == null ? 0 : r.getManaCost().getCMC())
                    .kv("type", r.getType() == null ? "" : r.getType().toString())
                    .kv("colors", r.getColor() == null ? "" : r.getColor().toString())
                    .kv("land", r.getType() != null && r.getType().isLand())
                    .kv("creature", r.getType() != null && r.getType().isCreature())
                    .kv("text", r.getOracleText() == null ? "" : r.getOracleText());
            if (r.getType() != null && r.getType().isCreature()) {
                w.kv("pt", r.getPower() + "/" + r.getToughness());
            }
        }
        w.endObj();
    }

    /** Log entries sent per view: the page shows the newest; the session log keeps every entry of a finished game. */
    private static final int LOG_SHOWN = 120;

    private static final ZoneType[] SHOWN = {ZoneType.Battlefield, ZoneType.Hand, ZoneType.Graveyard, ZoneType.Exile,
            ZoneType.Command};
    private static final byte[] MANA = {MagicColor.WHITE, MagicColor.BLUE, MagicColor.BLACK, MagicColor.RED,
            MagicColor.GREEN, MagicColor.COLORLESS};
    private static final String[] MANA_KEYS = {"W", "U", "B", "R", "G", "C"};

    /** The whole board, the stack, combat, the prompt and the open dialog, from the human's seat. */
    static void game(Json.W w, GameView gv, WebGuiGame gui) {
        final PlayerView me = gui.me();
        w.obj().kv("turn", gv.getTurn()).kv("phase", gv.getPhase() == null ? "" : gv.getPhase().name())
                .kv("activePlayer", gv.getPlayerTurn() == null ? -1 : gv.getPlayerTurn().getId())
                .kv("me", me == null ? -1 : me.getId()).kv("gameOver", gv.isGameOver())
                .kv("finished", gui.gameFinished);
        if (gv.isGameOver()) {
            w.kv("winner", gv.getWinningPlayerName() == null ? "" : gv.getWinningPlayerName());
        }
        w.key("players").arr();
        for (PlayerView pv : gv.getPlayers()) {
            w.obj().kv("id", pv.getId()).kv("name", pv.getName()).kv("life", pv.getLife())
                    .kv("priority", pv.getHasPriority()).kv("me", pv.equals(me))
                    .kv("libraryCount", pv.getZoneSize(ZoneType.Library)).kv("handCount", pv.getZoneSize(ZoneType.Hand))
                    .kv("highlighted", gui.isHighlighted(pv));
            counters(w, pv);
            w.key("mana").obj();
            for (int i = 0; i < MANA.length; i++) {
                w.kv(MANA_KEYS[i], pv.getMana(MANA[i]));
            }
            w.endObj();
            for (ZoneType z : SHOWN) {
                zone(w, z.name().toLowerCase(), pv.getCards(z), gui);
            }
            final Set<ZoneType> opened = gui.openedZones.get(pv);
            if (opened != null) {
                for (ZoneType z : opened) {
                    if (z == ZoneType.Library || z == ZoneType.Sideboard) {
                        zone(w, z.name().toLowerCase(), pv.getCards(z), gui);
                    }
                }
            }
            w.endObj();
        }
        w.endArr();

        w.key("stack").arr();
        for (StackItemView si : gv.getStack()) {
            // a spell on the stack is public: its text, source and targets
            w.obj().kv("id", si.getId()).kv("text", si.getText() == null ? "" : si.getText())
                    .kv("activator", si.getActivatingPlayer() == null ? -1 : si.getActivatingPlayer().getId());
            w.key("source");
            card(w, si.getSourceCard(), gui);
            w.key("targetCards").arr();
            for (CardView t : si.getTargetCards()) {
                w.num(t.getId());
            }
            w.endArr().key("targetPlayers").arr();
            for (PlayerView t : si.getTargetPlayers()) {
                w.num(t.getId());
            }
            w.endArr().endObj();
        }
        w.endArr();

        w.key("combat").arr();
        final CombatView cb = gv.getCombat();
        if (cb != null) {
            for (CardView a : cb.getAttackers()) {
                final GameEntityView d = cb.getDefender(a);
                w.obj().kv("attacker", a.getId()).kv("defender", d == null ? -1 : d.getId())
                        .kv("defenderName", d == null ? "" : d.getName()).key("blockers").arr();
                // while blockers are being declared Forge holds them as PLANNED blockers (the declared ones are set
                // only when the declaration is confirmed), so a block the player is still choosing is drawn from those
                forge.util.collect.FCollection<CardView> bl = cb.getBlockers(a);
                if (bl == null || bl.isEmpty()) {
                    bl = cb.getPlannedBlockers(a);
                }
                if (bl != null) {
                    for (CardView b : bl) {
                        w.num(b.getId());
                    }
                }
                w.endArr().endObj();
            }
        }
        w.endArr();

        // The log as Forge's own log panel shows it by default (its MEDIUM verbosity: no phase steps, no mana
        // abilities), the newest LOG_SHOWN entries, each with its source card when the human may see that card.
        w.key("log").arr();
        final forge.game.GameLog log = gv.getGameLog();
        if (log != null) {
            // newest first, as getLogEntriesForVerbosity returns them
            final List<GameLogEntry> entries = log.getLogEntriesForVerbosity(forge.game.GameLogVerbosity.MEDIUM);
            for (int i = 0; i < entries.size() && i < LOG_SHOWN; i++) {
                final GameLogEntry e = entries.get(i);
                w.obj().kv("type", e.type().name()).kv("text", e.message());
                if (e.sourceCard() != null && visible(e.sourceCard(), gui)) {
                    w.kv("card", e.sourceCard().getName()).kv("set", e.sourceCard().getCurrentState() == null ? ""
                            : String.valueOf(e.sourceCard().getCurrentState().getSetCode()));
                }
                w.endObj();
            }
        }
        w.endArr();
        w.endObj();
    }

    private static void zone(Json.W w, String name, Iterable<CardView> cards, WebGuiGame gui) {
        w.key(name).arr();
        if (cards != null) {
            for (CardView c : cards) {
                card(w, c, gui);
            }
        }
        w.endArr();
    }
}
