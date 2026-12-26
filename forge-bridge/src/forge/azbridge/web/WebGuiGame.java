package forge.azbridge.web;

import forge.LobbyPlayer;
import forge.deck.CardPool;
import forge.game.GameEntityView;
import forge.game.GameView;
import forge.game.card.CardView;
import forge.game.phase.PhaseType;
import forge.game.player.DelayedReveal;
import forge.game.player.IHasIcon;
import forge.game.player.PlayerView;
import forge.game.spellability.SpellAbilityView;
import forge.game.zone.ZoneType;
import forge.gamemodes.match.AbstractGuiGame;
import forge.gui.interfaces.IGuiGame;
import forge.item.PaperCard;
import forge.localinstance.skin.FSkinProp;
import forge.player.PlayerZoneUpdate;
import forge.player.PlayerZoneUpdates;
import forge.trackable.TrackableCollection;
import forge.util.FSerializableFunction;
import forge.util.ITriggerEvent;

import java.util.ArrayList;
import java.util.Collection;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Forge's match GUI for one human at a browser: the same split Forge's own network play makes
 * (forge.gamemodes.net.server.RemoteClientGuiGame), with the browser in place of a remote Forge client.
 *
 * <p>Forge's human controller drives the game through this object. Calls that only change what the screen shows
 * (prompt, buttons, zones, cards) bump the session's version, and the browser fetches a fresh view of the game
 * from the human's seat ({@link ViewJson}). Calls that need an answer (choices, confirmations, ordering, damage
 * assignment, sideboarding) become a pending DIALOG that blocks the game thread until the browser answers it. The
 * browser's clicks on cards, players and buttons go straight to the human's controller ({@code IGameController}),
 * exactly as a desktop click does.
 *
 * <p>*** WHAT THE BROWSER MAY SEE IS DECIDED HERE, NOT IN THE BROWSER. *** Every card is serialised through
 * {@link #mayView}, Forge's own per-player visibility rule, so a hidden card leaves the server as an id and nothing
 * else. Forge's network play sends whole views and trusts the client to hide them; a browser cannot be trusted that
 * way, because its user can read everything the page receives.
 */
final class WebGuiGame extends AbstractGuiGame {

    /** One question the game thread is blocked on. */
    static final class Dialog {
        final long id;
        final String kind;
        /** The question as JSON (already filtered for visibility). */
        final String payload;
        final java.util.concurrent.CompletableFuture<Map<String, Object>> answer = new java.util.concurrent.CompletableFuture<>();
        final long askedAt = System.currentTimeMillis();

        Dialog(long id, String kind, String payload) {
            this.id = id;
            this.kind = kind;
            this.payload = payload;
        }
    }

    private final PlaySession session;
    private volatile Dialog dialog;
    private long dialogSeq;

    /** The prompt Forge's current input shows, with its two buttons. */
    volatile String promptMessage = "";
    volatile CardView promptCard;
    volatile String button1 = "", button2 = "";
    volatile boolean enable1, enable2;

    /** Zones Forge opened for the human to pick from (a library search, a graveyard target): shown in full. */
    final Map<PlayerView, Set<ZoneType>> openedZones = new ConcurrentHashMap<>();

    /** Phases where the human wants priority, per whose turn it is ({@link #isUiSetToSkipPhase}). */
    // the first-strike damage step gives priority only when first-strike damage was dealt, so its stop costs a click
    // only in such a combat, and lets the tester answer there as the bot can
    final Set<PhaseType> stopsOwn = EnumSet.of(PhaseType.MAIN1, PhaseType.COMBAT_BEGIN,
            PhaseType.COMBAT_DECLARE_ATTACKERS, PhaseType.COMBAT_DECLARE_BLOCKERS, PhaseType.COMBAT_FIRST_STRIKE_DAMAGE,
            PhaseType.MAIN2);
    final Set<PhaseType> stopsOpp = EnumSet.of(PhaseType.COMBAT_BEGIN, PhaseType.COMBAT_DECLARE_ATTACKERS,
            PhaseType.COMBAT_DECLARE_BLOCKERS, PhaseType.COMBAT_FIRST_STRIKE_DAMAGE, PhaseType.END_OF_TURN);

    /** Short notices (Forge's message boxes and error dialogs) the browser shows once. */
    final List<String> notices = java.util.Collections.synchronizedList(new ArrayList<>());

    volatile boolean gameFinished;

    WebGuiGame(PlaySession session) {
        this.session = session;
    }

    /**
     * The tester's player. Forge's set of local players is a plain HashMap key set that the game thread rewrites when a
     * game starts, while a browser's state poll reads it from an HTTP thread: a read that meets the rewrite throws, so
     * it is retried, and a poll still caught mid-change gets null (the view without a seat) rather than an error.
     */
    PlayerView me() {
        for (int tries = 0; tries < 3; tries++) {
            try {
                final java.util.Set<PlayerView> local = getLocalPlayers();
                return local.isEmpty() ? null : local.iterator().next();
            } catch (java.util.ConcurrentModificationException e) {
                Thread.onSpinWait();
            }
        }
        return null;
    }

    Dialog dialog() {
        return dialog;
    }

    private void changed() {
        session.changed();
    }

    // ------------------------------------------------------------------ dialogs

    /**
     * Ask the browser and block the game thread until it answers. A session that ends while the game waits (the
     * tester left, the server stops) gets {@code null}, which every caller below turns into Forge's "no choice".
     */
    private Map<String, Object> ask(String kind, Json.W payload) {
        final Dialog d;
        synchronized (this) {
            d = new Dialog(++dialogSeq, kind, payload.toString());
            dialog = d;
        }
        session.log.event("dialog", w -> w.kv("id", d.id).kv("kind", kind).key("q").raw(d.payload));
        changed();
        try {
            final Map<String, Object> a = d.answer.get();
            session.log.event("answer", w -> w.kv("id", d.id).kv("kind", kind)
                    .kv("ms", System.currentTimeMillis() - d.askedAt).key("a").raw(toJson(a)));
            return a;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return null;
        } catch (java.util.concurrent.ExecutionException e) {
            return null;
        } finally {
            synchronized (this) {
                if (dialog == d) {
                    dialog = null;
                }
            }
            changed();
        }
    }

    /** The browser's answer to the open dialog; false if it names a dialog that is no longer open. */
    boolean answer(long id, Map<String, Object> a) {
        final Dialog d = dialog;
        if (d == null || d.id != id) {
            return false;
        }
        return d.answer.complete(a);
    }

    /** Ends any open dialog with no answer: the session is closing. */
    void abandon() {
        final Dialog d = dialog;
        if (d != null) {
            d.answer.completeExceptionally(new IllegalStateException("session closed"));
        }
    }

    private static String toJson(Object o) {
        final Json.W w = new Json.W();
        write(w, o);
        return w.toString();
    }

    @SuppressWarnings("unchecked")
    private static void write(Json.W w, Object o) {
        if (o == null) {
            w.nul();
        } else if (o instanceof Map<?, ?> m) {
            w.obj();
            for (Map.Entry<?, ?> e : m.entrySet()) {
                w.key(String.valueOf(e.getKey()));
                write(w, e.getValue());
            }
            w.endObj();
        } else if (o instanceof List<?> l) {
            w.arr();
            for (Object x : l) {
                write(w, x);
            }
            w.endArr();
        } else if (o instanceof Number n) {
            w.num(n.doubleValue());
        } else if (o instanceof Boolean b) {
            w.bool(b);
        } else {
            w.str(o.toString());
        }
    }

    private static List<Integer> indices(Map<String, Object> a, String key) {
        final List<Integer> out = new ArrayList<>();
        if (a == null) {
            return out;
        }
        for (Object o : Json.list(a, key)) {
            if (o instanceof Number n) {
                out.add(n.intValue());
            }
        }
        return out;
    }

    /**
     * One option of a choice list: its label, and its card (through {@link ViewJson#card}, which hides what the human
     * may not see). *** A CARD THE HUMAN MAY NOT SEE IS LABELLED AS ONE, WHATEVER LABEL THE CALLER BUILT. *** A
     * caller's label is the card's name (or Forge's display text of it), so writing it unchecked sends a hidden card's
     * name to the page: a library shown for an arrangement once named every card in it.
     */
    private void option(Json.W w, Object o, String label) {
        final boolean hiddenCard = o instanceof CardView cv && !ViewJson.visible(cv, this);
        w.obj().kv("label", hiddenCard ? "Face-down card" : label);
        if (o instanceof CardView cv) {
            w.key("card");
            ViewJson.card(w, cv, this);
        } else if (o instanceof PlayerView pv) {
            w.kv("player", pv.getId());
        }
        w.endObj();
    }

    private String labelOf(Object o) {
        if (o instanceof CardView cv) {
            return ViewJson.visible(cv, this) ? cv.getName() : "Face-down card";
        }
        return String.valueOf(o);
    }

    @Override
    public <T> List<T> getChoices(String message, int min, int max, List<T> choices, List<T> selected,
                                  FSerializableFunction<T, String> display) {
        if (choices == null || choices.isEmpty()) {
            return new ArrayList<>();
        }
        if (min >= choices.size() && max >= choices.size()) {
            return new ArrayList<>(choices);                       // nothing to choose: every option is taken
        }
        final Json.W w = new Json.W().obj().kv("message", message).kv("min", min).kv("max", max).key("options").arr();
        for (T c : choices) {
            option(w, c, display != null ? display.apply(c) : labelOf(c));
        }
        w.endArr().key("selected").arr();
        if (selected != null) {
            for (T s : selected) {
                final int i = choices.indexOf(s);
                if (i >= 0) {
                    w.num(i);
                }
            }
        }
        w.endArr().endObj();
        final Map<String, Object> a = ask("choose", w);
        final List<T> out = new ArrayList<>();
        for (int i : indices(a, "picks")) {
            if (i >= 0 && i < choices.size() && !out.contains(choices.get(i))) {
                out.add(choices.get(i));
            }
        }
        if (a == null && min > 0) {
            out.addAll(choices.subList(0, Math.min(min, choices.size())));
        }
        return out;
    }

    @Override
    public <T> IGuiGame.OrderResult<T> order(String title, String top, int remainingObjectsMin, int remainingObjectsMax,
                                             List<T> sourceChoices, List<T> destChoices, CardView referenceCard,
                                             boolean sideboardingMode, boolean showRememberCheckbox) {
        final List<T> all = new ArrayList<>(sourceChoices);
        if (destChoices != null) {
            all.addAll(destChoices);
        }
        final Json.W w = new Json.W().obj().kv("message", title).kv("top", top == null ? "" : top)
                .kv("min", remainingObjectsMin).kv("max", remainingObjectsMax).key("options").arr();
        for (T c : all) {
            option(w, c, labelOf(c));
        }
        w.endArr().endObj();
        final Map<String, Object> a = ask("order", w);
        final List<Integer> idx = indices(a, "order");
        final List<T> out = new ArrayList<>();
        for (int i : idx) {
            if (i >= 0 && i < all.size() && !out.contains(all.get(i))) {
                out.add(all.get(i));
            }
        }
        if (a == null || (out.size() != all.size() && remainingObjectsMax == 0)) {
            return new IGuiGame.OrderResult<>(all, false);        // an incomplete answer keeps Forge's order
        }
        return new IGuiGame.OrderResult<>(out, false);
    }

    @Override
    public List<PaperCard> sideboard(CardPool sideboard, CardPool main, String message) {
        final List<PaperCard> mainList = new ArrayList<>(main.toFlatList());
        final List<PaperCard> sbList = new ArrayList<>(sideboard.toFlatList());
        final Json.W w = new Json.W().obj().kv("message", message == null ? "" : message).key("main").arr();
        for (PaperCard p : mainList) {
            ViewJson.paper(w, p);
        }
        w.endArr().key("side").arr();
        for (PaperCard p : sbList) {
            ViewJson.paper(w, p);
        }
        w.endArr().kv("kept", session.keepsBoard()).endObj();
        final Map<String, Object> a = ask("sideboard", w);
        if (a == null) {
            return null;                                            // keep the deck as it is
        }
        // the answer names the cards of the new main deck as indices into main ++ side
        final List<PaperCard> all = new ArrayList<>(mainList);
        all.addAll(sbList);
        final List<PaperCard> out = new ArrayList<>();
        final java.util.Set<Integer> used = new java.util.HashSet<>();
        for (int i : indices(a, "main")) {
            if (i >= 0 && i < all.size() && used.add(i)) {
                out.add(all.get(i));
            }
        }
        session.log.event("sideboarded", w2 -> {
            w2.key("main").arr();
            for (PaperCard p : out) {
                w2.str(p.getName());
            }
            w2.endArr();
        });
        // the box on the screen: ticked keeps this board for every later match, unticked goes back to the deck as built
        if (Boolean.TRUE.equals(a.get("keep"))) {
            final List<String> names = new ArrayList<>();
            for (PaperCard p : out) {
                names.add(p.getName());
            }
            session.keepBoard(names);
        } else if (session.keepsBoard()) {
            session.keepBoard(null);
        }
        return out;
    }

    @Override
    public Map<CardView, Integer> assignCombatDamage(CardView attacker, List<CardView> blockers, int damage,
                                                    GameEntityView defender, boolean overrideOrder, boolean maySkip) {
        if (damage <= 0) {
            return java.util.Collections.emptyMap();
        }
        final CardView first = blockers.get(0);
        if (!overrideOrder && !attacker.getCurrentState().hasDeathtouch() && first.getLethalDamage() >= damage) {
            return Map.of(first, damage);                          // as Forge's desktop: nothing to divide
        }
        final Json.W w = new Json.W().obj().kv("damage", damage).kv("maySkip", maySkip)
                .kv("deathtouch", attacker.getCurrentState().hasDeathtouch())
                .kv("trample", attacker.getCurrentState().hasTrample()).key("attacker");
        ViewJson.card(w, attacker, this);
        w.key("blockers").arr();
        for (CardView b : blockers) {
            ViewJson.card(w, b, this);
        }
        w.endArr().kv("defender", defender == null ? "" : defender.toString()).endObj();
        final Map<String, Object> a = ask("damage", w);
        if (a == null) {
            return null;
        }
        if (Boolean.TRUE.equals(a.get("skip")) && maySkip) {
            return null;
        }
        final Map<CardView, Integer> out = new HashMap<>();
        final List<Integer> amounts = indices(a, "amounts");      // per blocker, in order, then the defender
        int total = 0;
        for (int i = 0; i < blockers.size() && i < amounts.size(); i++) {
            out.put(blockers.get(i), Math.max(0, amounts.get(i)));
            total += Math.max(0, amounts.get(i));
        }
        if (amounts.size() > blockers.size() && defender != null) {
            out.put(null, Math.max(0, amounts.get(blockers.size())));
            total += Math.max(0, amounts.get(blockers.size()));
        }
        if (total != damage) {
            // an assignment that does not add up: lethal damage down the order, the rest to the last blocker
            out.clear();
            int left = damage;
            for (int i = 0; i < blockers.size(); i++) {
                final int give = i == blockers.size() - 1 ? left : Math.min(left, Math.max(0, blockers.get(i).getLethalDamage()));
                out.put(blockers.get(i), give);
                left -= give;
            }
        }
        return out;
    }

    @Override
    public Map<Object, Integer> assignGenericAmount(CardView effectSource, Map<Object, Integer> targets, int amount,
                                                   boolean atLeastOne, String amountLabel) {
        if (amount <= 0 || targets.isEmpty()) {
            return java.util.Collections.emptyMap();
        }
        final List<Object> keys = new ArrayList<>(targets.keySet());
        final Json.W w = new Json.W().obj().kv("amount", amount).kv("atLeastOne", atLeastOne)
                .kv("label", amountLabel == null ? "" : amountLabel).key("targets").arr();
        for (Object k : keys) {
            option(w, k, labelOf(k));
        }
        w.endArr().endObj();
        final Map<String, Object> a = ask("divide", w);
        final List<Integer> amounts = indices(a, "amounts");
        final Map<Object, Integer> out = new LinkedHashMap<>();
        int total = 0;
        for (int i = 0; i < keys.size(); i++) {
            final int v = i < amounts.size() ? Math.max(0, amounts.get(i)) : 0;
            out.put(keys.get(i), v);
            total += v;
        }
        if (total != amount || (atLeastOne && out.containsValue(0))) {
            out.clear();                                            // spread evenly, the remainder to the first
            final int each = amount / keys.size();
            for (Object k : keys) {
                out.put(k, each);
            }
            out.merge(keys.get(0), amount - each * keys.size(), Integer::sum);
        }
        return out;
    }

    @Override
    public GameEntityView chooseSingleEntityForEffect(String title, List<? extends GameEntityView> optionList,
                                                      DelayedReveal delayedReveal, boolean isOptional) {
        if (optionList == null || optionList.isEmpty()) {
            return null;
        }
        final List<GameEntityView> picks = chooseEntities(title, optionList, isOptional ? 0 : 1, 1, delayedReveal);
        return picks.isEmpty() ? (isOptional ? null : optionList.get(0)) : picks.get(0);
    }

    @Override
    public List<GameEntityView> chooseEntitiesForEffect(String title, List<? extends GameEntityView> optionList, int min,
                                                        int max, DelayedReveal delayedReveal) {
        return chooseEntities(title, optionList, min, max, delayedReveal);
    }

    private List<GameEntityView> chooseEntities(String title, List<? extends GameEntityView> optionList, int min, int max,
                                                DelayedReveal delayedReveal) {
        final Json.W w = new Json.W().obj().kv("message", title).kv("min", min).kv("max", max);
        if (delayedReveal != null) {
            w.key("revealed").arr();
            for (CardView c : delayedReveal.getCards()) {
                ViewJson.card(w, c, this);
            }
            w.endArr();
        }
        w.key("options").arr();
        for (GameEntityView e : optionList) {
            option(w, e, labelOf(e));
        }
        w.endArr().endObj();
        final Map<String, Object> a = ask("choose", w);
        final List<GameEntityView> out = new ArrayList<>();
        for (int i : indices(a, "picks")) {
            if (i >= 0 && i < optionList.size() && !out.contains(optionList.get(i))) {
                out.add(optionList.get(i));
            }
        }
        if (a == null && min > 0) {
            out.addAll(optionList.subList(0, Math.min(min, optionList.size())));
        }
        return out;
    }

    /**
     * Forge asks the human to rearrange some of a list (usually a library) while showing all of it. Only the cards
     * Forge marks MANIPULABLE are shown and ordered; every other card keeps its place, and the ordered ones go back
     * into the places the manipulable cards held. (The server turns off Forge's "select from card displays", so scry
     * and similar effects ask with their own bottom-then-top dialogs and rarely reach this.)
     */
    @Override
    public List<CardView> manipulateCardList(String title, Iterable<CardView> cards, Iterable<CardView> manipulable,
                                             boolean toTop, boolean toBottom, boolean toAnywhere) {
        final List<CardView> all = new ArrayList<>();
        cards.forEach(all::add);
        final List<CardView> movable = new ArrayList<>();
        if (manipulable != null) {
            manipulable.forEach(c -> {
                if (all.contains(c)) {
                    movable.add(c);
                }
            });
        }
        if (movable.size() < 2) {
            return all;                                     // nothing to order
        }
        final Json.W w = new Json.W().obj().kv("message", title).kv("min", movable.size()).kv("max", movable.size())
                .key("options").arr();
        for (CardView c : movable) {
            option(w, c, labelOf(c));
        }
        w.endArr().endObj();
        final Map<String, Object> a = ask("order", w);
        final List<CardView> ordered = new ArrayList<>();
        for (int i : indices(a, "order")) {
            if (i >= 0 && i < movable.size() && !ordered.contains(movable.get(i))) {
                ordered.add(movable.get(i));
            }
        }
        if (ordered.size() != movable.size()) {
            return all;
        }
        final List<CardView> out = new ArrayList<>(all);
        int next = 0;
        for (int i = 0; i < out.size(); i++) {
            if (movable.contains(out.get(i))) {
                out.set(i, ordered.get(next++));
            }
        }
        return out;
    }

    @Override
    public SpellAbilityView getAbilityToPlay(CardView hostCard, List<SpellAbilityView> abilities, ITriggerEvent triggerEvent) {
        if (abilities == null || abilities.isEmpty()) {
            return null;
        }
        if (abilities.size() == 1) {
            return abilities.get(0);
        }
        final Json.W w = new Json.W().obj().kv("message", "Which ability of " + hostCard.getName() + "?")
                .kv("min", 0).kv("max", 1).key("options").arr();
        for (SpellAbilityView sa : abilities) {
            option(w, sa, sa.toString());
        }
        w.endArr().endObj();
        final List<Integer> picks = indices(ask("choose", w), "picks");
        return picks.isEmpty() || picks.get(0) < 0 || picks.get(0) >= abilities.size() ? null : abilities.get(picks.get(0));
    }

    @Override
    public boolean confirm(CardView c, String question, boolean defaultIsYes, List<String> options) {
        final List<String> opts = options == null || options.size() < 2 ? List.of("Yes", "No") : options;
        final Json.W w = new Json.W().obj().kv("message", question).key("options").arr();
        for (String o : opts) {
            w.obj().kv("label", o).endObj();
        }
        w.endArr();
        if (c != null) {
            w.key("card");
            ViewJson.card(w, c, this);
        }
        w.endObj();
        final Map<String, Object> a = ask("confirm", w);
        return a == null ? defaultIsYes : Json.integer(a, "index", defaultIsYes ? 0 : 1) == 0;
    }

    @Override
    public boolean showConfirmDialog(String message, String title, String yesButtonText, String noButtonText,
                                     boolean defaultYes) {
        final Json.W w = new Json.W().obj().kv("message", (title == null ? "" : title + ": ") + message).key("options").arr()
                .obj().kv("label", yesButtonText == null ? "Yes" : yesButtonText).endObj()
                .obj().kv("label", noButtonText == null ? "No" : noButtonText).endObj().endArr().endObj();
        final Map<String, Object> a = ask("confirm", w);
        return a == null ? defaultYes : Json.integer(a, "index", defaultYes ? 0 : 1) == 0;
    }

    @Override
    public int showOptionDialog(String message, String title, FSkinProp icon, List<String> options, int defaultOption) {
        final Json.W w = new Json.W().obj().kv("message", (title == null ? "" : title + ": ") + message).key("options").arr();
        for (String o : options) {
            w.obj().kv("label", o).endObj();
        }
        w.endArr().endObj();
        final Map<String, Object> a = ask("confirm", w);
        final int i = a == null ? defaultOption : Json.integer(a, "index", defaultOption);
        return i >= 0 && i < options.size() ? i : defaultOption;
    }

    @Override
    public String showInputDialog(String message, String title, FSkinProp icon, String initialInput,
                                  List<String> inputOptions, boolean isNumeric) {
        final Json.W w = new Json.W().obj().kv("message", (title == null ? "" : title + ": ") + message)
                .kv("initial", initialInput == null ? "" : initialInput).kv("numeric", isNumeric);
        if (inputOptions != null) {
            w.key("options").arr();
            for (String o : inputOptions) {
                w.obj().kv("label", o).endObj();
            }
            w.endArr();
        }
        w.endObj();
        final Map<String, Object> a = ask("input", w);
        return a == null ? null : Json.str(a, "value", null);
    }

    // ------------------------------------------------------------------ notices and prompt

    @Override
    public void message(String message, String title) {
        notices.add((title == null || title.isBlank() ? "" : title + ": ") + message);
        changed();
    }

    @Override
    public void showErrorDialog(String message, String title) {
        message(message, title);
    }

    @Override
    public void showPromptMessage(PlayerView playerView, String message, CardView card) {
        promptMessage = message == null ? "" : message;
        promptCard = card;
        changed();
    }

    @Override
    public void updateButtons(PlayerView owner, String label1, String label2, boolean enable1, boolean enable2,
                              boolean focus1) {
        button1 = label1 == null ? "" : label1;
        button2 = label2 == null ? "" : label2;
        this.enable1 = enable1;
        this.enable2 = enable2;
        changed();
    }

    /**
     * Whether an input of the human's is waiting for them now. The prompt and buttons alone cannot say: when an input
     * stops, Forge leaves them on screen until its "waiting for opponent" timer replaces them, so for a moment a
     * finished prompt still looks live.
     */
    boolean awaitingInput() {
        return getGameController() instanceof forge.player.PlayerControllerHuman h && h.getInputQueue().getInput() != null;
    }

    @Override
    public void flashIncorrectAction() {
        notices.add("That action is not allowed now.");
        changed();
    }

    @Override
    public void alertUser() {
        changed();
    }

    @Override
    public void finishGame() {
        gameFinished = true;
        changed();
    }

    @Override
    public void afterGameEnd() {
        super.afterGameEnd();
        gameFinished = true;
        changed();
    }

    // ------------------------------------------------------------------ zones

    @Override
    public Iterable<PlayerZoneUpdate> tempShowZones(PlayerView controller, Iterable<PlayerZoneUpdate> zonesToUpdate) {
        for (PlayerZoneUpdate u : zonesToUpdate) {
            openedZones.computeIfAbsent(u.getPlayer(), k -> java.util.concurrent.ConcurrentHashMap.newKeySet())
                    .addAll(u.getZones());
        }
        changed();
        return zonesToUpdate;
    }

    @Override
    public void hideZones(PlayerView controller, Iterable<PlayerZoneUpdate> zonesToUpdate) {
        if (zonesToUpdate == null) {
            return;
        }
        for (PlayerZoneUpdate u : zonesToUpdate) {
            final Set<ZoneType> s = openedZones.get(u.getPlayer());
            if (s != null) {
                s.removeAll(u.getZones());
            }
        }
        changed();
    }

    @Override
    public PlayerZoneUpdates openZones(PlayerView controller, Collection<ZoneType> zones, Map<PlayerView, Object> players,
                                       boolean backupLastZones) {
        final PlayerZoneUpdates updates = new PlayerZoneUpdates();
        for (PlayerView pv : players.keySet()) {
            for (ZoneType z : zones) {
                if (z != ZoneType.Battlefield && z != ZoneType.Hand && z != ZoneType.Stack) {
                    updates.add(new PlayerZoneUpdate(pv, z));
                }
            }
        }
        tempShowZones(controller, updates);
        return updates;
    }

    @Override
    public void restoreOldZones(PlayerView playerView, PlayerZoneUpdates playerZoneUpdates) {
        hideZones(playerView, playerZoneUpdates);
    }

    @Override
    public boolean isUiSetToSkipPhase(PlayerView playerTurn, PhaseType phase) {
        final PlayerView me = me();
        final boolean mine = me != null && me.equals(playerTurn);
        return !(mine ? stopsOwn : stopsOpp).contains(phase);
    }

    // ------------------------------------------------------------------ view updates: the browser re-reads the view

    @Override
    public void setGameView(GameView gameView) {
        super.setGameView(gameView);
        changed();
    }

    @Override
    public void openView(TrackableCollection<PlayerView> myPlayers) {
        gameFinished = false;
        openedZones.clear();
        changed();
    }

    @Override
    protected void updateCurrentPlayer(PlayerView player) {
        changed();
    }

    @Override
    public void updatePhase(boolean saveState) {
        changed();
    }

    @Override
    public void updateTurn(PlayerView player) {
        changed();
    }

    @Override
    public void updatePlayerControl() {
        changed();
    }

    @Override
    public void updateStack() {
        changed();
    }

    @Override
    public void updateZones(Iterable<forge.player.PlayerZoneUpdate> zonesToUpdate) {
        changed();
    }

    @Override
    public void updateCards(Iterable<CardView> cards) {
        changed();
    }

    @Override
    public void updateManaPool(Iterable<PlayerView> manaPoolUpdate) {
        changed();
    }

    @Override
    public void updateLives(Iterable<PlayerView> livesUpdate) {
        changed();
    }

    @Override
    public void updateShards(Iterable<PlayerView> shardsUpdate) {
        changed();
    }

    @Override
    public void setSelectables(Iterable<CardView> cards, int min, int max) {
        super.setSelectables(cards, min, max);
        changed();
    }

    @Override
    public void clearSelectables() {
        super.clearSelectables();
        changed();
    }

    @Override
    public void setHighlighted(Iterable<GameEntityView> entities, boolean value) {
        super.setHighlighted(entities, value);
        changed();
    }

    /** Forge's attack and block inputs change the game's Combat with each click and then call this, but the GameView's
     * copy of combat (what the browser draws arrows from) is refreshed only when a combat step begins or ends, so
     * without this a declaration shows no lines until it is confirmed. Refreshed only while such an input waits: the
     * game thread is parked then, so the Combat cannot change under the copy; at any other time Forge's own refresh
     * points already cover it. */
    @Override
    public void showCombat() {
        if (getGameController() instanceof forge.player.PlayerControllerHuman h) {
            final Object in = h.getInputQueue().getInput();
            if (in instanceof forge.gamemodes.match.input.InputAttack || in instanceof forge.gamemodes.match.input.InputBlock) {
                h.getGame().updateCombatForView();
            }
        }
        changed();
    }

    @Override
    public void showManaPool(PlayerView player) {
    }

    @Override
    public void hideManaPool(PlayerView player) {
    }

    @Override
    public void enableOverlay() {
    }

    @Override
    public void disableOverlay() {
    }

    @Override
    public forge.game.GameState getGamestate() {
        return null;
    }

    @Override
    public void setPanelSelection(CardView hostCard) {
    }

    @Override
    public void setCard(CardView card) {
    }

    @Override
    public void setPlayerAvatar(LobbyPlayer player, IHasIcon ihi) {
    }
}
