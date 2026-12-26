package forge.azbridge;

import forge.deck.Deck;
import forge.deck.io.DeckSerializer;
import forge.game.Game;
import forge.game.GameState;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * What do the pilot's heads make of a HAND-WRITTEN game state?
 *
 * <p>Each state is a file in Forge's own game-state format (the one its puzzles and dev mode use): {@code p0life=9},
 * {@code p0battlefield=Drudge Skeletons|Tapped;Swamp;Swamp}, {@code p1battlefield=Elite Vanguard|Attacking},
 * {@code activeplayer=p1}, {@code activephase=COMBAT_DECLARE_BLOCKERS}, {@code turn=9}, hands, graveyards, counters,
 * attachments. Seat 0 is p0 (or "human"), seat 1 is p1 ("ai"). A game is started with the two decks and the state is
 * applied by Forge's start-game hook, after the mulligans and before the first turn -- where puzzle mode applies its
 * own. Every zone the file leaves out is emptied by Forge, except the LIBRARIES: a library the file does not give is
 * filled from that seat's deck less the cards the file places elsewhere, shuffled with the probe's seed, because the
 * encoder reads the library (ours as its contents, the opponent's as the estimate).
 *
 * <p>Printed: the board as applied (to check the file did what was meant), then each seat's value by the policy net's
 * value head and by the solver's value net, read through the encoder the pilot plays with -- right after the state is
 * applied and again at each of the next {@code --decisions} decisions, which play on as the pilot would (blocks
 * and attacks by the combat solver; -Daz.trace=tracenet:TEXT shows the policy's option probabilities), then the game is stopped.
 *
 * <p>Program arguments (ToolArgs, printed at start): --state=a.txt[;b.txt...], --decks=d0.dck;d1.dck, --seed
 * (default 1), --decisions (default 3), --forge (Forge's AI plays seat 1, as in an eval), --type (the decision type the
 * state is encoded as for the readout right after applying it; default "spell", the type the solver values its
 * post-combat boards with), --discard=N (right after applying: the hand solver discards N of seat 0's hand, every
 * option printed with its value -- the discard a looter or a discard effect would make), --force=TEXT, --handoverlay.
 * The pilot comes from its directory (-Daz.pilot), as every entry point that plays it reads it.
 *
 * <p>*** EDITS (--edits=OUT --deals=DEALS): what is a land, a creature, a card or a life point worth to the judge? ***
 * Instead of state files, plays each deal of DEALS (tools/calibration_deals' deals.tsv: the deck on the play, the deck on
 * the draw, the seed) with the pilot on both seats. At every --every-th main-phase spell decision a seat makes in its own
 * turn with the stack empty, the position is copied with what that seat cannot see hidden (CopyProbe), and the judge values the copy as it is
 * and after each edit, made with Forge's own actions: a land from the hand played (only while the turn's land drop is
 * unused, and counted as it), a vanilla 2/2 (Grizzly Bears, not summoning sick) added to the seat's side or the
 * opponent's, one life off the seat or the opponent, a non-land card of the hand discarded, a card drawn. An edit that
 * does not apply to the position is NaN. One row per position, flushed, with the board's counts and the live value
 * beside the copy's (a copy that values differently from the live game is a copy fault, visible in the row); a deal is
 * done at its #END line, and a resumed run skips the deals it finished. Summarised by tools/state_probe --edits-summary.
 */
final class StateProbe {
    /** The probe of the game in progress, read by {@link NetAgent} at each decision; null outside this tool. */
    static volatile StateProbe ACTIVE;

    private final String name;
    private final NetAgent agent;
    private final int maxDecisions;
    private volatile boolean applied;
    private int seen;

    private StateProbe(String name, NetAgent agent, int maxDecisions) {
        this.name = name;
        this.agent = agent;
        this.maxDecisions = maxDecisions;
    }

    public static void main(String[] args) throws Exception {
        System.out.println(AzFlags.describe());   // what this run resolved every switch to
        final ToolArgs ta = ToolArgs.parse("stateprobe", args, "state", "decks", "seed", "decisions", "forge", "type",
                "discard", "force", "handoverlay", "edits", "deals", "every", "games");
        if (!ta.str("edits", "").isEmpty()) {
            System.out.println(ta.describe());
            JvmCheck.require();
            ForgeRuntime.ensureForge();
            editsRun(ta.str("edits", ""), ta.need("deals"), ta.i("every", 3), ta.i("games", 1000000));
            System.exit(0);
        }
        final String[] deckPaths = ta.need("decks").split(";");
        final long seed = ta.l("seed", 1L);
        final int maxDec = ta.i("decisions", 3);
        final boolean forgeSeat1 = Boolean.parseBoolean(ta.str("forge", "false"));
        final String type = ta.str("type", "spell");
        final String stateFiles = ta.need("state");
        final int nDiscard = ta.i("discard", 0);
        FORCE = ta.str("force", "").toLowerCase(java.util.Locale.ROOT);
        HAND_OVERLAY = ta.str("handoverlay", "");
        System.out.println(ta.describe());
        JvmCheck.require();
        ForgeRuntime.ensureForge();
        final DraftPilot pilot = DraftPilot.load();
        if (pilot == null) {
            throw new IllegalArgumentException("no pilot: pass -Daz.pilot=<dir> with a pilot.bin");
        }
        if (deckPaths.length != 2) {
            throw new IllegalArgumentException("--decks=<seat 0 .dck>;<seat 1 .dck>");
        }
        final Deck d0 = DeckSerializer.fromFile(new File(deckPaths[0]));
        final Deck d1 = DeckSerializer.fromFile(new File(deckPaths[1]));
        final NetAgent agent = pilot.agent(d0, d1);
        for (String file : stateFiles.split(";")) {
            if (file.isBlank()) {
                continue;
            }
            final List<String> lines = withLibraries(Files.readAllLines(Paths.get(file), StandardCharsets.UTF_8),
                    new Deck[]{d0, d1}, seed);
            final StateProbe probe = new StateProbe(Paths.get(file).getFileName().toString(), agent, maxDec);
            final Applier state = new Applier();
            state.parse(lines);
            GameSession.START_HOOK = game -> {
                state.applyNow(game);
                probe.applied = true;
                System.out.println("=== STATE " + probe.name + " applied: turn " + game.getPhaseHandler().getTurn()
                        + ", " + game.getPhaseHandler().getPhase() + ", active " + game.getPhaseHandler().getPlayerTurn());
                for (Player p : game.getRegisteredPlayers()) {
                    System.out.println("  " + board(game, p));
                }
                probe.values(game, "applied", type);
                if (nDiscard > 0) {
                    final Player p0 = game.getRegisteredPlayers().get(0);
                    final List<Card> hand = new ArrayList<>(p0.getCardsIn(ZoneType.Hand));
                    System.out.println("  DISCARD " + nDiscard + " of seat 0's hand " + names(hand) + ":");
                    HandSolver.TRACE.set(Boolean.TRUE);
                    try {
                        final List<Card> pick = HandSolver.chooseDiscard(agent, game, p0, 0, hand, nDiscard, nDiscard);
                        System.out.println("  DISCARD CHOICE: " + (pick == null ? "none (the solver declined)" : names(pick)));
                    } finally {
                        HandSolver.TRACE.set(Boolean.FALSE);
                    }
                }
                System.out.flush();
            };
            ACTIVE = probe;
            final GameSession s = pilot.start("probe-" + probe.name, d0, d1, new boolean[]{false, forgeSeat1}, seed,
                    null, null);
            try {
                s.awaitGameOver(120_000);
            } finally {
                ACTIVE = null;
                GameSession.START_HOOK = null;
                s.close();
            }
            if (!probe.applied) {
                System.out.println("=== STATE " + probe.name + ": NEVER APPLIED (the game ended before its first turn)");
            }
            System.out.flush();
        }
        System.out.print(Ambush.report());
        System.out.print(DefenderTokens.readout());
        System.out.print(CombatSolver.gangReadout());
        System.out.print(NetAgent.eotRuleReadout());
        System.out.print(NetAgent.pwMain2Readout());
        System.out.print(NetAgent.sorcMain2Readout());
        System.out.print(NetAgent.harmVetoReadout());
        System.out.print(NetAgent.sacVetoReadout());
        System.out.print(CombatTricks.stackReadout());
        if (GpuClient.ON) {
            System.out.println(GpuClient.readout());
        }
        System.out.println("  ZONE COLLAPSE: " + ZoneEncode.COLLAPSED_ZONES.sum() + " zones collapsed ("
                + ZoneEncode.COLLAPSED_CARDS.sum() + " cards)");
        System.out.flush();
        System.exit(0);
    }

    /**
     * *** APPLIED ON THIS THREAD, NOT THROUGH {@code GameState.applyToGame}. *** That hands the work to Forge's game
     * thread when the caller is not one, and our games run on GameSession's own thread, which Forge does not recognise:
     * the state then landed asynchronously, after the readout and concurrently with the game. The start-game hook already
     * runs on the game's thread, so the on-thread body is called directly.
     */
    private static final class Applier extends GameState {
        void applyNow(Game g) {
            applyGameOnThread(g);
        }
    }

    /** At each decision after the state is set: the decider, both seats' values; the game stops after the last. */
    /** Diagnostic: the mana cost Forge's test payment solves, and the sources it would use. */
    private static String payTrace(forge.game.spellability.SpellAbility sa, Player p) {
        try {
            final forge.game.mana.ManaCostBeingPaid c = forge.ai.ComputerUtilMana.calculateManaCost(sa.getPayCosts(), sa, p,
                    true, 0, false);
            final forge.game.card.CardCollection src = forge.ai.ComputerUtilMana.getManaSourcesToPayCost(
                    forge.ai.ComputerUtilMana.calculateManaCost(sa.getPayCosts(), sa, p, true, 0, false), sa, p, false);
            return " | test cost " + c + " sources " + (src == null ? "null" : names(src));
        } catch (RuntimeException e) {
            Failures.fail("StateProbe.payTrace", e);
            return " | payTrace threw " + e;
        }
    }

    /** EDITS mode: the rows file, the deal being played, the sampling period and the decisions counted so far. */
    private java.io.PrintWriter edits;
    private String deal;
    private long dealSeed;
    private int every;
    private int eligible;

    static final String[] EDITS = {"land", "bears_me", "bears_opp", "life_me", "life_opp", "discard_me", "draw_me"};

    private static void editsRun(String out, String dealsPath, int every, int maxGames) throws Exception {
        final DraftPilot pilot = DraftPilot.load();
        if (pilot == null) {
            throw new IllegalArgumentException("no pilot: pass -Daz.pilot=<dir> with a pilot.bin and a solver value net");
        }
        final java.nio.file.Path outP = Paths.get(out);
        final java.util.Set<String> done = new java.util.HashSet<>();
        final boolean fresh = !Files.exists(outP);
        if (!fresh) {
            for (String l : Files.readAllLines(outP, StandardCharsets.UTF_8)) {
                if (l.startsWith("#END\t")) {
                    done.add(l.split("\t")[1]);
                }
            }
        }
        System.out.println("EDITS: " + out + (fresh ? " (new)" : " resuming, " + done.size() + " deals done")
                + ", every " + every + " eligible decisions, deals " + dealsPath);
        try (java.io.PrintWriter w = new java.io.PrintWriter(new java.io.OutputStreamWriter(
                new java.io.FileOutputStream(outP.toFile(), true), StandardCharsets.UTF_8))) {
            if (fresh) {
                w.println("deal\tturn\tphase\tseat\tlife\topp_life\thand\topp_hand\tcreatures\topp_creatures\tlands"
                        + "\topp_lands\tland_in_hand\tv_live\tv_copy\tv_base\tv_" + String.join("\tv_", EDITS));
                w.flush();
            }
            int played = 0;
            final List<String> lines = Files.readAllLines(Paths.get(dealsPath), StandardCharsets.UTF_8);
            for (String l : lines.subList(1, lines.size())) {
                final String[] f = l.split("\t");
                if (f.length < 5 || done.contains(f[0])) {
                    continue;
                }
                if (played++ >= maxGames) {
                    break;
                }
                final Deck d0 = DeckSerializer.fromFile(new File(f[2]));
                final Deck d1 = DeckSerializer.fromFile(new File(f[3]));
                final long seed = Long.parseLong(f[4]);
                final NetAgent agent = pilot.agent(d0, d1);
                final StateProbe probe = new StateProbe("edits-" + f[0], agent, Integer.MAX_VALUE);
                probe.applied = true;
                probe.edits = w;
                probe.deal = f[0];
                probe.dealSeed = seed;
                probe.every = Math.max(1, every);
                ACTIVE = probe;
                final GameSession s = pilot.start("edits-" + f[0], d0, d1, new boolean[]{false, false}, seed, null, null);
                try {
                    s.awaitGameOver(600_000);
                } finally {
                    ACTIVE = null;
                    s.close();
                }
                w.println("#END\t" + f[0]);
                w.flush();
                System.out.println("EDITS deal " + f[0] + " done (" + played + " this run)");
                System.out.flush();
            }
        }
    }

    /** One sampled position: the board's counts, the live and copy values, then the judge's value after each edit. */
    private void editRow(Game g, int seat, String type) {
        final forge.game.phase.PhaseType ph = g.getPhaseHandler().getPhase();
        final Player me = g.getRegisteredPlayers().get(seat);
        // an empty stack only: CopyProbe's plain copy does not carry a pending trigger faithfully (the copy then values
        // differently from the live game), and the question is the main-phase position, not a trigger's resolution
        if (!"spell".equals(type) || !g.getPhaseHandler().isPlayerTurn(me) || !g.getStack().isEmpty()
                || (ph != forge.game.phase.PhaseType.MAIN1 && ph != forge.game.phase.PhaseType.MAIN2)) {
            return;
        }
        if (eligible++ % every != 0) {
            return;
        }
        final Player opp = g.getRegisteredPlayers().get(1 - seat);
        final float vLive = agent.valuer().probeValues(g, seat, type)[1];
        final StringBuilder row = new StringBuilder();
        row.append(deal).append('\t').append(g.getPhaseHandler().getTurn()).append('\t').append(ph).append('\t')
                .append(seat).append('\t').append(me.getLife()).append('\t').append(opp.getLife()).append('\t')
                .append(me.getCardsIn(ZoneType.Hand).size()).append('\t').append(opp.getCardsIn(ZoneType.Hand).size())
                .append('\t').append(me.getCreaturesInPlay().size()).append('\t').append(opp.getCreaturesInPlay().size())
                .append('\t').append(me.getLandsInPlay().size()).append('\t').append(opp.getLandsInPlay().size())
                .append('\t').append(firstLand(me) != null ? 1 : 0).append('\t').append(vLive);
        final float vCopy = editValue(g, me, seat, type, null, false);
        if (Math.abs(vCopy - vLive) > 1e-3) {
            // *** A COPY THAT VALUES DIFFERENTLY FROM THE LIVE GAME IS A COPY FAULT: said loudly, with both boards. ***
            System.out.println("EDITS COPY MISMATCH deal " + deal + " turn " + g.getPhaseHandler().getTurn() + " seat "
                    + seat + ": live " + vLive + " copy " + vCopy + " | stack " + g.getStack().size());
            final CopyProbe.Saved saved = CopyProbe.save();
            try {
                CopyProbe.simulate();
                CopyProbe.seed(dealSeed * 7919 + eligible);
                final CopyProbe.Copy c = CopyProbe.copy(g, me);
                for (int k = 0; k < 2; k++) {
                    System.out.println("  live " + board(g, g.getRegisteredPlayers().get(k)) + " | " + zones(g.getRegisteredPlayers().get(k)));
                    System.out.println("  copy " + board(c.game, c.game.getRegisteredPlayers().get(k)) + " | " + zones(c.game.getRegisteredPlayers().get(k)));
                }
            } finally {
                saved.restore();
            }
        }
        row.append('\t').append(vCopy);
        row.append('\t').append(editValue(g, me, seat, type, null));
        for (String e : EDITS) {
            row.append('\t').append(editValue(g, me, seat, type, e));
        }
        edits.println(row);
        edits.flush();
    }

    /** Every card a player has outside the library, with its counters, for the copy-mismatch print. */
    private static String zones(Player p) {
        final StringBuilder sb = new StringBuilder();
        for (ZoneType z : new ZoneType[]{ZoneType.Hand, ZoneType.Graveyard, ZoneType.Exile, ZoneType.Command}) {
            sb.append(z).append('[');
            for (Card c : p.getCardsIn(z)) {
                sb.append(c.getName()).append(c.getCounters().isEmpty() ? "" : String.valueOf(c.getCounters())).append(';');
            }
            sb.append("] ");
        }
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (!c.getCounters().isEmpty() || c.isSick() || c.getDamage() > 0) {
                sb.append(c.getName()).append(c.getCounters()).append(c.isSick() ? " sick" : "")
                        .append(c.getDamage() > 0 ? " dmg" + c.getDamage() : "").append("; ");
            }
        }
        return sb.toString();
    }

    private static Card firstLand(Player p) {
        for (Card c : p.getCardsIn(ZoneType.Hand)) {
            if (c.isLand()) {
                return c;
            }
        }
        return null;
    }

    /**
     * The judge's value of a hidden copy of {@code g} after {@code edit} (null: none), from {@code seat}'s side; NaN when
     * the edit does not apply. The live game's generator and simulating flag are put back (CopyProbe).
     */
    private float editValue(Game g, Player liveMe, int seat, String type, String edit) {
        return editValue(g, liveMe, seat, type, edit, true);
    }

    /** As above; {@code hide} false values the copy with nothing hidden (the copy-fidelity column v_copy). */
    private float editValue(Game g, Player liveMe, int seat, String type, String edit, boolean hide) {
        final CopyProbe.Saved saved = CopyProbe.save();
        try {
            CopyProbe.simulate();
            CopyProbe.seed(dealSeed * 7919 + eligible);
            final CopyProbe.Copy c = CopyProbe.copy(g, liveMe);
            if (!(liveMe.getController() instanceof ExternalController ctl)) {
                throw new IllegalStateException("edits: seat " + seat + " is not the pilot's");
            }
            if (hide) {
                CopyProbe.hide(ctl, agent, g, liveMe, c);
            }
            final Player me = c.me;
            final Player opp = c.game.getRegisteredPlayers().get(1 - seat);
            if (edit != null && !applyEdit(c.game, me, opp, edit)) {
                return Float.NaN;
            }
            c.game.getAction().checkStaticAbilities();
            return agent.valuer().probeValues(c.game, seat, type)[1];
        } finally {
            saved.restore();
        }
    }

    /** One edit on the copy with Forge's own actions; false when it does not apply to this position. */
    private static boolean applyEdit(Game game, Player me, Player opp, String edit) {
        switch (edit) {
            case "land": {
                final Card land = firstLand(me);
                if (land == null || me.getLandsPlayedThisTurn() > 0) {
                    return false;
                }
                game.getAction().moveToPlay(land, null, null);
                me.addLandPlayedThisTurn();
                return true;
            }
            case "bears_me":
            case "bears_opp": {
                final Player owner = edit.equals("bears_me") ? me : opp;
                final PaperCard pc = forge.StaticData.instance().getCommonCards().getCard("Grizzly Bears");
                if (pc == null) {
                    throw new IllegalStateException("edits: Forge has no Grizzly Bears");
                }
                final Card b = forge.game.card.CardFactory.getCard(pc, owner, game);
                game.getAction().moveToPlay(b, null, null);
                b.setSickness(false);
                return true;
            }
            case "life_me":
            case "life_opp": {
                final Player p = edit.equals("life_me") ? me : opp;
                if (p.getLife() <= 1) {
                    return false;
                }
                p.setLife(p.getLife() - 1, null);
                return true;
            }
            case "discard_me": {
                Card pick = null;
                for (Card c : me.getCardsIn(ZoneType.Hand)) {
                    if (!c.isLand() && (pick == null || c.getId() < pick.getId())) {
                        pick = c;
                    }
                }
                if (pick == null) {
                    return false;
                }
                game.getAction().moveToGraveyard(pick, null, null);
                return true;
            }
            case "draw_me": {
                if (me.getCardsIn(ZoneType.Library).isEmpty()) {
                    return false;
                }
                me.drawCard();
                return true;
            }
            default:
                throw new IllegalArgumentException("edits: unknown edit " + edit);
        }
    }

    /** --force=TEXT: the first decision offering an option whose description contains TEXT plays it (once). */
    private static String FORCE = "";
    private boolean forcedDone;

    /** The option this decision must play under --force, or -1. */
    int forced(NetAgent a, List<ExternalDecisionOption> options) {
        if (FORCE.isEmpty() || forcedDone || !applied || a != agent) {
            return -1;
        }
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            final String text = o.description + (o.sourceAbility == null ? "" : " | " + o.sourceAbility.getDescription());
            // a hold is forced only when asked for by name ("hold X until their combat"): otherwise its text, which
            // carries the card's, would match a force meant for the cast
            if (!o.isPass && (o.holdWindow < 0 || FORCE.startsWith("hold "))
                    && text.toLowerCase(java.util.Locale.ROOT).contains(FORCE)) {
                forcedDone = true;
                System.out.println("  FORCED (--force): " + text);
                return i;
            }
        }
        return -1;
    }

    void onDecision(NetAgent a, Game g, int seat, String type, List<ExternalDecisionOption> options) {
        if (!applied || a != agent) {
            return;
        }
        if (edits != null) {
            editRow(g, seat, type);
            return;
        }
        seen++;
        System.out.println(String.format("--- decision %d: turn %d %s, seat %d decides %s (%d options)", seen,
                g.getPhaseHandler().getTurn(), g.getPhaseHandler().getPhase(), seat, type, options.size()));
        for (Player p : g.getRegisteredPlayers()) {
            System.out.println("  " + board(g, p));
        }
        // exile links: each exiled card's exiler, and whether the exiler (as it is on the battlefield now) lists it
        for (Card c : g.getCardsIn(forge.game.zone.ZoneType.Exile)) {
            final Card w = c.getExiledWith();
            if (w == null) {
                continue;
            }
            final Card live = g.findById(w.getId());
            System.out.println("  EXILE LINK " + c.getName() + " exiledWith " + w.getName() + "#" + w.getId() + " ts "
                    + w.getGameTimestamp() + (w == live ? " (the live card)" : " (a copy)") + " | live exiler "
                    + (live == null ? "none" : live.getZone() + " ts " + live.getGameTimestamp() + " lists it "
                    + live.hasExiledCard(c) + " sameTs " + w.equalsWithGameTimestamp(live)));
        }
        if (g.getCombat() != null) {
            for (Card att : g.getCombat().getAttackers()) {
                final List<String> bl = new ArrayList<>();
                for (Card b : g.getCombat().getBlockers(att)) {
                    bl.add(b.getName() + (b.getShieldCount() > 0 ? " (regeneration shield)" : ""));
                }
                System.out.println("  COMBAT " + att.getName() + " blocked by " + (bl.isEmpty() ? "nothing" : bl));
            }
        }
        for (ExternalDecisionOption o : options) {
            System.out.println("      option: " + (o.isPass ? "(pass)" : o.description)
                    + (o.landFeat == null ? "" : " | land drop " + java.util.Arrays.toString(o.landFeat)
                    + " (" + String.join(", ", CandidateFeatures.LAND_NAMES) + ")")
                    + (o.sourceAbility != null && ExternalController.AZ_TRACE_CAST
                    ? " | adjusted " + ExternalController.adjustedText(o.sourceAbility) + ", canPay "
                    + LegalMoves.canPayCostSafely(o.sourceAbility, g.getRegisteredPlayers().get(seat))
                    + payTrace(o.sourceAbility, g.getRegisteredPlayers().get(seat)) : ""));
        }
        if (g.getPhaseHandler().getPhase() == forge.game.phase.PhaseType.END_OF_TURN
                && !g.getRegisteredPlayers().get(seat).equals(g.getPhaseHandler().getPlayerTurn())) {
            final int[] eot = NetAgent.endStepCasts(options);
            final StringBuilder sb = new StringBuilder();
            for (int i : eot == null ? new int[0] : eot) {
                sb.append(sb.length() == 0 ? "" : " ; ").append(options.get(i).description);
            }
            System.out.println("  END-STEP CURRICULUM would deviate to: " + (sb.length() == 0 ? "(none)" : sb));
        }
        values(g, "at this decision", type);
        System.out.flush();
        if (seen >= maxDecisions) {
            throw new GameHaltedException("state probe: " + maxDecisions + " decisions read", null);
        }
    }

    /** --handoverlay=NAME,NAME (DIAGNOSTIC): seat 0's board valued by the judge through a hand overlay -- the
     *  live hand unchanged, then plus each named card of its library -- beside the plain value: does the overlay path
     *  value a card shown in hand as the encoder values a card really there? */
    private static String HAND_OVERLAY = "";

    private void values(Game g, String when, String type) {
        for (int s = 0; s < g.getRegisteredPlayers().size(); s++) {
            final float[] v = agent.valuer().probeValues(g, s, type);
            System.out.println(String.format("  VALUE %s, seat %d (%s): policy net %+.4f, solver net %+.4f", when, s,
                    type, v[0], v[1]));
        }
        if (!HAND_OVERLAY.isEmpty() && "applied".equals(when)) {
            handOverlay(g, g.getRegisteredPlayers().get(0), type, "live");
            final CopyProbe.Saved saved = CopyProbe.save();
            try {
                CopyProbe.simulate();
                final forge.game.player.Player liveMe = g.getRegisteredPlayers().get(0);
                final CopyProbe.Copy c = CopyProbe.copy(g, liveMe);
                handOverlay(c.game, c.me, type, "copy");
                if (liveMe.getController() instanceof ExternalController ctl) {
                    CopyProbe.hide(ctl, agent, g, liveMe, c);
                    handOverlay(c.game, c.me, type, "copy, hidden");
                }
            } finally {
                saved.restore();
            }
        }
    }

    private void handOverlay(Game g, forge.game.player.Player me, String type, String where) {
        {
            final List<CombatOverlay> boards = new ArrayList<>();
            final List<String> labels = new ArrayList<>();
            final CombatOverlay same = new CombatOverlay();
            same.postCombat = false;
            same.phase = null;
            same.hand.put(me, new ArrayList<>(me.getCardsIn(forge.game.zone.ZoneType.Hand)));
            boards.add(same);
            labels.add("(hand as it is)");
            for (String nm : HAND_OVERLAY.split(",")) {
                for (Card c : me.getCardsIn(forge.game.zone.ZoneType.Library)) {
                    if (c.getName().replace(" ", "").equalsIgnoreCase(nm.trim())) {
                        final CombatOverlay ov = new CombatOverlay();
                        ov.postCombat = false;
                        ov.phase = null;
                        final List<Card> h = new ArrayList<>(me.getCardsIn(forge.game.zone.ZoneType.Hand));
                        h.add(c);
                        ov.hand.put(me, h);
                        boards.add(ov);
                        labels.add("+ " + c.getName() + " from the library");
                        break;
                    }
                }
            }
            final float[] hv = agent.valuer().handValues(g, g.getRegisteredPlayers().indexOf(me), boards, type);
            for (int i = 0; i < boards.size(); i++) {
                System.out.println(String.format("  HAND OVERLAY (%s) seat 0 %s: solver net %+.4f", where, labels.get(i),
                        hv == null ? Float.NaN : hv[i]));
            }
        }
    }

    private static List<String> names(List<Card> cards) {
        final List<String> out = new ArrayList<>();
        for (Card c : cards) {
            out.add(c.getName());
        }
        return out;
    }

    private static String board(Game g, Player p) {
        final List<String> bf = new ArrayList<>();
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            String x = c.getName() + (c.isCreature() ? " " + c.getNetPower() + "/" + c.getNetToughness() : "")
                    + (c.isTapped() ? " (tapped)" : "");
            if (g.getCombat() != null && g.getCombat().isAttacking(c)) {
                x += " (attacking)";
            }
            if (c.isAttachedToEntity()) {
                x += " (on " + c.getEntityAttachedTo() + ")";
            }
            bf.add(x);
        }
        return String.format("seat %d %s: life %d, hand %d, library %d, graveyard %d | %s",
                g.getRegisteredPlayers().indexOf(p), p.getName(), p.getLife(), p.getCardsIn(ZoneType.Hand).size(),
                p.getCardsIn(ZoneType.Library).size(), p.getCardsIn(ZoneType.Graveyard).size(), String.join(", ", bf));
    }

    /**
     * The state's lines, plus a library for each seat the file gives none: that seat's deck less the cards the file
     * places in its other zones (by name), shuffled with {@code seed}. Forge empties every zone a state leaves out, and
     * an empty library is not the position anyone means.
     */
    static List<String> withLibraries(List<String> lines, Deck[] decks, long seed) {
        final List<String> out = new ArrayList<>(lines);
        for (int s = 0; s < 2; s++) {
            final String[] prefixes = s == 0 ? new String[]{"p0", "human"} : new String[]{"p1", "ai"};
            boolean hasLib = false;
            final Map<String, Integer> placed = new HashMap<>();
            for (String ln : lines) {
                final int eq = ln.indexOf('=');
                if (eq < 0 || ln.trim().startsWith("#")) {
                    continue;
                }
                final String key = ln.substring(0, eq).trim().toLowerCase();
                boolean mine = false;
                for (String pf : prefixes) {
                    mine |= key.startsWith(pf);
                }
                if (!mine) {
                    continue;
                }
                if (key.endsWith("library")) {
                    hasLib = true;
                } else if (key.endsWith("hand") || key.endsWith("battlefield") || key.endsWith("play")
                        || key.endsWith("graveyard") || key.endsWith("exile")) {
                    for (String card : ln.substring(eq + 1).split(";")) {
                        final String nm = card.split("\\|")[0].trim();
                        if (!nm.isEmpty()) {
                            placed.merge(nm, 1, Integer::sum);
                        }
                    }
                }
            }
            if (hasLib) {
                continue;
            }
            final List<String> lib = new ArrayList<>();
            for (Map.Entry<PaperCard, Integer> e : decks[s].getMain()) {
                final String nm = e.getKey().getName();
                int n = e.getValue();
                final int used = Math.min(n, placed.getOrDefault(nm, 0));
                placed.put(nm, placed.getOrDefault(nm, 0) - used);
                for (int i = used; i < n; i++) {
                    lib.add(nm);
                }
            }
            Collections.shuffle(lib, new Random(seed * 31 + s));
            out.add("p" + s + "library=" + String.join(";", lib));
        }
        return out;
    }
}
