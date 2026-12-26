package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.keyword.Keyword;
import forge.game.phase.PhaseHandler;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * *** "HOLD X UNTIL W": TIMING AS ONE CHOICE. ***
 *
 * <p>In our own main phase with the stack empty, every card or ability we could cast now also gets HOLD candidates:
 * <ul>
 * <li>an instant-speed one, one per window of the opponent's next turn: EARLY (their upkeep, draw or first main phase),
 * COMBAT (once their attackers are declared; their end step if they do not attack), ANSWER (keep it up: the response
 * itself is the policy's ordinary decision when something of theirs is on the stack), END (their end step).</li>
 * </ul>
 * Choosing one sets a plan and asks the decision again (ExternalController re-asks while {@code holdReask}), so
 * several cards can be planned at one priority; the held card's own holds are not offered again, nor a hold the
 * untapped lands left after the plans' reserves cannot pay (our lands do not untap before any window: one budget). Until its window the
 * mana the card costs is kept untapped on our turn (a cast that would spend the plans' mana is replaced by the policy's
 * best choice that keeps it), and at the window the card is cast -- the policy choosing among its options there, its
 * target included.
 *
 * <p>*** A HOLD IS A PLAN, NOT A CAGE. *** The mana is kept on OUR turn only. On theirs, whenever a spell or ability of
 * theirs is on the stack, a card held for their turn is REPLANNED: its cast options (respond now), its holds for the
 * windows still ahead (re-time it), or pass (keep the plan); and any other answer may spend the mana -- a plan whose
 * card can no longer be paid at its window simply lapses. Their attack is not a replan point: once attackers are
 * declared, flash blockers, blocks and the spells after blocks are the combat solvers' (Ambush, CombatTricks).
 *
 * <p>Without this, holding is a pass at every one of twenty windows and a cast at one, which no single deviation and
 * no one-step label can compare with casting now. With it, "Pearl Lake now" and "Pearl Lake at their end step" are two
 * candidates of one decision.
 *
 * <p>*** A HOLD FOR THEIR TURN IS ITS CARD'S FIRST CAST OPTION PLUS THE HOLD COLUMNS; A SECOND-MAIN HOLD IS THE PASS
 * WITH THAT CARD AS ITS PRIMARY, PLUS THEM; PASS THE TURN IS PASS PLUS ITS COLUMN. *** Then CandidateFeatures.HOLD_NAMES
 * set: exactly what tools/hold_relabel.py and tools/fit_hold_columns.py rebuild from a corpus row, so a net warm-started
 * on relabelled corpora reads in play the input it was fitted on. A second-main hold is built on the pass because it
 * is chosen where passing is right and casting the card now is not: on the card's cast option it scored as high as
 * the cast exactly where the cast was the policy's choice, and no column of its own could pull the two apart. It carries no ability of its own (sourceAbility null) and pass's move id, so every solver path that
 * inspects castable options sees it as a pass. Cards are grouped by NAME, as the corpus's card index groups them.
 */
final class HoldOptions {
    private HoldOptions() {
    }

    /*
     * No second-main hold and no pass-the-turn candidate is offered. A plain pass in our first main phase already IS
     * "decide in our second main phase", with nothing committed and the choice made after combat on more information;
     * a per-card hold added only the commitment and the kept mana. Their columns stay in the layout (append-only); they
     * are simply never set.
     */
    /** -Daz.holdtrace: one line per plan event (planned, gone, lapsed, due), for tracing a plan that was not played. */
    static final boolean TRACE = AzFlags.on("holdtrace");

    static void trace(ExternalController ctl, Game g, String what) {
        if (TRACE) {
            final PhaseHandler ph = g.getPhaseHandler();
            System.out.println("HOLDTRACE game " + g.getId() + " " + ctl.getPlayer().getName() + " turn " + ph.getTurn()
                    + " " + ph.getPhase() + " stack " + g.getStack().size() + ": " + what);
        }
    }
    /** The windows, then PASS_TURN (not a window: a stance, carried in the same column block). */
    static final String[] WINDOWS = {"early", "combat", "answer", "end", "main2", "turn"};
    static final int EARLY = 0, COMBAT = 1, ANSWER = 2, END = 3, MAIN2 = 4, PASS_TURN = 5;
    /** Holds chosen at one priority before the decision is no longer re-asked (each names a card not yet held). */
    static final int MAX_REASK = 8;

    static final java.util.concurrent.atomic.AtomicLong OFFERED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CHOSEN = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CHOSEN_MAIN2 = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CAST_AT_WINDOW = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong RESERVED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong LAPSED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong REPLANS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong REASKS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PASS_TURNS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PASS_TURN_HELD = new java.util.concurrent.atomic.AtomicLong();

    /**
     * One held card or ability: its card's name, whether it is the card's spell or one of its abilities, the zone the card
     * was in (hand for a spell, usually the battlefield for an ability), the window, the turn it was held on, and the
     * mana it keeps. *** A PLAN LIVES WHILE ITS CARD IS IN THAT ZONE. *** Checking the hand alone dropped every
     * ability plan (a permanent's activation) at the very next decision, as if the card had been played.
     */
    static final class Plan {
        final String name;
        final boolean spell;
        final ZoneType zone;
        final int window;
        final int turn;
        final int reserve;

        Plan(String name, boolean spell, ZoneType zone, int window, int turn, int reserve) {
            this.name = name;
            this.spell = spell;
            this.zone = zone;
            this.window = window;
            this.turn = turn;
            this.reserve = reserve;
        }

        /** Does this option play the plan: the same card's spell, or one of its abilities? */
        boolean plays(ExternalDecisionOption o) {
            return !o.isPass && o.holdWindow < 0 && o.sourceAbility != null && o.sourceAbility.getHostCard() != null
                    && o.sourceAbility.getHostCard().getName().equals(name) && o.sourceAbility.isSpell() == spell;
        }
    }

    /** Usable outside our main phase: an instant, a flash spell, or an activated ability without sorcery timing. */
    static boolean instantSpeed(SpellAbility sa, Player me) {
        if (sa == null || sa.isLandAbility() || sa.isManaAbility() || sa.getHostCard() == null) {
            return false;
        }
        final Card host = sa.getHostCard();
        if (sa.isSpell()) {
            return host.isInstant() || host.hasKeyword(Keyword.FLASH);
        }
        if (sa.isActivatedAbility()) {
            return !sa.isPwAbility() && (sa.getRestrictions() == null || !sa.getRestrictions().isSorcerySpeed());
        }
        return false;
    }

    /** A cast of a card or an ability (not a land, not a mana ability): what a hold defers. */
    private static boolean nonLandCast(ExternalDecisionOption o) {
        final SpellAbility sa = o.sourceAbility;
        return !o.isPass && o.holdWindow < 0 && sa != null && sa.getHostCard() != null && !sa.isLandAbility()
                && !sa.isManaAbility() && (sa.isSpell() || sa.isActivatedAbility())
                && UntapRamp.stepOf(sa) == null;     // a cast through an untap step is not held: its step is now
    }

    private static boolean planned(ExternalController ctl, String name) {
        for (Plan p : ctl.holdPlans) {
            if (p.name.equals(name)) {
                return true;
            }
        }
        return false;
    }

    /** The hold candidates for this spell decision: our main phase with the stack empty, or a replan on their turn. */
    static List<ExternalDecisionOption> build(ExternalController ctl, List<ExternalDecisionOption> options) {
        final List<ExternalDecisionOption> out = new ArrayList<>();
        final Game g = ctl.getGame();
        final Player me = ctl.getPlayer();
        if (g == null || me == null || g.getPhaseHandler() == null) {
            return out;
        }
        final PhaseHandler ph = g.getPhaseHandler();
        if (ph.getPhase() == null) {
            return out;
        }
        if (!me.equals(ph.getPlayerTurn())) {
            return replan(ctl, g, ph, options);
        }
        if (!g.getStack().isEmpty() || !ph.getPhase().isMain()) {
            return out;                          // our own turn: holds are offered only with the stack empty
        }
        // instant-speed reps keyed as before (the first instant-speed option of each card)
        final Map<String, ExternalDecisionOption> inst = new LinkedHashMap<>();
        int budget = CombatSolver.untappedLands(me);
        for (Plan p : ctl.holdPlans) {
            budget -= p.reserve;
        }
        for (ExternalDecisionOption o : options) {
            if (!nonLandCast(o)) {
                continue;
            }
            final SpellAbility sa = o.sourceAbility;
            final String name = sa.getHostCard().getName();
            if (planned(ctl, name) || (!ctl.holdPlans.isEmpty() && manaCost(sa) > budget)) {
                continue;
            }
            final String key = name + (sa.isSpell() ? "|S" : "|A");
            if (instantSpeed(sa, me)) {
                inst.putIfAbsent(key, o);
            }
        }
        for (ExternalDecisionOption r : inst.values()) {
            for (int w = EARLY; w <= END; w++) {
                out.add(hold(r, w));
            }
        }
        OFFERED.addAndGet(out.size());
        return out;
    }

    /** The decision asked again after a hold on our turn: the same options without the holds of cards now held. */
    static List<ExternalDecisionOption> reask(ExternalController ctl, List<ExternalDecisionOption> options) {
        final List<ExternalDecisionOption> out = new ArrayList<>(options.size());
        for (ExternalDecisionOption o : options) {
            if (o.holdWindow < 0 || o.holdWindow == PASS_TURN || !planned(ctl, o.holdName)) {
                out.add(o);
            }
        }
        return out;
    }

    /**
     * Their turn, a spell or ability of theirs on the stack, cards held for it: those cards' holds for the windows still
     * ahead (the replan). Nothing otherwise. Their cast options are already among the options (respond now); pass keeps
     * the plans.
     */
    private static List<ExternalDecisionOption> replan(ExternalController ctl, Game g, PhaseHandler ph,
                                                       List<ExternalDecisionOption> options) {
        final List<ExternalDecisionOption> out = new ArrayList<>();
        if (ctl.holdPlans.isEmpty() || g.getStack().isEmpty()) {
            return out;
        }
        final forge.game.spellability.SpellAbilityStackInstance top = g.getStack().peek();
        if (top == null || top.getActivatingPlayer() == null || top.getActivatingPlayer().equals(ctl.getPlayer())) {
            return out;                          // only their spell or ability triggers a replan
        }
        for (Plan plan : ctl.holdPlans) {
            if (plan.window == MAIN2 || ph.getTurn() != plan.turn + 1) {
                continue;
            }
            ExternalDecisionOption r = null;
            for (ExternalDecisionOption o : options) {
                if (plan.plays(o)) {
                    r = o;
                    break;
                }
            }
            if (r == null) {
                continue;
            }
            for (int w : windowsAhead(ph.getPhase())) {
                out.add(hold(r, w));
            }
            REPLANS.incrementAndGet();
        }
        OFFERED.addAndGet(out.size());
        return out;
    }

    /** The windows of their turn not yet past at this phase (EARLY until their first main phase is over, COMBAT until
     *  attackers are declared; ANSWER and END always). */
    static List<Integer> windowsAhead(PhaseType phase) {
        final List<Integer> w = new ArrayList<>();
        if (phase == PhaseType.UNTAP || phase == PhaseType.UPKEEP || phase == PhaseType.DRAW || phase == PhaseType.MAIN1) {
            w.add(EARLY);
        }
        if (!phase.isAfter(PhaseType.COMBAT_DECLARE_ATTACKERS)) {
            w.add(COMBAT);
        }
        w.add(ANSWER);
        w.add(END);
        return w;
    }

    private static ExternalDecisionOption clone(ExternalDecisionOption r, String desc) {
        return new ExternalDecisionOption(0, desc, r.optionType, r.entityId,
                r.secondaryEntityId, r.cardName, false, r.isPlayerEntity, r.ownedByDecider,
                r.secondaryIsPlayerEntity, r.secondaryOwnedByDecider, r.planSignature, r.planResidual,
                r.planSideEffects);
    }

    private static int manaCost(SpellAbility sa) {
        final forge.game.cost.Cost c = sa.getPayCosts();
        return c == null || c.getTotalMana() == null ? 0 : Math.max(0, c.getTotalMana().getCMC());
    }

    private static ExternalDecisionOption hold(ExternalDecisionOption r, int w) {
        final ExternalDecisionOption h = clone(r, "hold " + r.description
                + (w == MAIN2 ? " until our second main phase" : " until their " + WINDOWS[w]));
        h.holdOf = r;
        h.holdWindow = w;
        h.holdName = r.sourceAbility.getHostCard().getName();
        h.holdSpell = r.sourceAbility.isSpell();
        h.holdZone = r.sourceAbility.getHostCard().getZone() == null ? ZoneType.Hand
                : r.sourceAbility.getHostCard().getZone().getZoneType();
        final forge.game.cost.Cost c = r.sourceAbility.getPayCosts();
        h.holdReserve = c == null || c.getTotalMana() == null ? 0 : Math.max(0, c.getTotalMana().getCMC());
        return h;
    }

    /**
     * The policy (or a replay) picked a hold candidate: plan it. On our turn a new plan, and the decision is asked
     * again; on theirs a replan, which keeps the plan's own turn. Pass the turn sets the stance and passes.
     */
    static void chose(ExternalController ctl, ExternalDecisionOption o) {
        final Game g = ctl.getGame();
        final int turn = g.getPhaseHandler().getTurn();
        if (o.holdWindow == PASS_TURN) {
            ctl.passTurn = turn;
            PASS_TURNS.incrementAndGet();
            return;
        }
        final boolean ourTurn = ctl.getPlayer().equals(g.getPhaseHandler().getPlayerTurn());
        if (!ourTurn) {
            for (int i = 0; i < ctl.holdPlans.size(); i++) {
                final Plan old = ctl.holdPlans.get(i);
                if (old.name.equals(o.holdName) && old.spell == o.holdSpell) {
                    ctl.holdPlans.set(i, new Plan(o.holdName, o.holdSpell, old.zone, o.holdWindow, old.turn,
                            o.holdReserve));
                    CHOSEN.incrementAndGet();
                    return;
                }
            }
            return;
        }
        ctl.holdPlans.add(new Plan(o.holdName, o.holdSpell, o.holdZone, o.holdWindow, turn, o.holdReserve));
        trace(ctl, g, "planned " + o.holdName + " until " + WINDOWS[o.holdWindow] + " (plans " + ctl.holdPlans.size() + ")");
        ctl.holdReask = true;
        CHOSEN.incrementAndGet();
        if (o.holdWindow == MAIN2) {
            CHOSEN_MAIN2.incrementAndGet();
        }
    }

    /**
     * *** THE PLANS' LIFECYCLE, APART FROM THE CHOICE. *** Ends every plan whose card is gone or whose time is over;
     * returns the first plan whose window this decision is (still listed), or null. Called at every spell decision by
     * {@link #pick} AND by a replay's fast prefix (which re-applies the base game's moves without picking), so plans
     * live and die at the same decision in both: hold candidates depend on them, and a plan that outlived its base
     * game's offered replans the base never offered -- a different option list, and the replay diverged before its
     * deviation.
     */
    static Plan advance(ExternalController ctl, Game g) {
        if (ctl.holdPlans.isEmpty() || g.getPhaseHandler() == null || g.getPhaseHandler().getPhase() == null) {
            return null;
        }
        final PhaseHandler ph = g.getPhaseHandler();
        final Player me = ctl.getPlayer();
        final boolean ourTurn = me.equals(ph.getPlayerTurn());
        final PhaseType phase = ph.getPhase();
        final boolean stackEmpty = g.getStack().isEmpty();
        Plan due = null;
        for (java.util.Iterator<Plan> it = ctl.holdPlans.iterator(); it.hasNext(); ) {
            final Plan plan = it.next();
            boolean present = false;
            for (Card c : me.getCardsIn(plan.zone)) {
                present |= c.getName().equals(plan.name);
            }
            if (!present) {
                it.remove();                     // played already (an answer, or by the policy) or gone
                trace(ctl, g, "gone from " + plan.zone + ": " + plan.name + " (" + WINDOWS[plan.window] + ")");
                continue;
            }
            final boolean over;
            final boolean at;
            if (plan.window == MAIN2) {
                over = ph.getTurn() != plan.turn || !ourTurn || phase.isAfter(PhaseType.MAIN2);
                at = phase == PhaseType.MAIN2 && stackEmpty;
            } else {
                final boolean theirs = !ourTurn && ph.getTurn() == plan.turn + 1;
                over = ph.getTurn() > plan.turn + 1 || (ourTurn && ph.getTurn() > plan.turn)
                        || (theirs && phase == PhaseType.CLEANUP);
                at = theirs && stackEmpty && switch (plan.window) {
                    case EARLY -> phase == PhaseType.UPKEEP || phase == PhaseType.DRAW || phase == PhaseType.MAIN1;
                    case COMBAT -> phase == PhaseType.COMBAT_DECLARE_ATTACKERS || phase == PhaseType.END_OF_TURN;
                    case END -> phase == PhaseType.END_OF_TURN;
                    default -> false;            // ANSWER: the response is the policy's own decision
                };
            }
            if (over) {
                it.remove();
                LAPSED.incrementAndGet();
                trace(ctl, g, "lapsed: " + plan.name + " (" + WINDOWS[plan.window] + ", planned turn " + plan.turn + ")");
            } else if (at && due == null) {
                due = plan;
            }
        }
        return due;
    }

    /**
     * *** ONCE PER SPELL DECISION, BEFORE ANY PICK. *** The plans' lifecycle, and the plan whose window this is taken off
     * the list (null if none): {@link #pick} casts it, unless a solver's pick (lethal, a combat trick, the crack-back
     * plan, an ambush) takes the decision, and then the window is spent. A base game runs this at every spell decision
     * whoever picks, and a replay's fast prefix runs it at the same decisions without picking, so both keep the same
     * plans: run inside the hold override only, it was skipped wherever a solver picked first, the replay's plans
     * differed, so did its hold candidates, and the replay diverged before its deviation.
     */
    static Plan takeDue(ExternalController ctl, Game g) {
        final Plan due = advance(ctl, g);
        if (due != null) {
            ctl.holdPlans.remove(due);
        }
        return due;
    }

    /**
     * The plans' override of a spell decision's pick, or -1: at a plan's window, the best-ranked option casting its
     * card; before it, on our turn, the best-ranked option that keeps every plan's mana untapped and does not spend a
     * held card; after pass the turn, on our turn with the stack empty, the best-ranked option that casts nothing.
     */
    static int pick(ExternalController ctl, Game g, List<ExternalDecisionOption> options, float[] logits, int pick) {
        final Plan due = ctl.holdDue;
        ctl.holdDue = null;
        if (due != null) {
            int best = -1;
            for (int i = 0; i < options.size(); i++) {
                if (due.plays(options.get(i)) && (best < 0 || logits[i] > logits[best])) {
                    best = i;
                }
            }
            if (best >= 0 && options.get(best).sourceAbility != null && options.get(best).sourceAbility.getHostCard() != null
                    && Ambush.WEIGHED.get().contains(options.get(best).sourceAbility.getHostCard().getId())) {
                // the window's own search weighed this card and did not play it (Ambush.WEIGHED): its answer stands
                Ambush.HOLD_OVERRULED.incrementAndGet();
                trace(ctl, g, "due " + due.name + ": not cast, the search at this window weighed it and passed");
                return -1;
            }
            if (best >= 0) {
                CAST_AT_WINDOW.incrementAndGet();
                trace(ctl, g, "due " + due.name + ": cast " + options.get(best).description + " (policy picked "
                        + options.get(pick).description + ")");
                // the plan's own cast, even where the policy picked it too: handed back as "keep the policy's pick" it
                // reached Bind in their combat, which passes every policy cast there, and the held card was not cast
                return best;
            }
            LAPSED.incrementAndGet();
            trace(ctl, g, "due " + due.name + ": NO option casts it; options " + options.size());
            return -1;
        }
        // before the window, on OUR turn only: keep the held cards' mana and do not spend them. On theirs the policy may
        // spend the mana on anything (the replan); a card it can no longer pay for at the window lapses there.
        final Player me = ctl.getPlayer();
        final PhaseHandler ph = g.getPhaseHandler();
        if (!me.equals(ph.getPlayerTurn())) {
            return -1;
        }
        final boolean passing = ctl.passTurn == ph.getTurn() && g.getStack().isEmpty();
        int reserve = 0;
        for (Plan p : ctl.holdPlans) {
            reserve += p.reserve;
        }
        if (!passing && ctl.holdPlans.isEmpty()) {
            return -1;
        }
        final int lands = CombatSolver.untappedLands(me);
        final int keep = reserve;
        final java.util.function.IntPredicate keeps = i -> {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || o.sourceAbility.isLandAbility()) {
                return true;
            }
            if (passing) {
                return false;
            }
            if (o.sourceAbility.getHostCard() != null && planned(ctl, o.sourceAbility.getHostCard().getName())) {
                return false;
            }
            final forge.game.cost.Cost c = o.sourceAbility.getPayCosts();
            final int mana = c == null || c.getTotalMana() == null ? 0 : c.getTotalMana().getCMC();
            return lands - mana >= keep;
        };
        if (keeps.test(pick)) {
            return -1;
        }
        int best = -1;
        for (int i = 0; i < options.size(); i++) {
            if (keeps.test(i) && (best < 0 || logits[i] > logits[best])) {
                best = i;
            }
        }
        if (best >= 0) {
            (passing ? PASS_TURN_HELD : RESERVED).incrementAndGet();
        }
        return best;
    }

    static String readout() {
        return String.format("HOLD OPTIONS: (no second-main holds) (no pass the turn) | %,d offered, %,d chosen (%,d until our second main), %,d re-asked, %,d "
                        + "replans offered, %,d cast at their window (%,d of them vetoed: changed nothing), %,d casts "
                        + "replaced to keep the mana, %,d plans lapsed | %,d turns passed, %,d casts replaced by the pass",
                OFFERED.get(), CHOSEN.get(), CHOSEN_MAIN2.get(), REASKS.get(), REPLANS.get(), CAST_AT_WINDOW.get(),
                NetAgent.HOLD_VETOED.get(), RESERVED.get(), LAPSED.get(), PASS_TURNS.get(), PASS_TURN_HELD.get());
    }
}
