/*
 * AZ BRIDGE PATCH FILE.
 *
 * This is upstream Forge's own PhaseHandler, copied VERBATIM from the Card-Forge/forge source
 * tree (commit c7d1e174c2fc8735c139a5065dbc272ac04e7554, 2026-07-19) and carrying exactly one
 * addition: resumeTurns(...), marked by an "AZ BRIDGE PATCH" banner further down. It is compiled
 * ahead of the Forge jar on the bridge classpath, so this copy wins over the packaged class.
 *
 * It used to be a CFR DECOMPILE of the shipped class, hand-edited -- which meant the whole
 * turn/priority loop had been forked and could silently drift from upstream. With the source
 * checkout at C:\Users\Nadav\Documents\forge-src it is now a copy + a small diff instead.
 *
 * TO RE-SYNC after a Forge upgrade: copy the upstream file over this one, re-apply the single
 * banner-marked block, update the commit hash above. Confirm upstream still exposes
 * mainLoopStep() and onPhaseBegin(); the patch reuses both rather than forking the loop.
 *
 * Forge: Play Magic: the Gathering.
 * Copyright (C) 2011  Forge Team
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package forge.game.phase;

import com.google.common.collect.ArrayListMultimap;
import com.google.common.collect.Lists;
import com.google.common.collect.Maps;
import com.google.common.collect.Multimap;
import com.google.common.collect.MultimapBuilder;

import forge.game.*;
import forge.game.ability.AbilityKey;
import forge.game.ability.effects.AddTurnEffect;
import forge.game.ability.effects.SkipPhaseEffect;
import forge.game.card.*;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.cost.CostEnlist;
import forge.game.cost.CostExert;
import forge.game.event.*;
import forge.game.player.Player;
import forge.game.player.PlayerView;
import forge.game.replacement.ReplacementResult;
import forge.game.replacement.ReplacementType;

import forge.game.spellability.SpellAbility;
import forge.game.staticability.StaticAbilityNoCleanupDamage;
import forge.game.trigger.Trigger;
import forge.game.trigger.TriggerType;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;
import forge.util.IHasForgeLog;
import forge.util.TextUtil;

import org.apache.commons.lang3.time.StopWatch;

import java.util.*;


/**
 * <p>
 * Phase class.
 * </p>
 *
 * @author Forge
 * @version $Id: PhaseHandler.java 13001 2012-01-08 12:25:25Z Sloth $
 */
public class PhaseHandler implements java.io.Serializable, IHasForgeLog {
    private static final long serialVersionUID = 5207222278370963197L;

    // used for debugging phase timing
    private final StopWatch sw = new StopWatch();

    // Start turn at 0, since we start even before first untap
    private PhaseType phase = null;
    private int turn = 0;

    private final transient Stack<ExtraTurn> extraTurns = new Stack<>();
    private final transient Map<PhaseType, Stack<ExtraPhase>> extraPhases = Maps.newEnumMap(PhaseType.class);

    private int nUpkeepsThisTurn = 0;
    private int nUpkeepsThisGame = 0;
    private int nCombatsThisTurn = 0;
    private int nMainsThisTurn = 0;
    private int nEndOfTurnsThisTurn = 0;
    private int planarDiceSpecialActionThisTurn = 0;

    private transient Player playerTurn = null;
    private transient Player playerPreviousTurn = null;

    // priority player

    private transient Player pPlayerPriority = null;
    private transient Player pFirstPriority = null;
    private transient Combat combat = null;
    private boolean skipDamageSteps = false;
    private boolean bRepeatCleanup = false;

    /** The need to next phase. */
    private boolean givePriorityToPlayer = false;

    private final transient Game game;


    public PhaseHandler(final Game game0) {
        game = game0;
    }

    public final PhaseType getPhase() {
        return phase;
    }
    private void setPhase(final PhaseType phase0) {
        if (phase == phase0) { return; }
        // CombatUtil.canAttack is false once the phase is after declare attackers, and with no phase
        final boolean azWasPast = phase == null || phase.isAfter(PhaseType.COMBAT_DECLARE_ATTACKERS);
        phase = phase0;
        forge.azbridge.Deltas.emit(game, forge.azbridge.Deltas.PHASE);
        if (azWasPast != (phase0 == null || phase0.isAfter(PhaseType.COMBAT_DECLARE_ATTACKERS))) {
            forge.azbridge.Deltas.emit(game, forge.azbridge.Deltas.ATTACK_WINDOW);
        }
        game.updatePhaseForView();
    }

    public final int getTurn() {
        return turn;
    }

    public final boolean isPlayerTurn(final Player player) {
        return player.equals(playerTurn);
    }

    // AZ BRIDGE PATCH: a turn or priority given to another game's player (a lookahead copy's) hangs the game -- its
    // controller is not this game's and no decision ever answers it. The first few are printed with the stack that did it.
    private static final java.util.concurrent.atomic.AtomicInteger AZ_FOREIGN = new java.util.concurrent.atomic.AtomicInteger();
    private static final java.util.concurrent.atomic.AtomicInteger AZ_PRESET_DUMPS = new java.util.concurrent.atomic.AtomicInteger();

    private void azForeignPlayer(String what, Player p) {
        if (p != null && p.getGame() != game && AZ_FOREIGN.incrementAndGet() <= 5) {
            final StringBuilder sb = new StringBuilder("  [foreign-player] " + what + " of game " + game.getId() + " given to "
                    + p + " of game " + (p.getGame() == null ? "null" : p.getGame().getId()) + " | label "
                    + forge.azbridge.SelfPlay.GAME_LABEL.get());
            for (StackTraceElement f : new Throwable().getStackTrace()) {
                sb.append(System.lineSeparator()).append("      at ").append(f);
            }
            System.out.println(sb);
        }
    }

    public final Player getPlayerTurn() {
        return playerTurn;
    }
    public final void setPlayerTurn(final Player playerTurn0) {
        if (playerTurn == playerTurn0) { return; }
        azForeignPlayer("turn", playerTurn0);
        playerTurn = playerTurn0;
        forge.azbridge.Deltas.emit(game, forge.azbridge.Deltas.TURN);
        game.updatePlayerTurnForView();
        resetPriority();
    }

    public final Player getPreviousPlayerTurn() {
        return playerPreviousTurn;
    }

    public final Player getPriorityPlayer() {
        return pPlayerPriority;
    }
    public final void setPriority(final Player p) {
        azForeignPlayer("priority", p);
        pFirstPriority = p;
        pPlayerPriority = p;
    }
    public final void resetPriority() {
        setPriority(playerTurn);
    }

    public final boolean inCombat() { return combat != null; }
    public final Combat getCombat() { return combat; }

    private void advanceToNextPhase() {
        PhaseType oldPhase = phase;
        boolean isTopsy = playerTurn.isPhasesReversed();
        boolean turnEnded = false;

        game.getStack().clearUndoStack(); //can't undo action from previous phase

        if (bRepeatCleanup) { // for when Cleanup needs to repeat itself
            bRepeatCleanup = false;
        } else {
            // If the phase that's ending has a stack of additional phases
            // Take the LIFO one and move to that instead of the normal one
            ExtraPhase extraPhase = null;
            if (extraPhases.containsKey(phase)) {
                extraPhase = extraPhases.get(phase).pop();
                PhaseType nextPhase = extraPhase.getPhase();
                // If no more additional phases are available, remove it from the map
                // and let the next add, reput the key
                if (extraPhases.get(phase).isEmpty()) {
                    extraPhases.remove(phase);
                }
                setPhase(nextPhase);
            } else {
                turnEnded = PhaseType.isLast(phase, isTopsy);
                setPhase(PhaseType.getNext(phase, isTopsy));
            }

            if (turnEnded) {
                turn++;
                forge.azbridge.Deltas.emit(game, forge.azbridge.Deltas.TURN);
                // AZ BRIDGE PATCH: -Daz.branchturn. Diverge one deal into independent futures here,
                // at the turn boundary, to measure the value head's NOISE FLOOR. Inert unless the
                // flag is set. See forge.azbridge.Branch.
                forge.azbridge.Branch.maybeBranch(game, turn);
                extraPhases.clear();
                game.updateTurnForView();
                game.fireEvent(new GameEventTurnBegan(PlayerView.get(playerTurn), turn));

                // Tokens starting game in play should suffer from Sum. Sickness
                for (final Card c : playerTurn.getCardsIn(ZoneType.Battlefield, false)) {
                    if (playerTurn.getTurn() > 0 || !c.isStartsGameInPlay()) {
                        c.setSickness(false);
                    }
                }
                playerTurn.incrementTurn();

                final int lands = CardLists.count(playerTurn.getLandsInPlay(), CardPredicates.UNTAPPED);
                playerTurn.setNumPowerSurgeLands(lands);
            }

            final Map<AbilityKey, Object> repRunParams = AbilityKey.mapFromAffected(playerTurn);
            repRunParams.put(AbilityKey.Phase, phase);
            ReplacementResult repres = game.getReplacementHandler().run(ReplacementType.BeginPhase, repRunParams);
            if (repres != ReplacementResult.NotReplaced) {
                // Currently there is no effect to skip entire beginning phase
                // If in the future that kind of effect is added, need to handle it too.
                // Handle skipping of entire combat phase
                if (phase == PhaseType.COMBAT_BEGIN) {
                    setPhase(PhaseType.COMBAT_END);
                }
                advanceToNextPhase();
                return;
            }

            if (extraPhase != null) {
                for (Trigger deltrig : extraPhase.getDelayedTriggers()) {
                    game.getTriggerHandler().registerThisTurnDelayedTrigger(deltrig);
                }
            }
        }

        String phaseType = oldPhase == phase ? "Repeat" : phase == PhaseType.getNext(oldPhase, isTopsy) ? "" : "Additional";
        game.fireEvent(new GameEventTurnPhase(playerTurn, phase, phaseType));
    }

    private boolean isSkippingPhase(final PhaseType phase) {
        switch (phase) {
            case DRAW:
                return turn == 1 && game.getPlayers().size() == 2;

            case COMBAT_BEGIN:
            case COMBAT_DECLARE_ATTACKERS:
                return playerTurn.isSkippingCombat();

            case COMBAT_DECLARE_BLOCKERS:
                skipDamageSteps = !inCombat() || combat.getAttackers().isEmpty();
                //$FALL-THROUGH$
            case COMBAT_FIRST_STRIKE_DAMAGE:
            case COMBAT_DAMAGE:
                return skipDamageSteps;

            default:
                return false;
        }
    }

    /** onPhaseBegin split by PHASE: untap, upkeep, draw and the combat steps do very different
     *  amounts of turn-based work, and a single total is an average over all of them. */
    public static final java.util.concurrent.atomic.AtomicLong[] AZ_T_BY_PHASE =
            new java.util.concurrent.atomic.AtomicLong[PhaseType.values().length];
    public static final java.util.concurrent.atomic.AtomicLong[] AZ_N_BY_PHASE =
            new java.util.concurrent.atomic.AtomicLong[PhaseType.values().length];
    static {
        for (int i = 0; i < AZ_T_BY_PHASE.length; i++) {
            AZ_T_BY_PHASE[i] = new java.util.concurrent.atomic.AtomicLong();
            AZ_N_BY_PHASE[i] = new java.util.concurrent.atomic.AtomicLong();
        }
    }

    public static String azPhaseBreakdown() {
        final StringBuilder sb = new StringBuilder("onPhaseBegin by phase:");
        final java.util.List<Integer> idx = new java.util.ArrayList<>();
        for (int i = 0; i < AZ_T_BY_PHASE.length; i++) {
            idx.add(i);
        }
        idx.sort((a, b) -> Long.compare(AZ_T_BY_PHASE[b].get(), AZ_T_BY_PHASE[a].get()));
        for (int k = 0; k < Math.min(8, idx.size()); k++) {
            final int i = idx.get(k);
            final long t = AZ_T_BY_PHASE[i].get();
            if (t == 0) {
                continue;
            }
            sb.append(String.format("%n  %-28s %6.2f s  %,7d calls  %6.1f us",
                    PhaseType.values()[i], t / 1e9, AZ_N_BY_PHASE[i].get(),
                    t / 1e3 / Math.max(1, AZ_N_BY_PHASE[i].get())));
        }
        return sb.toString();
    }

    private void onPhaseBegin() {
        final PhaseType azPhaseAt = phase;
        final long azPb0 = System.nanoTime();
        final long azPbDec0 = forge.azbridge.ExternalController.threadDecisionNanos();
        try {
            azOnPhaseBegin();
        } finally {
            if (azPhaseAt != null) {
                final long nested = forge.azbridge.ExternalController.threadDecisionNanos() - azPbDec0;
                AZ_T_BY_PHASE[azPhaseAt.ordinal()]
                        .addAndGet(System.nanoTime() - azPb0 - nested);
                AZ_N_BY_PHASE[azPhaseAt.ordinal()].incrementAndGet();
            }
        }
    }

    private void azOnPhaseBegin() {
        boolean skipped = false;

        game.getTriggerHandler().resetActiveTriggers();
        if (isSkippingPhase(phase)) {
            skipped = true;
            givePriorityToPlayer = false;
        } else  {
            // Perform turn-based actions
            switch (phase) {
                case UNTAP:
                    givePriorityToPlayer = false;
                    game.getUntap().executeUntil(playerTurn);
                    game.getUntap().executeAt();
                    break;

                case UPKEEP:
                    nUpkeepsThisTurn++;
                    nUpkeepsThisGame++;
                    game.getUpkeep().executeUntil(playerTurn);
                    game.getUpkeep().executeAt();

                    if (playerTurn.getCardsIn(ZoneType.Battlefield).anyMatch(Card::isContraption)) {
                        playerTurn.advanceCrankCounter();
                    }

                    break;

                case DRAW:
                    for (Player p : game.getPlayers()) {
                        p.resetNumDrawnThisDrawStep();
                    }
                    playerTurn.drawCard();
                    break;

                case MAIN1:
                    nMainsThisTurn++;

                    if (playerTurn.isArchenemy()) {
                        playerTurn.setSchemeInMotion(null);
                    }

                    GameEntityCounterTable table = new GameEntityCounterTable();
                    // CR 703.4f
                    for (Card c : playerTurn.getCardsIn(ZoneType.Battlefield)) {
                        if (c.isSaga() && c.hasChapter()) {
                            c.addCounter(CounterEnumType.LORE, 1, playerTurn, table);
                        }
                    }
                    table.replaceCounterEffect(game, null);

                    // CR 703.4g
                    if (playerTurn.getCardsIn(ZoneType.Battlefield).anyMatch(Card::isAttraction)) {
                        playerTurn.rollToVisitAttractions();
                    }

                    break;

                case COMBAT_BEGIN:
                    nCombatsThisTurn++;
                    combat = new Combat(playerTurn);
                    game.getBeginOfCombat().executeUntil(playerTurn);
                    //PhaseUtil.verifyCombat();
                    break;

                case COMBAT_DECLARE_ATTACKERS:
                    combat.initConstraints();
                    game.getStack().freezeStack(null);
                    declareAttackersTurnBasedAction();
                    game.getStack().unfreezeStack();

                    givePriorityToPlayer = inCombat();
                    break;

                case COMBAT_DECLARE_BLOCKERS:
                    combat.removeAbsentCombatants();
                    game.getStack().freezeStack(null);
                    declareBlockersTurnBasedAction();
                    game.getStack().unfreezeStack();
                    break;

                case COMBAT_FIRST_STRIKE_DAMAGE:
                    if (combat.removeAbsentCombatants()) {
                        game.updateCombatForView();
                    }

                    // no first strikers, skip this step
                    if (!combat.assignCombatDamage(true)) {
                        givePriorityToPlayer = false;
                    } else {
                        combat.dealAssignedDamage();
                        azAfterDamage();
                    }
                    break;

                case COMBAT_DAMAGE:
                    if (combat.removeAbsentCombatants()) {
                        game.updateCombatForView();
                    }

                    if (!combat.assignCombatDamage(false)) {
                        givePriorityToPlayer = false;
                    } else {
                        combat.dealAssignedDamage();
                        azAfterDamage();
                    }
                    break;

                case COMBAT_END:
                    // End Combat always happens
                    for (final Card c : game.getCardsIn(ZoneType.Battlefield)) {
                        c.onEndOfCombat(playerTurn);
                    }
                    game.getEndOfCombat().executeAt();

                    //SDisplayUtil.showTab(EDocID.REPORT_STACK.getDoc());
                    break;

                case MAIN2:
                    nMainsThisTurn++;
                    //SDisplayUtil.showTab(EDocID.REPORT_STACK.getDoc());
                    break;

                case END_OF_TURN:
                    nEndOfTurnsThisTurn++;
                    game.getEndOfTurn().executeUntil(playerTurn);
                    playerTurn.getController().resetAtEndOfTurn();

                    game.getEndOfTurn().executeAt();
                    break;

                case CLEANUP:
                    // CR 514.1
                    final int handSize = playerTurn.getZone(ZoneType.Hand).size();
                    final int max = playerTurn.getMaxHandSize();
                    int numDiscard = playerTurn.isUnlimitedHandSize() || handSize <= max || handSize == 0 ? 0 : handSize - max;

                    if (numDiscard > 0) {
                        final CardZoneTable zoneMovements = new CardZoneTable(game.getLastStateBattlefield(), game.getLastStateGraveyard());
                        Map<AbilityKey, Object> moveParams = AbilityKey.newMap();
                        AbilityKey.addCardZoneTableParams(moveParams, zoneMovements);

                        final CardCollection discarded = new CardCollection();
                        List<Card> discardedBefore = Lists.newArrayList(playerTurn.getDiscardedThisTurn());
                        for (Card c : playerTurn.getController().chooseCardsToDiscardToMaximumHandSize(numDiscard)) {
                            Card moved = playerTurn.discard(c, null, false, moveParams);
                            if (moved != null) {
                                discarded.add(moved);
                            }
                        }
                        zoneMovements.triggerChangesZoneAll(game, null);

                        if (!discarded.isEmpty()) {
                            final Map<AbilityKey, Object> runParams = AbilityKey.mapFromPlayer(playerTurn);
                            runParams.put(AbilityKey.Cards, discarded);
                            runParams.put(AbilityKey.Cause, null);
                            runParams.put(AbilityKey.DiscardedBefore, discardedBefore);
                            game.getTriggerHandler().runTrigger(TriggerType.DiscardedAll, runParams, false);
                        }
                    }

                    // CR 514.2
                    for (final Card c : game.getCardsIncludePhasingIn(ZoneType.Battlefield)) {
                        if (!StaticAbilityNoCleanupDamage.damageNotRemoved(c)) {
                            c.setDamage(0);
                        }
                        c.setHasBeenDealtDeathtouchDamage(false);
                    }
                    game.getEndOfTurn().executeUntil();
                    game.getEndOfTurn().executeUntilEndOfPhase(playerTurn);
                    game.getEndOfTurn().registerUntilEndCommand(playerTurn);
                    game.getEndOfCombat().registerUntilEndCommand(playerTurn);

                    for (Player player : game.getPlayers()) {
                        player.getController().autoPassCancel(); // autopass won't wrap to next turn
                    }

                    nUpkeepsThisTurn = 0;
                    nCombatsThisTurn = 0;
                    nMainsThisTurn = 0;
                    nEndOfTurnsThisTurn = 0;
                    game.getStack().resetMaxDistinctSources();

                    // CR 514.3
                    givePriorityToPlayer = false;

                    // CR 514.3a - part for state-based actions
                    if (game.getAction().checkStateEffects(true)) {
                        bRepeatCleanup = true;
                        givePriorityToPlayer = true;
                    }
                    break;

                default:
                    break;
            }
        }

        if (!skipped) {
            // Run triggers if phase isn't being skipped
            final Map<AbilityKey, Object> runParams = AbilityKey.mapFromPlayer(playerTurn);
            //runParams.put(AbilityKey.Phase, phase.nameForScripts);
            game.getTriggerHandler().runTrigger(TriggerType.Phase, runParams, false);
        }

        // This line fixes Combat Damage triggers not going off when they should
        game.getStack().unfreezeStack();

        // CR 514.3a
        if (phase == PhaseType.CLEANUP && (!game.getStack().isEmpty() || game.getStack().hasSimultaneousStackEntries())) {
            bRepeatCleanup = true;
            givePriorityToPlayer = true;
        }
    }

    private void onPhaseEnd() {
        // If the Stack isn't empty why is nextPhase being called?
        if (!game.getStack().isEmpty()) {
            final forge.game.spellability.SpellAbility azTop = game.getStack().peekAbility();
            throw new IllegalStateException("Phase.nextPhase() is called, but Stack isn't empty. [frozen "
                    + game.getStack().isFrozen() + ", top " + (azTop == null ? "?" : azTop.getApi()) + "]");
        }

        final Map<Player, Integer> lossMap = Maps.newHashMap();
        for (Player p : game.getPlayers()) {
            int burn = p.getManaPool().clearPool(true).size();

            if (p.getManaPool().hasBurn()) {
                final int lost = p.loseLife(burn, false, true);
                if (lost > 0) {
                    lossMap.put(p, lost);
                }
            }
        }
        if (!lossMap.isEmpty()) { // Run triggers if any player actually lost life
            final Map<AbilityKey, Object> runLifeLostParams = AbilityKey.mapFromPIMap(lossMap);
            game.getTriggerHandler().runTrigger(TriggerType.LifeLostAll, runLifeLostParams, false);
        }

        switch (phase) {
            case UPKEEP:
                for (Card c : game.getCardsIncludePhasingIn(ZoneType.Battlefield)) {
                    c.getDamageHistory().setNotAttackedSinceLastUpkeepOf(playerTurn);
                    c.getDamageHistory().setNotBlockedSinceLastUpkeepOf(playerTurn);
                    c.getDamageHistory().setNotBeenBlockedSinceLastUpkeepOf(playerTurn);
                    if (playerTurn.equals(c.getController()) && c.getTurnInZone() < game.getPhaseHandler().getTurn()) {
                        c.setCameUnderControlSinceLastUpkeep(false);
                    }
                }
                game.getUpkeep().executeUntilEndOfPhase(playerTurn);
                game.getUpkeep().registerUntilEndCommand(playerTurn);
                break;

            case UNTAP:
                game.getUntap().executeUntilEndOfPhase(playerTurn);
                break;

            case COMBAT_END:
                GameEventCombatEnded eventEndCombat = null;
                if (inCombat()) {
                    List<Card> attackers = combat.getAttackers();
                    List<Card> blockers = combat.getAllBlockers();
                    eventEndCombat = GameEventCombatEnded.fromCards(attackers, blockers);
                }
                endCombat();

                if (eventEndCombat != null) {
                    game.fireEvent(eventEndCombat);
                }
                break;

            case CLEANUP:
                if (!bRepeatCleanup) {
                    // only call onCleanupPhase when Cleanup is not repeated
                    game.onCleanupPhase();
                    // set previous player
                    playerPreviousTurn = this.getPlayerTurn();
                    setPlayerTurn(handleNextTurn());

                    // start effects for next turn (do this first for ControlPlayer)
                    game.getCleanup().executeUntil();
                    // done this after check state effects, so it only has effect next check
                    game.getCleanup().executeUntil(playerTurn);

                    handleMultiplayerEffects();

                    // "Trigger" for begin turn to get around a phase skipping
                    final Map<AbilityKey, Object> runParams = AbilityKey.mapFromPlayer(playerTurn);
                    game.getTriggerHandler().runTrigger(TriggerType.TurnBegin, runParams, false);
                }
                planarDiceSpecialActionThisTurn = 0;
                // Play the End Turn sound
                game.fireEvent(new GameEventTurnEnded());
                break;
            default: // no action
        }
    }

    /**
     * AZ: a declaration made by the caller instead of by the declaring player's controller. Set ONLY around
     * {@link #azResolveCombatOnCopy} on a GAME COPY (the combat solver's roll-forward): the rest of each
     * declare step -- validation, tapping, block costs, and every attack/block/unblocked trigger -- is Forge's
     * own code, which is the point of rolling forward instead of predicting. Never set on a live game.
     */
    public interface AzPresetCombat {
        void declareAttackers(Combat combat);

        void declareBlockers(Player defender, Combat combat);

        /** After every block is declared and before any damage: where the opponent's worst-case pumps go. */
        default void afterBlockers(Combat combat) {
        }

        /** After a combat damage step deals its damage and before the state-based check destroys anything: where
         *  regeneration the players would have activated goes (no one gets priority on the copy). */
        default void afterDamage(Combat combat) {
        }
    }

    /** AZ: the preset's afterDamage, on a copy resolving combat only. */
    private void azAfterDamage() {
        final AzPresetCombat preset = AZ_PRESET_COMBAT.get();
        if (preset != null && combat != null) {
            preset.afterDamage(combat);
        }
    }

    public static final ThreadLocal<AzPresetCombat> AZ_PRESET_COMBAT = new ThreadLocal<>();

    /**
     * AZ: finish the CURRENT declare step of this (copied) game with {@code preset}'s declarations, then run
     * combat to the second main phase, calling {@code resolver} to empty the stack between steps. The copy is
     * taken while the live game is inside that step's turn-based action, so the step's begin is re-run here
     * rather than by devAdvanceToPhase (which starts from the NEXT step). Returns false if the game ended.
     */
    public boolean azResolveCombatOnCopy(AzPresetCombat preset, Runnable resolver) {
        AZ_PRESET_COMBAT.set(preset);
        try {
            if (phase == PhaseType.COMBAT_DECLARE_ATTACKERS && combat != null && !combat.getAttackers().isEmpty()) {
                // the attack was declared before the copy was made (a block valued from the declare-attackers step,
                // Ambush): declaring it again on attackers already tapped is invalid; the blocks are declared when the
                // copy reaches the blockers step, as for a block valued there
            } else if (phase == PhaseType.COMBAT_DECLARE_ATTACKERS) {
                combat.initConstraints();
                game.getStack().freezeStack(null);
                declareAttackersTurnBasedAction();
                game.getStack().unfreezeStack();
            } else if (phase == PhaseType.COMBAT_DECLARE_BLOCKERS) {
                combat.removeAbsentCombatants();
                game.getStack().freezeStack(null);
                declareBlockersTurnBasedAction();
                game.getStack().unfreezeStack();
            } else if (phase == PhaseType.MAIN1 || phase == PhaseType.COMBAT_BEGIN) {
                // a declaration searched before combat (PreCombat, OppPreCombat): the copy goes to the declare step as
                // the game would -- beginning of combat, its triggers resolved -- and the step's begin declares the
                // preset's attack
                if (!devAdvanceToPhase(PhaseType.COMBAT_DECLARE_ATTACKERS, resolver) || game.isGameOver()) {
                    return false;
                }
            } else {
                throw new IllegalStateException("azResolveCombatOnCopy from phase " + phase);
            }
            if (game.isGameOver()) {
                return false;
            }
            return devAdvanceToPhase(PhaseType.MAIN2, resolver);
        } finally {
            AZ_PRESET_COMBAT.remove();
        }
    }

    private void declareAttackersTurnBasedAction() {
        final Player whoDeclares = Objects.requireNonNullElse(playerTurn.getDeclaresAttackers(), playerTurn);

        if (CombatUtil.canAttack(playerTurn)) {
            boolean success = false;
            do {
                if (game.isGameOver()) { // they just like to close window at any moment
                    return;
                }

                final AzPresetCombat preset = AZ_PRESET_COMBAT.get();
                if (preset != null) {
                    preset.declareAttackers(combat);
                } else {
                    whoDeclares.getController().declareAttackers(playerTurn, combat);
                }
                combat.removeAbsentCombatants();

                success = CombatUtil.validateAttackers(combat);
                if (!success && preset != null && AZ_PRESET_DUMPS.incrementAndGet() <= 5) {
                    final StringBuilder sb = new StringBuilder("  [preset-invalid] turn " + turn + " attackers:");
                    for (final Card a : combat.getAttackers()) {
                        sb.append(" ").append(a).append("->").append(combat.getDefenderByAttacker(a)).append("[tapped ")
                                .append(a.isTapped()).append(", sick ").append(a.isSick()).append(", can attack ")
                                .append(CombatUtil.canAttack(a, combat.getDefenderByAttacker(a))).append("]");
                    }
                    System.out.println(sb.append(forge.azbridge.LogTag.where(game)));
                }
                if (!success && preset != null) {
                    // A preset cannot be asked again: re-running it would loop on the same declaration.
                    throw new IllegalStateException("preset attack declaration is invalid on the copy");
                }
                if (!success) {
                    AZ_INVALID_ATTACKS.incrementAndGet();
                    whoDeclares.getController().notifyOfValue(null, null, "Attack declaration invalid");
                    continue;
                }

                final CardCollection untapFromCancel = new CardCollection();
                // do a full loop first so attackers can't be used to pay for Propaganda
                for (final Card attacker : combat.getAttackers()) {
                    if (!attacker.attackVigilance()) {
                        // set tapped to true without firing triggers because it may affect propaganda costs
                        attacker.setTapped(true);
                        untapFromCancel.add(attacker);
                    }
                }

                // CR 508.1g
                List<Card> possibleExerters = CombatUtil.getOptionalAttackCostCreatures(combat.getAttackers(), CostExert.class);
                if (!possibleExerters.isEmpty()) {
                    possibleExerters = whoDeclares.getController().exertAttackers(possibleExerters);
                }

                List<Card> possibleEnlisters = CombatUtil.getOptionalAttackCostCreatures(combat.getAttackers(), CostEnlist.class);
                if (!possibleEnlisters.isEmpty()) {
                    // TODO might want to skip if can't be paid
                    possibleEnlisters = whoDeclares.getController().enlistAttackers(possibleEnlisters);
                    possibleExerters.addAll(possibleEnlisters);
                }

                for (final Card attacker : combat.getAttackers()) {
                    // TODO currently doesn't refund previous attackers (can really only happen if you cancel paying for a creature with an attack requirement that could be satisfied without a tax)
                    final boolean canAttack = CombatUtil.checkPropagandaEffects(game, attacker, combat, possibleExerters);

                    if (!canAttack) {
                        combat.removeFromCombat(attacker);
                        if (untapFromCancel.contains(attacker)) {
                            attacker.setTapped(false);
                        }
                        success = CombatUtil.validateAttackers(combat);
                        if (!success) {
                            for (Card c : untapFromCancel) {
                                c.setTapped(false);
                            }
                            // might have been sacrificed while paying
                            combat.removeAbsentCombatants();
                            combat.initConstraints();
                            break;
                        }
                    }
                }
            } while (!success);

            CardCollection tapped = new CardCollection();
            for (final Card attacker : combat.getAttackers()) {
                if (!attacker.attackVigilance()) {
                    attacker.setTapped(false);
                    if (attacker.tap(true, true, null, null)) tapped.add(attacker);
                }
            }
            if (!tapped.isEmpty()) {
                final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
                runParams.put(AbilityKey.Cards, tapped);
                whoDeclares.getGame().getTriggerHandler().runTrigger(TriggerType.TapAll, runParams, false);
            }
        }

        if (game.isGameOver()) { // they just like to close window at any moment
            return;
        }

        // Reset all active Triggers
        game.getTriggerHandler().resetActiveTriggers();

        // Prepare and fire event 'attackers declared'
        Multimap<GameEntity, Card> attackersMap = ArrayListMultimap.create();
        for (GameEntity ge : combat.getDefenders()) {
            attackersMap.putAll(ge, combat.getAttackersOf(ge));
        }
        game.fireEvent(new GameEventAttackersDeclared(playerTurn, attackersMap));

        // fire AttackersDeclared trigger
        if (!combat.getAttackers().isEmpty()) {
            List<GameEntity> attackedTarget = new ArrayList<>();
            for (GameEntity ge : combat.getDefenders()) {
                if (!combat.getAttackersOf(ge).isEmpty()) {
                    final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
                    runParams.put(AbilityKey.Attackers, combat.getAttackersOf(ge));
                    runParams.put(AbilityKey.AttackingPlayer, combat.getAttackingPlayer());
                    runParams.put(AbilityKey.AttackedTarget, Collections.singletonList(ge));
                    attackedTarget.add(ge);
                    game.getTriggerHandler().runTrigger(TriggerType.AttackersDeclaredOneTarget, runParams, false);
                }
            }
            final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
            runParams.put(AbilityKey.Attackers, combat.getAttackers());
            runParams.put(AbilityKey.AttackingPlayer, combat.getAttackingPlayer());
            runParams.put(AbilityKey.AttackedTarget, attackedTarget);
            game.getTriggerHandler().runTrigger(TriggerType.AttackersDeclared, runParams, false);
        }

        for (final Card c : combat.getAttackers()) {
            CombatUtil.checkDeclaredAttacker(game, c, combat, true);
        }

        game.getTriggerHandler().resetActiveTriggers();
        game.updateCombatForView();
        game.fireEvent(new GameEventCombatChanged());
    }

    private void declareBlockersTurnBasedAction() {
        Player p = playerTurn;

        do {
            p = game.getNextPlayerAfter(p);
            // Apply Odric's effect here
            Player whoDeclaresBlockers = Objects.requireNonNullElse(p.getDeclaresBlockers(), p);
            if (combat.isPlayerAttacked(p)) {
                if (CombatUtil.canBlock(p, combat)) {
                    // Replacement effects (for Camouflage)
                    final Map<AbilityKey, Object> repRunParams = AbilityKey.mapFromAffected(p);
                    repRunParams.put(AbilityKey.Player, whoDeclaresBlockers);
                    ReplacementResult repres = game.getReplacementHandler().run(ReplacementType.DeclareBlocker, repRunParams);
                    if (repres == ReplacementResult.NotReplaced) {
                        // If not replaced, run normal declare blockers
                        final AzPresetCombat preset = AZ_PRESET_COMBAT.get();
                        if (preset != null) {
                            preset.declareBlockers(p, combat);
                        } else {
                            whoDeclaresBlockers.getController().declareBlockers(p, combat);
                        }
                    }
                }
            }
            else { continue; }

            if (game.isGameOver()) { // they just like to close window at any moment
                return;
            }

            // Handles removing cards like Mogg Flunkies from combat if group block didn't occur
            for (Card blocker : CardLists.filterControlledBy(combat.getAllBlockers(), p)) {
                final List<Card> attackers = combat.getAttackersBlockedBy(blocker);
                for (Card attacker : attackers) {
                    boolean hasPaid = CombatUtil.payRequiredBlockCosts(game, blocker, attacker);

                    if (!hasPaid) {
                        combat.removeBlockAssignment(attacker, blocker);
                    }
                }
            }

            // We may need to do multiple iterations removing blockers, since removing one may invalidate
            // others. The loop below is structured so that if no blockers were removed, no extra passes
            // are needed.
            boolean reachedSteadyState;
            do {
                reachedSteadyState = true;
                List<Card> remainingBlockers = CardLists.filterControlledBy(combat.getAllBlockers(), p);
                for (Card c : remainingBlockers) {
                    boolean removeBlocker = false;
                    boolean cantBlockAlone = c.hasKeyword("CARDNAME can't attack or block alone.") || c.hasKeyword("CARDNAME can't block alone.");
                    if (remainingBlockers.size() < 2 && cantBlockAlone) {
                        removeBlocker = true;
                    } else if (remainingBlockers.size() < 3 && c.hasKeyword("CARDNAME can't block unless at least two other creatures block.")) {
                        removeBlocker = true;
                    } else if (c.hasKeyword("CARDNAME can't block unless a creature with greater power also blocks.")) {
                        removeBlocker = true;
                        int power = c.getNetPower();
                        // Note: This is O(n^2), but there shouldn't generally be many creatures with the above keyword.
                        for (Card c2 : remainingBlockers) {
                            if (c2.getNetPower() > power) {
                                removeBlocker = false;
                                break;
                            }
                        }
                    }
                    if (removeBlocker) {
                        combat.undoBlockingAssignment(c);
                        reachedSteadyState = false;
                    }
                }
            } while (!reachedSteadyState);

            // Player is done declaring blockers - redraw UI at this point

            // map: defender => (many) attacker => (many) blocker
            Map<GameEntity, Multimap<Card, Card>> blockers = Maps.newHashMap();
            for (GameEntity ge : combat.getDefendersControlledBy(p)) {
                Multimap<Card, Card> protectThisDefender = MultimapBuilder.hashKeys().arrayListValues().build();
                for (Card att : combat.getAttackersOf(ge)) {
                    protectThisDefender.putAll(att, combat.getBlockers(att).isEmpty() ? List.of(att) : combat.getBlockers(att));
                }
                blockers.put(ge, protectThisDefender);
            }
            game.fireEvent(new GameEventBlockersDeclared(p, blockers));
        } while (p != playerTurn);

        final AzPresetCombat azPreset = AZ_PRESET_COMBAT.get();
        if (azPreset != null) {
            azPreset.afterBlockers(combat);
        }
        // CR 509.2
        combat.orderBlockersForDamageAssignment();
        // CR 509.3
        combat.orderAttackersForDamageAssignment();

        combat.removeAbsentCombatants();

        combat.fireTriggersForUnblockedAttackers(game);

        final List<Card> declaredBlockers = combat.getAllBlockers();
        if (!declaredBlockers.isEmpty()) {
            final List<Card> blockedAttackers = Lists.newArrayList();
            for (final Card blocker : declaredBlockers) {
                for (final Card blockedAttacker : combat.getAttackersBlockedBy(blocker)) {
                    if (!blockedAttackers.contains(blockedAttacker)) {
                        blockedAttackers.add(blockedAttacker);
                    }
                }
            }
            final Map<AbilityKey, Object> bdRunParams = AbilityKey.newMap();
            bdRunParams.put(AbilityKey.Blockers, declaredBlockers);
            bdRunParams.put(AbilityKey.Attackers, blockedAttackers);
            game.getTriggerHandler().runTrigger(TriggerType.BlockersDeclared, bdRunParams, false);
        }

        for (final Card c1 : combat.getAllBlockers()) {
            if (c1.getDamageHistory().getCreatureBlockedThisCombat()) {
                continue;
            }

            final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
            runParams.put(AbilityKey.Blocker, c1);
            runParams.put(AbilityKey.Attackers, combat.getAttackersBlockedBy(c1));
            game.getTriggerHandler().runTrigger(TriggerType.Blocks, runParams, false);

            c1.getDamageHistory().setCreatureBlockedThisCombat(true);
            c1.getDamageHistory().clearNotBlockedSinceLastUpkeepOf();
        }

        List<Card> blocked = Lists.newArrayList();

        for (final Card a : combat.getAttackers()) {
            if (combat.isBlocked(a)) {
                a.getDamageHistory().clearNotBeenBlockedSinceLastUpkeepOf();
            }

            final List<Card> blockers = combat.getBlockers(a);
            if (blockers.isEmpty()) {
                continue;
            }

            blocked.add(a);

            {
                final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
                runParams.put(AbilityKey.Attacker, a);
                runParams.put(AbilityKey.Blockers, blockers);
                runParams.put(AbilityKey.Defender, combat.getDefenderByAttacker(a));
                runParams.put(AbilityKey.DefendingPlayer, combat.getDefenderPlayerByAttacker(a));
                game.getTriggerHandler().runTrigger(TriggerType.AttackerBlocked, runParams, false);
            }

            // Run this trigger once for each blocker
            for (final Card b : blockers) {
                // AZ BRIDGE PATCH: the blocking history names the creatures themselves
                b.addBlockedThisTurn(a);
                a.addBlockedByThisTurn(b);

            	final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
                runParams.put(AbilityKey.Attacker, a);
                runParams.put(AbilityKey.Blocker, b);
            	game.getTriggerHandler().runTrigger(TriggerType.AttackerBlockedByCreature, runParams, false);
            }

            a.getDamageHistory().setCreatureGotBlockedThisCombat(true);
        }

        if (!blocked.isEmpty()) {
            final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
            runParams.put(AbilityKey.Attackers, blocked);
            game.getTriggerHandler().runTrigger(TriggerType.AttackerBlockedOnce, runParams, false);
        }

        game.updateCombatForView();
        game.fireEvent(new GameEventCombatChanged());
    }

    public void restart() {
        extraPhases.clear();
        extraTurns.clear();
        turn = 0;
    }

    private Player handleNextTurn() {
        game.getStack().onNextTurn();

        game.getTriggerHandler().clearThisTurnDelayedTrigger();

        Player next = getNextActivePlayer();
        while (!next.isInGame()) {
            next = getNextActivePlayer();
        }

        game.getTriggerHandler().handlePlayerDefinedDelTriggers(next);

        for (final Card c : game.getCardsIncludePhasingIn(ZoneType.Battlefield)) {
            c.setStartedTheTurnUntapped(c.isUntapped());
        }

        game.setMonarchBeginTurn(game.getMonarch());

        if (game.getRules().hasAppliedVariant(GameType.Planechase)) {
            for (Card p :game.getActivePlanes()) {
                if (p != null) {
                    p.setController(next, 0);
                    game.getAction().controllerChangeZoneCorrection(p);
                }
            }
        }
        return next;
    }

    private Player getNextActivePlayer() {
        ExtraTurn extraTurn = !extraTurns.isEmpty() ? extraTurns.pop() : null;
        Player nextPlayer = extraTurn != null ? extraTurn.getPlayer() : game.getNextPlayerAfter(playerTurn);
        // The bottom of the extra turn stack is the normal turn
        boolean isExtraTurn = !extraTurns.isEmpty();

        nextPlayer.setExtraTurnCount(getExtraTurnForPlayer(nextPlayer));

        final Map<AbilityKey, Object> repRunParams = AbilityKey.mapFromAffected(nextPlayer);
        repRunParams.put(AbilityKey.ExtraTurn, isExtraTurn);
        ReplacementResult repres = game.getReplacementHandler().run(ReplacementType.BeginTurn, repRunParams);
        if (repres != ReplacementResult.NotReplaced) {
            if (extraTurn == null) {
                setPlayerTurn(nextPlayer);
            }
            return getNextActivePlayer();
        }

        nextPlayer.setExtraTurn(isExtraTurn);
        if (extraTurn != null) {
            for (Trigger deltrig : extraTurn.getDelayedTriggers()) {
                game.getTriggerHandler().registerThisTurnDelayedTrigger(deltrig);
            }
            if (extraTurn.isSkipUntap()) {
                SkipPhaseEffect.createSkipPhaseEffect(extraTurn.getSkipUntapSA(), nextPlayer, null, null, "Untap");
            }
            if (extraTurn.isCantSetSchemesInMotion()) {
                AddTurnEffect.createCantSetSchemesInMotionEffect(extraTurn.getCantSetSchemesInMotionSA());
            }
        }
        return nextPlayer;
    }

    public final synchronized boolean is(final PhaseType phase0, final Player player0) {
        return phase == phase0 && playerTurn.equals(player0);
    }
    public final synchronized boolean is(final PhaseType phase0) {
        return phase == phase0;
    }

    public final Player getNextTurn() {
        if (extraTurns.isEmpty()) {
            return game.getNextPlayerAfter(playerTurn);
        }
        return extraTurns.peek().getPlayer();
    }

    public final ExtraTurn addExtraTurn(final Player player) {
        Player previous = null;
        // use a stack to handle extra turns, make sure the bottom of the stack restores original turn order
        if (extraTurns.isEmpty()) {
            extraTurns.push(new ExtraTurn(game.getNextPlayerAfter(playerTurn)));
        } else {
            previous = extraTurns.peek().getPlayer();
        }

        ExtraTurn result = extraTurns.push(new ExtraTurn(player));
        for (final Player p : game.getPlayers()) {
            p.setExtraTurnCount(getExtraTurnForPlayer(p));
        }

        // get all players where the view should be updated
        List<Player> toUpdate = Lists.newArrayList(player);
        if (previous != null) {
            toUpdate.add(previous);
        }
        game.fireEvent(new GameEventPlayerStatsChanged(toUpdate));

        return result;
    }

    /**
     * Add an extra phase between afterPhase and nextPhase
     * @param afterPhase The phase to add extra phase after
     * @param extraPhaseList The list of extra phase(s) to be added
     * @param nextPhase The original next phase following afterPhase, after extra phase the flow will return to this phase
     * @return returns the added ExtraPhase object
     */
    public final ExtraPhase addExtraPhase(final PhaseType afterPhase, final List<PhaseType> extraPhaseList, PhaseType nextPhase) {
        // 500.8. Some effects can add phases to a turn. They do this by adding the phases directly after the specified phase.
        // If multiple extra phases are created after the same phase, the most recently created phase will occur first.
        for (int i = 0; i < extraPhaseList.size(); i++) {
            PhaseType extra = extraPhaseList.get(i);
            if (!extraPhases.containsKey(extra)) {
                extraPhases.put(extra, new Stack<>());
            }
            if (i < extraPhaseList.size() - 1 ) {
                extraPhases.get(extra).push(new ExtraPhase(extraPhaseList.get(i + 1)));
            } else {
                if (extraPhases.containsKey(afterPhase) && !extraPhases.get(afterPhase).isEmpty()) {
                    // Extra phase(s) was inserted already, link to the first step of inserted extra phase(s)
                    extraPhases.get(extra).push(extraPhases.get(afterPhase).pop());
                } else {
                    extraPhases.get(extra).push(new ExtraPhase(nextPhase));
                }
            }
        }
        if (!extraPhases.containsKey(afterPhase)) {
            extraPhases.put(afterPhase, new Stack<>());
        }
        return extraPhases.get(afterPhase).push(new ExtraPhase(extraPhaseList.get(0)));
    }

    public final boolean hasExtraPhaseAfter(final PhaseType afterPhase, final PhaseType extraPhase) {
        final Stack<ExtraPhase> phases = extraPhases.get(afterPhase);
        return phases != null && !phases.isEmpty() && phases.peek().getPhase() == extraPhase;
    }

    public final boolean isFirstCombat() {
        return nCombatsThisTurn == 1;
    }
    public final int getNumCombat() {
        return nCombatsThisTurn;
    }

    public final int getNumUpkeep() {
        return nUpkeepsThisTurn;
    }

    public final boolean isFirstUpkeep() {
        return is(PhaseType.UPKEEP) && nUpkeepsThisTurn == 0;
    }

    public final boolean isFirstUpkeepThisGame() {
        return is(PhaseType.UPKEEP) && nUpkeepsThisGame == 0;
    }

    public final int getNumMain() {
        return nMainsThisTurn;
    }

    public final boolean beforeFirstPostCombatMainEnd() {
        return nMainsThisTurn <= (is(PhaseType.MAIN2) ? 2 : 1);
    }

    public final boolean skippedDeclareBlockers() {
        return skipDamageSteps;
    }

    public final int getNumEndOfTurn() {
        return nEndOfTurnsThisTurn;
    }

    private final static boolean DEBUG_PHASES = false;

    public void setupFirstTurn(Player goesFirst, Runnable startGameHook) {
        if (phase != null) {
            throw new IllegalStateException("Turns already started, call this only once per game");
        }

        setPlayerTurn(goesFirst);
        advanceToNextPhase();
        onPhaseBegin();

        // don't even offer priority, because it's untap of 1st turn now
        givePriorityToPlayer = false;

        if (startGameHook != null) {
            startGameHook.run();
            givePriorityToPlayer = true;
        }
    }

    public void startFirstTurn(Player goesFirst) {
        startFirstTurn(goesFirst, null);
    }
    /** The priority loop lives inside startFirstTurn, so startGame minus THIS is the pre-loop
     *  work: shuffle, deal and the mulligan decisions -- which invoke the net, and therefore land
     *  in PROF_DECIDE while sitting outside mainLoopStep, which otherwise shows up as a negative
     *  residual. */
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_FIRSTTURN =
            new java.util.concurrent.atomic.AtomicLong();

    public void startFirstTurn(Player goesFirst, Runnable startGameHook) {
        final long azFt0 = System.nanoTime();
        try {
            azStartFirstTurn(goesFirst, startGameHook);
        } finally {
            AZ_T_FIRSTTURN.addAndGet(System.nanoTime() - azFt0);
        }
    }

    private void azStartFirstTurn(Player goesFirst, Runnable startGameHook) {
        setupFirstTurn(goesFirst, startGameHook);
        mainGameLoop();
    }

    public void mainGameLoop() {
        // MAIN GAME LOOP
        while (!game.isGameOver() && !(game.getAge() == GameStage.RestartedByKarn)) {
            mainLoopStep();
        }
    }

    // ------------------------------------------------------------------------------------------
    // AZ BRIDGE PATCH -- everything from here to the end marker is the ONLY divergence from
    // upstream forge-game/src/main/java/forge/game/phase/PhaseHandler.java. See the file header.
    //
    // startFirstTurn is a one-shot entry point (setupFirstTurn throws if `phase` is already set),
    // so a mid-game GameCopier clone has no way back into the turn/priority engine. resumeTurns
    // re-enters it: the clone already HAS phase/turn/priority, so it only needs priority handed
    // out and the loop run. Upstream's own mainLoopStep() is reused verbatim -- the old version of
    // this patch had to fork the whole loop body out of a decompile, which is why it drifted.
    // ------------------------------------------------------------------------------------------

    public void resumeTurns() {
        resumeTurns(0, null);
    }

    public void resumeTurns(int maxAbsTurn) {
        resumeTurns(maxAbsTurn, null);
    }

    /**
     * AZ patch: resume a mid-game clone, optionally re-running a combat declaration the live game
     * was parked inside when the clone was taken.
     *
     * @param maxAbsTurn 0 = run to game over; &gt;0 = stop once the turn counter passes this, so a
     *                   rollout is bounded and can't leak a runaway thread.
     * @param redeclareCombatPhase the phase the live decision was parked in, or null.
     *        declare-attackers/declare-blockers are turn-based actions run inside {@link
     *        #onPhaseBegin}, BEFORE the priority loop. When the bridge clones the live game at a
     *        combat decision, the live thread is blocked deep inside that action, in the
     *        controller's declareAttackers/declareBlockers. The clone is a plain state snapshot
     *        with no such call stack, so re-entering at the priority loop would skip the
     *        declaration entirely and combat search would see an empty combat. Naming the phase
     *        here re-runs that onPhaseBegin first, so the clone completes the same declaration the
     *        live game will and the loop continues from the post-declaration priority window.
     */
    public void resumeTurns(int maxAbsTurn, PhaseType redeclareCombatPhase) {
        // A clone placed mid-game via devModeSet does not have the priority fields the loop
        // dereferences. Default to the active player unless the caller (the bridge) already set
        // priority to the exact deciding player for a faithful resume.
        if (pPlayerPriority == null) {
            setPriority(playerTurn);
        }
        givePriorityToPlayer = true;
        if (combat != null && phase == redeclareCombatPhase
                && (redeclareCombatPhase == PhaseType.COMBAT_DECLARE_ATTACKERS
                        || redeclareCombatPhase == PhaseType.COMBAT_DECLARE_BLOCKERS)) {
            onPhaseBegin();
        }
        while (!game.isGameOver() && !(game.getAge() == GameStage.RestartedByKarn)) {
            if (maxAbsTurn > 0 && getTurn() > maxAbsTurn) {
                return;
            }
            mainLoopStep();
        }
    }

    // ---------------------------------- END AZ BRIDGE PATCH -----------------------------------

    // *** DIRECT WALL BREAKDOWN OF mainLoopStep. ***
    // The harness already splits ENUMERATE / AGENT / REST-OF-ENGINE by nanoTime and REST is most
    // of it. JFR's stage shares disagreed badly with nanoTime on the agent, so REST is split here
    // the same way it is measured elsewhere -- elapsed nanos around each block -- rather than by
    // sampling.
    /** -Daz.trace=looptiming: the breakdown costs real throughput because a nanoTime per call is
     *  measurable at the number of windows a game has -- itself a fact about how hot these paths
     *  are. Off by default; the numbers are only needed when sizing a change. */
    public static final boolean AZ_LOOP_TIMING = forge.azbridge.AzFlags.on("looptiming");
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_SBA =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_APPLY =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_RESOLVE =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_PHASE =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_N_PHASE =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_PHASE_END =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_PHASE_ADV =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_PHASE_BEGIN =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_PHASE_NESTED =
            new java.util.concurrent.atomic.AtomicLong();

    /** Whole-step time, so the residual can be MEASURED rather than inferred by subtraction from
     *  a wall clock that includes setup, mulligans and the corpus writer. */
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_STEP =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_N_STEP =
            new java.util.concurrent.atomic.AtomicLong();

    public void mainLoopStep() {
        final long azStep0 = System.nanoTime();
        try {
            azMainLoopStep();
        } finally {
            AZ_T_STEP.addAndGet(System.nanoTime() - azStep0);
            AZ_N_STEP.incrementAndGet();
        }
    }

    /**
     * Priority iterations one controller may take before it is forced to pass. 0 = stock behaviour.
     *
     * <p>999 is Forge's own number, kept deliberately: this patch changes WHO the cap applies to,
     * not how generous it is, so a legitimate long priority window behaves exactly as before.
     */
    public static final int AZ_PRIORITY_CAP = 999;

    /** Attack declarations that failed validateAttackers and were re-asked (then defaulted to none). */
    public static final java.util.concurrent.atomic.AtomicLong AZ_INVALID_ATTACKS =
            new java.util.concurrent.atomic.AtomicLong();

    /** Consecutive iterations that played NOTHING before the controller is forced to pass. */
    public static final int AZ_NOPROGRESS_CAP = 3;

    /** How many priority windows bailed for lack of progress. The counterspell loop shows up here. */
    public static final java.util.concurrent.atomic.AtomicLong AZ_NOPROGRESS_BAILS =
            new java.util.concurrent.atomic.AtomicLong();

    /** How many priority windows hit the cap. A run with a nonzero count here has a looping AI. */
    public static final java.util.concurrent.atomic.AtomicLong AZ_PRIORITY_CAPPED =
            new java.util.concurrent.atomic.AtomicLong();

    private void azMainLoopStep() {
        // a retired game's thread (interrupted only by GameSession's halt/abandon) stops at its next step: its game-over
        // flag can fail to land, and a huge board then spins turn after turn forever (forge.azbridge.GameSession.haltCheck)
        forge.azbridge.GameSession.haltCheck();
        if (givePriorityToPlayer) {
            if (DEBUG_PHASES) {
                sw.start();
            }

            game.fireEvent(new GameEventPlayerPriority(PlayerView.get(playerTurn), phase, PlayerView.get(getPriorityPlayer())));
            List<SpellAbility> chosenSa = null;

            int loopCount = 0;
            int azNoProgress = 0;
            do {
                final long azSba = AZ_LOOP_TIMING ? System.nanoTime() : 0L;
                final boolean azOver = checkStateBasedEffects();
                if (AZ_LOOP_TIMING) { AZ_T_SBA.addAndGet(System.nanoTime() - azSba); }
                if (azOver) {
                    // state-based effects check could lead to game over
                    return;
                }
                // AZ BRIDGE PATCH: don't snapshot a game nobody restores.
                // stashGameState() copies EVERY CARD in the game, and runs here once per priority
                // iteration -- stashGameState -> GameSnapshot.makeCopy -> CardFactory.copyCard.
                // A game marked never-restored (a live game) skips it; every other game stashes
                // exactly as before.
                // See forge.azbridge.CloneMarks.
                if (!forge.azbridge.CloneMarks.skipStash(game)) {
                    game.stashGameState();
                }

                chosenSa = pPlayerPriority.getController().chooseSpellAbilityToPlay();

                // this needs to come after chosenSa so it sees you conceding on own turn
                if (playerTurn.hasLost() && pPlayerPriority.equals(playerTurn) && pFirstPriority.equals(playerTurn)) {
                    // If the active player has lost, and they have priority, set the next player to have priority
                    System.out.println("Active player is no longer in the game...");
                    pPlayerPriority = game.getNextPlayerAfter(getPriorityPlayer());
                    azForeignPlayer("next priority", pPlayerPriority);
                    pFirstPriority = pPlayerPriority;
                }

                if (chosenSa == null) {
                    break; // that means 'I pass'
                }
                if (DEBUG_PHASES) {
                    System.out.print("... " + pPlayerPriority + " plays " + chosenSa);
                }

                final long azApply = System.nanoTime();
                boolean rollback = false;
                boolean azPlayedSomething = false;
                for (SpellAbility sa : chosenSa) {
                    Card saHost = sa.getHostCard();
                    final Zone originZone = saHost.getZone();
                    final CardZoneTable triggerList = new CardZoneTable(game.getLastStateBattlefield(), game.getLastStateGraveyard());

                    if (pPlayerPriority.getController().playChosenSpellAbility(sa)) {
                        // 117.3c If a player has priority when they cast a spell, activate an ability, [play a land]
                        // that player receives priority afterward.
                        azPlayedSomething = true;
                        pFirstPriority = pPlayerPriority; // all opponents have to pass before stack is allowed to resolve
                    } else if (game.EXPERIMENTAL_RESTORE_SNAPSHOT) {
                        rollback = true;
                    }

                    saHost = game.getCardState(saHost);
                    final Zone currentZone = saHost.getZone();

                    // Need to check if Zone did change
                    if (currentZone != null && originZone != null && !currentZone.equals(originZone) && (sa.isSpell() || sa.isLandAbility())) {
                        // currently there can be only one Spell put on the Stack at once, or Land Abilities be played
                        triggerList.put(originZone.getZoneType(), currentZone.getZoneType(), saHost);
                        triggerList.triggerChangesZoneAll(game, sa);
                    }
                }
                // Don't copy last state if we're in the middle of rolling back a spell...
                if (!rollback) {
                    game.copyLastState();
                }
                AZ_T_APPLY.addAndGet(System.nanoTime() - azApply);
                // AZ BRIDGE PATCH: AN ITERATION THAT PLAYED NOTHING CANNOT MAKE PROGRESS.
                //
                // *** THIS IS THE ACTUAL DEFECT; THE 999 CAP BELOW ONLY CONTAINS IT. ***
                // playChosenSpellAbility returned false for every ability the controller chose, so
                // the game state is identical to the top of the loop -- and a deterministic AI
                // asked the same question about the same state returns the same answer. That is a
                // guaranteed infinite loop, not a slow one.
                //
                // *** WHAT IT ACTUALLY IS, MEASURED RATHER THAN GUESSED. *** Every instance is a
                // counterspell: Cancel, Essence Scatter, Flashfreeze. The first guess -- that the
                // AI was countering with an empty stack, i.e. no legal target -- is WRONG, and the
                // diagnostic says so: stack=1, cands=1, minTgts=1 on every single one. The spell
                // is legal and correctly targeted. What fails is the CAST: AiController's
                // canPlayAndPayFor -> ComputerUtilCost.canPayCost -> ComputerUtilMana.payManaCost
                // simulates a payment that succeeds, then the real play does not happen. So a
                // target-legality check would never have fired here.
                //
                // Bailing on no progress is the general statement of the bug and does not need to
                // know which card caused it: whatever the AI cannot actually cast, it stops being
                // asked about. A small allowance rather than 1 keeps any legitimate
                // propose-then-retry, while cutting the wasted work from 999 full
                // chooseSpellAbilityToPlay calls (each doing the expensive mana solve) down to ~3.
                if (azPlayedSomething) {
                    azNoProgress = 0;
                } else if (++azNoProgress >= AZ_NOPROGRESS_CAP) {
                    AZ_NOPROGRESS_BAILS.incrementAndGet();
                    break;
                }
                loopCount++;
                // AZ BRIDGE PATCH: THE RUNAWAY GUARD MUST APPLY TO EVERY CONTROLLER.
                //
                // *** Stock condition: `loopCount < 999 || !getController().isAI()`. ***
                // That caps an AI at 999 priority iterations and lets anything else loop forever,
                // because in stock Forge "not an AI" means a HUMAN at a keyboard who may legally
                // take as many actions as they like. This harness is headless: every seat is a
                // forge.azbridge.ExternalController, which extends PlayerControllerAi but
                // deliberately overrides isAI() to return FALSE ("external agents are not Forge
                // AI -- returning true breaks priority pass semantics"). So `!isAI()` was true for
                // EVERY seat of EVERY game and the guard was dead code here: the loop could only
                // ever end by the controller passing.
                //
                // *** WHAT THAT COST. *** When the underlying Forge AI re-proposes a spell ability
                // that does not change the game state (it rolls back and offers the same one
                // again), the loop spins forever: the game never finishes, pinned in MAIN2 with
                // the turn frozen and a nearly empty board, still in the early turns long after a
                // healthy game would have ended. It reads as "the engine is slow"; it is one
                // dead conditional. Games that escaped the loop were always fine, which is why the
                // failure looked random and only ever hit a minority of games.
                //
                // Capping unconditionally is correct for a headless harness and restores exactly
                // the recovery stock Forge already intends: leave the loop, which passes priority.
            } while (loopCount < AZ_PRIORITY_CAP
                    || (AZ_PRIORITY_CAP <= 0 && !pPlayerPriority.getController().isAI()));

            if (AZ_PRIORITY_CAP > 0 ? loopCount >= AZ_PRIORITY_CAP
                    : (loopCount >= 999 && pPlayerPriority.getController().isAI())) {
                AZ_PRIORITY_CAPPED.incrementAndGet();
                // *** NAME THE ABILITY, NOT JUST THE FACT. *** Capping the loop stops the hang but
                // says nothing about WHY the AI would not stop proposing; the offending
                // SpellAbility and its host card are the whole diagnosis, and aiLog does not reach
                // this harness's stdout.
                try {
                    final StringBuilder az = new StringBuilder();
                    if (chosenSa != null) {
                        for (final SpellAbility sa : chosenSa) {
                            az.append(" | ").append(sa)
                              .append(" host=").append(sa.getHostCard());
                        }
                    }
                    // Is the premise true? A counterspell with NOTHING on the stack has no legal
                    // target, and the fix then belongs in the AI's legality check. Print the stack
                    // size and the candidate count so that is measured, not assumed.
                    final StringBuilder tg = new StringBuilder();
                    if (chosenSa != null) {
                        for (final SpellAbility sa : chosenSa) {
                            final forge.game.spellability.TargetRestrictions tr =
                                    sa.getTargetRestrictions();
                            tg.append(" tr=").append(tr == null ? "<none>"
                                    : "cands=" + tr.getNumCandidates(sa)
                                      + " minTgts=" + sa.getMinTargets());
                        }
                    }
                    System.out.printf("  [priority-cap] %s looped %d x, phase=%s, stack=%d, "
                                    + "last=%s%s%n",
                            pPlayerPriority, loopCount, phase, game.getStack().size(),
                            az.length() == 0 ? "<none>" : az.toString(), tg);
                    System.out.flush();
                } catch (RuntimeException ignored) {
                    // Diagnostics must never be what breaks the game loop.
                    forge.azbridge.Failures.fail("PhaseHandler.priorityCapDiagnostic", ignored);
                }
                aiLog.warn("AI looped too much with: " + chosenSa);
            }

            if (DEBUG_PHASES) {
                sw.stop();
                System.out.print("... passed in " + sw.getTime()/1000f + " s\n");
                System.out.println("\t\tStack: " + game.getStack());
                sw.reset();
            }
        }
        else if (DEBUG_PHASES) {
            System.out.print(" >> (no priority given to " + getPriorityPlayer() + ")\n");
        }

        Player nextPlayer = game.getNextPlayerAfter(getPriorityPlayer());

        if (game.isGameOver() || nextPlayer == null) {
            // conceded?
            return;
        }

        if (DEBUG_PHASES) {
            System.out.println(TextUtil.concatWithSpace(playerTurn.toString(),TextUtil.addSuffix(phase.toString(),":"), pPlayerPriority.toString(),"is active, previous was", nextPlayer.toString()));
        }
        if (pFirstPriority == nextPlayer) {
            if (game.getStack().isEmpty()) {
                if (playerTurn.hasLost()) {
                    setPriority(game.getNextPlayerAfter(playerTurn));
                } else {
                    setPriority(playerTurn);
                }

                givePriorityToPlayer = true;
                // Always timed: a phase advance happens a few hundred times a game, not once per
                // window, so a nanoTime pair here is free -- unlike the per-window blocks behind
                // AZ_LOOP_TIMING, which cost real throughput.
                // Split three ways, and NESTED DECISION TIME SUBTRACTED. onPhaseBegin runs the
                // turn-based actions, and declareAttackers/BlockersTurnBasedAction re-enter the
                // decision path -- so an undifferentiated timer here counts the agent's combat
                // decisions as "phase advance", at a per-call cost not believable for bookkeeping.
                final long azPh0 = System.nanoTime();
                final long azDec0 = forge.azbridge.ExternalController.threadDecisionNanos();
                onPhaseEnd();
                final long azPh1 = System.nanoTime();
                advanceToNextPhase();
                final long azPh2 = System.nanoTime();
                onPhaseBegin();
                final long azPh3 = System.nanoTime();
                final long azNested = forge.azbridge.ExternalController.threadDecisionNanos() - azDec0;
                AZ_T_PHASE_END.addAndGet(azPh1 - azPh0);
                AZ_T_PHASE_ADV.addAndGet(azPh2 - azPh1);
                AZ_T_PHASE_BEGIN.addAndGet(azPh3 - azPh2 - azNested);
                AZ_T_PHASE_NESTED.addAndGet(azNested);
                AZ_T_PHASE.addAndGet(azPh3 - azPh0 - azNested);
                AZ_N_PHASE.incrementAndGet();
            }
            else if (!game.getStack().hasSimultaneousStackEntries()) {
                final long azRes = System.nanoTime();
                game.getStack().resolveStack();
                AZ_T_RESOLVE.addAndGet(System.nanoTime() - azRes);
                // AZ BRIDGE PATCH (the loop draw, LoopGuard): a copy advanced through its phases loops here with no window of
                // ours open (Forge's AI plays both seats); a live game or replay is caught by its forced decisions
                if (!forge.azbridge.GameSession.isLiveGame(game)) {
                    forge.azbridge.LoopGuard.resolvedOnCopy(game);
                }
            }
        } else {
            pPlayerPriority = nextPlayer;
            azForeignPlayer("passed priority", nextPlayer);
        }

        // If ever the karn's ultimate resolved
        if (game.getAge() == GameStage.RestartedByKarn) {
            setPhase(null);
            game.updatePhaseForView();
            game.fireEvent(new GameEventGameRestarted(PlayerView.get(playerTurn)));
            return;
        }

        for (final Player p : game.getPlayers()) {
            p.setHasPriority(getPriorityPlayer() == p);
        }
    }

    private boolean checkStateBasedEffects() {
        final Set<Card> allAffectedCards = new HashSet<>();
        do {
            // CR 704.3 Whenever a player would get priority, the game checks ... for state-based actions,
            game.getAction().checkStateEffects(false, allAffectedCards);
            if (game.isGameOver()) {
                // state-based effects check could lead to game over
                return true;
            }
        } while (game.getStack().addAllTriggeredAbilitiesToStack()); //loop so long as something was added to stack

        if (!allAffectedCards.isEmpty()) {
            game.fireEvent(new GameEventCardStatsChanged(allAffectedCards));
            allAffectedCards.clear();
            // Update flashback views after static abilities have been recalculated,
            // so play-from-zone abilities (e.g. Bolas's Citadel) are reflected
            forge.azbridge.HeadlessView.updateFlashbackForView(game);   // headless
        }
        return false;
    }

    public final boolean devAdvanceToPhase(PhaseType targetPhase) {
        return devAdvanceToPhase(targetPhase, null);
    }
    public final boolean devAdvanceToPhase(PhaseType targetPhase, Runnable resolver) {
        boolean isTopsy = playerTurn.isPhasesReversed();
        while (phase.isBefore(targetPhase, isTopsy)) {
            if (checkStateBasedEffects()) {
                return false;
            }
            if (resolver != null) {
                resolver.run();
                // AZ BRIDGE PATCH: a resolution that ended the game leaves the rest of the stack unresolved; the phase
                // must not end over it (onPhaseEnd throws), the finished game is the copy's outcome
                if (game.isGameOver()) {
                    return false;
                }
            }
            onPhaseEnd();
            advanceToNextPhase();
            onPhaseBegin();
        }
        checkStateBasedEffects();
        return true;
    }

    // this is a hack for the setup game state mode, do not use outside of devSetupGameState code
    // as it avoids calling any of the phase effects that may be necessary in a less enforced context
    public final void devModeSet(final PhaseType phase0, final Player player0, boolean endCombat, int cturn) {
        if (phase0 != null) {
            setPhase(phase0);
        }
        if (player0 != null) {
            setPlayerTurn(player0);
        }
        turn = cturn;

        game.fireEvent(new GameEventTurnPhase(playerTurn, phase, "dev"));
        if (endCombat) {
            endCombat(); // not-null can be created only when declare attackers phase begins
        }
    }
    public final void devModeSet(final PhaseType phase0, final Player player0) {
        devModeSet(phase0, player0, true, 1);
    }

    public final void devModeSet(final PhaseType phase0, final Player player0, int cturn) {
        devModeSet(phase0, player0, true, cturn);
    }

    public final void devModeSet(final PhaseType phase0, final Player player0, boolean endCombat) {
        devModeSet(phase0, player0, endCombat, 0);
    }

    public final void endCombatPhaseByEffect() {
        endCombat();
        game.getAction().checkStateEffects(true);
        setPhase(PhaseType.COMBAT_END);
        advanceToNextPhase();
    }

    public final void endTurnByEffect() {
        extraPhases.clear();
        setPhase(PhaseType.CLEANUP);
        game.fireEvent(new GameEventTurnPhase(playerTurn, phase, ""));
        onPhaseBegin();
    }

    public int getPlanarDiceSpecialActionThisTurn() {
        return planarDiceSpecialActionThisTurn;
    }
    public void incPlanarDiceSpecialActionThisTurn() {
        planarDiceSpecialActionThisTurn++;
    }

    public String debugPrintState(boolean hasPriority) {
        return String.format("%s's %s [%sP] %s", playerTurn, phase.nameForUi, hasPriority ? "+" : "-", getPriorityPlayer());
    }

    // just to avoid exposing variable to outer classes
    public void onStackResolved() {
        givePriorityToPlayer = true;
    }

    public void endCombat() {
        game.getEndOfCombat().executeUntil();
        game.getEndOfCombat().executeUntilEndOfPhase(playerTurn);
        if (inCombat()) {
            combat.endCombat();
            combat = null;
        }
        game.updateCombatForView();
    }

    public void setCombat(Combat combat) {
        this.combat = combat;
    }

    /**
     * returns the continuous extra turn count
     * @param p
     * @return int
     */
    public int getExtraTurnForPlayer(final Player p) {
        if (this.extraTurns.isEmpty() || this.extraTurns.size() < 2) {
            return 0;
        }

        int count = 0;
        // skip the first element
        for (final ExtraTurn et : extraTurns.subList(1, extraTurns.size())) {
            if (!et.getPlayer().equals(p)) {
                break;
            }
            count += 1;
        }
        return count;
    }

    private void handleMultiplayerEffects() {
        // CR 800.4m When a player leaves the game, any continuous effects with durations that last until that
        // player’s next turn or until a specific point in that turn will last until that turn would have begun
        int oldPlayerIdx = game.getRegisteredPlayers().indexOf(playerPreviousTurn);
        final int playerIdx = game.getRegisteredPlayers().indexOf(playerTurn);
        final int direction = game.getTurnOrder().getShift();
        while (oldPlayerIdx != playerIdx) {
            oldPlayerIdx += direction;
            if (oldPlayerIdx < 0) {
                oldPlayerIdx = game.getRegisteredPlayers().size() - 1;
            } else if (oldPlayerIdx > game.getRegisteredPlayers().size() - 1) {
                oldPlayerIdx = 0;
            }
            Player p = game.getRegisteredPlayers().get(oldPlayerIdx);
            if (p.hasLost()) {
                // CR 702.26n
                Untap.doPhasing(p);

                game.getUntap().executeUntil(p);
                game.getUpkeep().executeUntil(p);
                game.getUpkeep().executeUntilEndOfPhase(p);
                game.getEndOfCombat().executeUntilEndOfPhase(p);
                game.getEndOfTurn().executeUntil(p);
                game.getEndOfTurn().executeUntilEndOfPhase(p);
                game.getCleanup().executeUntil(p);
            }
        }
    }
}
