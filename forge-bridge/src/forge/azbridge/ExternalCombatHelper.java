package forge.azbridge;

import forge.game.GameEntity;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.player.Player;
import forge.game.zone.ZoneType;
import forge.util.collect.FCollectionView;

import java.util.ArrayList;
import java.util.List;

/**
 * Combat is exposed to the agent (and to MCTS search) as a two-stage sequence:
 *   Stage 1 ("gate", asked ONCE): done attacking/blocking, or attack/block at all this step.
 *   Stage 2 ("pick", looped): given we've committed to attacking/blocking, which
 *     (creature, target) pairing to add next, or done -- repeated until "done" or no
 *     legal pairings remain.
 * Bundling creature+target into a single pick-stage move means every candidate is a
 * concrete, simulatable action, so the bridge can score each one via GameStateEvaluator
 * exactly like it scores candidate spells.
 *
 * The gate is asked once, not before every creature added, because the gate decisions
 * would otherwise be identical in shape each time (attack-at-all y/n) yet still cost a
 * full extra search ply per attacker -- caching that commitment after the first ask
 * turns "2 decisions per attacker" into "1 decision total + 1 per attacker". The gate's
 * only job is the binary "commit or not" choice, which matters for PUCT: bundled into a
 * flat "done, or attack-with-X, attack-with-Y, ..." list, N separate "attack with
 * creature i" children compete against each other for visits, so a single "done" node
 * can win the visit-count argmax purely because it isn't diluted across siblings -- even
 * when attacking, in aggregate, is clearly preferred by the policy prior. Once that
 * commitment is made once, up front, "which creature next, or am I done adding more" is
 * a lower-stakes decision and reverting to a flat pick-or-stop list there is fine.
 */
final class ExternalCombatHelper {
    private ExternalCombatHelper() {}

    /** Times the attack pick loop had to force "done" because a declaration did not stick. */
    static final java.util.concurrent.atomic.AtomicInteger ATTACK_LOOP_GUARD =
            new java.util.concurrent.atomic.AtomicInteger();

    /** Times the block pick loop had to force "done" because a declaration did not stick. */
    static final java.util.concurrent.atomic.AtomicInteger BLOCK_LOOP_GUARD =
            new java.util.concurrent.atomic.AtomicInteger();

    /**
     * Identity of a (blocker, attacker) block pairing, for the block loop's progress guard.
     *
     * The block guard CANNOT key on the blocker alone the way the attack guard keys on the
     * attacker. availableBlockers admits a creature while
     * CombatUtil.canBlockMoreCreatures(card, combat.getAllBlockers()) holds, so a creature that may
     * block an additional creature is LEGITIMATELY re-offered after it has already blocked -- and a
     * blocker-keyed guard would read that as a stuck declaration and cut multi-blocks off. Only the
     * same PAIRING coming back round means the declaration failed to take.
     */
    private static long blockPairKey(Pairing p) {
        int blockerId = p.primary == null ? -1 : p.primary.getId();
        int attackerId = (p.target instanceof Card) ? ((Card) p.target).getId() : -1;
        return ((long) blockerId << 32) | (attackerId & 0xffffffffL);
    }

    /** A single legal combat assignment: {@code primary} attacks/blocks {@code target}. */
    static final class Pairing {
        final Card primary;
        final GameEntity target;

        Pairing(Card primary, GameEntity target) {
            this.primary = primary;
            this.target = target;
        }
    }

    /** Legal (attacker, defender) pairings for attackers not yet declared, in stable order. */
    static List<Pairing> attackPairings(Player player, Combat combat) {
        List<Pairing> pairs = new ArrayList<>();
        CardCollection possible = CombatUtil.getPossibleAttackers(player);
        for (Card attacker : possible) {
            if (combat.isAttacking(attacker)) {
                continue;
            }
            for (GameEntity def : combat.getDefenders()) {
                if (CombatUtil.canAttack(attacker, def)) {
                    pairs.add(new Pairing(attacker, def));
                }
            }
        }
        return pairs;
    }

    /** Legal (blocker, attacker) pairings still available to declare, in stable order. */
    static List<Pairing> blockPairings(Player defender, Combat combat) {
        List<Pairing> pairs = new ArrayList<>();
        CardCollection attackers = combat.getAttackers();
        if (attackers.isEmpty()) {
            return pairs;
        }
        for (Card blocker : availableBlockers(defender, combat)) {
            for (Card attacker : attackers) {
                // CombatUtil.canBlock(Card, Card, Combat) takes (attacker, blocker, combat) --
                // NOT (blocker, attacker, combat). Passing them the other way silently rejects
                // every legal pairing (no pairing ever came back true, including flier-vs-flier
                // match-ups, until this was corrected).
                if (CombatUtil.canBlock(attacker, blocker, combat)) {
                    pairs.add(new Pairing(blocker, attacker));
                }
            }
        }
        return pairs;
    }

    static void declareAttackers(ExternalChoiceWaiter waiter, Player player, Combat combat) {
        combat.initConstraints();
        List<Pairing> pairs = attackPairings(player, combat);
        if (pairs.isEmpty()) {
            return;
        }

        // *** NO GATE STAGE -- removed 2026-08-01. ***
        // There used to be a stage-1 "Attack this step?" yes/no ahead of the pick loop. It was
        // redundant, since the loop's option 0 is already "done attacking": declining the gate and
        // immediately picking "done" are the same decision asked twice. Worse, it was harmful --
        // the gate options carry NO entity, so candidates_have_real_entity() is false and the
        // decision routes to the flat MAX_ACTIONS policy head instead of score_candidates.
        // Gates were a large share of all combat decisions, and every one of them was being put
        // to the head that has no combat training at all.
        //
        // Looped: which creature next, or done adding more. Re-fetches pairs each iteration since
        // the legal set shrinks as attackers get committed.
        //
        // LOOP GUARD. attackPairings drops a creature ONLY when combat.isAttacking(it) is true, so
        // the loop's sole progress guarantee is that addAttacker actually sticks. It does not
        // always: with an attack tax on the board -- Propaganda, Ghostly Prison, Norn's Annex,
        // Sphere of Safety -- declaring costs mana, and a declaration whose cost goes unpaid leaves
        // the creature NOT attacking. It is re-offered next iteration, picked again, and the loop
        // spins forever, taking the game thread with it.
        //
        // So: remember every creature handed to addAttacker. If one comes back round, its
        // declaration did not take and no number of retries will change that -- force "done
        // attacking" instead of re-picking it.
        //
        // Deliberately breaks the whole loop rather than filtering the stuck creature out and
        // continuing. Under an attack tax the reason one creature could not be declared is usually
        // that the tax is unpayable, which applies equally to the rest, so carrying on would re-ask
        // a question whose answer is already known. If a case shows up where the others really were
        // still declarable, filter-and-continue is the alternative.
        java.util.Set<Integer> attempted = new java.util.HashSet<>();
        while (true) {
            pairs = attackPairings(player, combat);
            if (pairs.isEmpty()) {
                break;
            }
            boolean declarationStuck = false;
            for (Pairing p : pairs) {
                if (p.primary != null && attempted.contains(p.primary.getId())) {
                    declarationStuck = true;
                    break;
                }
            }
            if (declarationStuck) {
                // Announce once. A guard that fires silently is indistinguishable from a loop that
                // never happened, and this one is hiding a real rules interaction worth knowing
                // about -- if the counter climbs, the attack-cost path is what to look at.
                if (ATTACK_LOOP_GUARD.incrementAndGet() == 1) {
                    System.out.println("[combat] attacker re-offered after being declared (attack "
                            + "cost unpaid?) -- forcing 'done attacking' to break the loop");
                }
                break;
            }
            List<ExternalDecisionOption> pickOptions = new ArrayList<>();
            pickOptions.add(ExternalDecisionOption.pass("done attacking"));
            for (int i = 0; i < pairs.size(); i++) {
                pickOptions.add(attackOption(i + 1, pairs.get(i)));
            }
            int pickChoice = waiter.wait("combat_attack", "Attack with which creature?", pickOptions);
            if (pickChoice <= 0) {
                break;
            }
            int idx = pickChoice - 1;
            if (idx < 0 || idx >= pairs.size()) {
                break;
            }
            Pairing chosen = pairs.get(idx);
            if (chosen.primary != null) {
                attempted.add(chosen.primary.getId());
            }
            combat.addAttacker(chosen.primary, chosen.target);
        }
    }

    static void declareBlockers(ExternalChoiceWaiter waiter, Player defender, Combat combat) {
        List<Pairing> pairs = blockPairings(defender, combat);
        if (pairs.isEmpty()) {
            return;
        }

        // No gate stage -- see declareAttackers for why. Option 0 below is "done blocking".
        //
        // LOOP GUARD, mirroring declareAttackers: the loop only terminates because addBlocker
        // removes pairings from the next blockPairings call, so a declaration that fails to take
        // leaves the pairing on offer, it gets picked again, and the loop spins forever with the
        // game thread inside it.
        //
        // Keyed on the PAIRING, not the blocker -- see blockPairKey. A blocker-keyed guard would
        // misread a legal multi-block as a stuck declaration.
        java.util.Set<Long> attempted = new java.util.HashSet<>();
        while (true) {
            pairs = blockPairings(defender, combat);
            if (pairs.isEmpty()) {
                break;
            }
            boolean declarationStuck = false;
            for (Pairing p : pairs) {
                if (attempted.contains(blockPairKey(p))) {
                    declarationStuck = true;
                    break;
                }
            }
            if (declarationStuck) {
                if (BLOCK_LOOP_GUARD.incrementAndGet() == 1) {
                    System.out.println("[combat] block pairing re-offered after being declared "
                            + "-- forcing 'done blocking' to break the loop");
                }
                break;
            }
            List<ExternalDecisionOption> pickOptions = new ArrayList<>();
            pickOptions.add(ExternalDecisionOption.pass("done blocking"));
            for (int i = 0; i < pairs.size(); i++) {
                pickOptions.add(blockOption(i + 1, pairs.get(i)));
            }
            int pickChoice = waiter.wait("combat_block", "Block with which creature?", pickOptions);
            if (pickChoice <= 0) {
                break;
            }
            int idx = pickChoice - 1;
            if (idx < 0 || idx >= pairs.size()) {
                break;
            }
            Pairing chosen = pairs.get(idx);
            attempted.add(blockPairKey(chosen));
            combat.addBlocker((Card) chosen.target, chosen.primary);
        }
    }

    private static ExternalDecisionOption attackGateOption() {
        return new ExternalDecisionOption(1, "Attack", "attack_gate", -1, "", false);
    }

    private static ExternalDecisionOption blockGateOption() {
        return new ExternalDecisionOption(1, "Block", "block_gate", -1, "", false);
    }

    private static ExternalDecisionOption attackOption(int moveId, Pairing pair) {
        String desc = "Attack " + ExternalDecisionSupport.describeEntity(pair.target)
                + " with " + ExternalDecisionSupport.describeCard(pair.primary);
        Player attackerController = pair.primary.getController();
        boolean targetIsPlayer = pair.target instanceof Player;
        boolean targetOwned;
        if (pair.target instanceof Player p) {
            targetOwned = p.equals(attackerController);
        } else if (pair.target instanceof Card c) {
            targetOwned = attackerController != null && attackerController.equals(c.getController());
        } else {
            targetOwned = false;
        }
        ExternalDecisionOption o = new ExternalDecisionOption(moveId, desc, "attack",
                pair.primary.getId(), pair.target.getId(),
                pair.primary.getName(), false,
                false, true,
                targetIsPlayer, targetOwned);
        // Attacking a PLANESWALKER is a card-vs-card pairing; attacking a PLAYER is one-to-many,
        // and gets the defense summary instead. Neither case is left empty -- an unfilled block
        // trains as legitimate zeros and reports nothing.
        if (pair.target instanceof Card tc) {
            o.interactFeat = CandidateFeatures.combatPairing(pair.primary, tc);
        } else if (pair.target instanceof Player dp) {
            o.interactFeat = CandidateFeatures.attackPairing(pair.primary, dp);
        }
        return o;
    }

    private static ExternalDecisionOption blockOption(int moveId, Pairing pair) {
        Card attacker = (Card) pair.target;
        String desc = "Block " + ExternalDecisionSupport.describeCard(attacker)
                + " with " + ExternalDecisionSupport.describeCard(pair.primary);
        Player blockerController = pair.primary.getController();
        boolean secondaryOwned = blockerController != null && blockerController.equals(attacker.getController());
        ExternalDecisionOption o = new ExternalDecisionOption(moveId, desc, "block",
                pair.primary.getId(), attacker.getId(),
                pair.primary.getName(), false,
                false, true,
                false, secondaryOwned);
        // THE DECISION THIS BLOCK EXISTS FOR: blocker vs attacker, resolved rather than implied.
        o.interactFeat = CandidateFeatures.combatPairing(pair.primary, attacker);
        return o;
    }

    private static List<Card> availableBlockers(Player defender, Combat combat) {
        List<Card> out = new ArrayList<>();
        CardCollectionView battlefield = defender.getCardsIn(ZoneType.Battlefield);
        for (Card card : battlefield) {
            if (!card.isCreature()) {
                continue;
            }
            if (!CombatUtil.canBlock(card, combat)) {
                continue;
            }
            // *** THE AGENT COULD ONLY EVER BLOCK WITH ONE CREATURE PER COMBAT. ***
            // This passed combat.getAllBlockers() -- EVERY blocker assigned anywhere in the combat,
            // by anyone. canBlockMoreCreatures asks whether THIS card can block MORE creatures
            // given the attackers it is ALREADY blocking, so the argument has to be per-card. With
            // the global list, the moment any creature was assigned the list became non-empty and
            // the check returned false for every remaining creature (a vanilla creature blocks at
            // most one attacker). availableBlockers then came back empty, blockPairings returned
            // nothing, and declareBlockers' loop exited after a single pick.
            //
            // Before the fix every agent block window was the only window of its combat: the agent
            // never blocked twice, even with several distinct blockers still on offer. The loop
            // guard never fired, because nothing was stuck -- the pairing list was legitimately
            // empty.
            //
            // Forge's own seat was unaffected: it declares blocks in bulk through
            // PlayerControllerAi, not through this loop, which is why forge rows showed real double
            // blocks while the agent's never did.
            if (!CombatUtil.canBlockMoreCreatures(card, combat.getAttackersBlockedBy(card))) {
                continue;
            }
            out.add(card);
        }
        return out;
    }
}
