package forge.azbridge;

import forge.LobbyPlayer;
import forge.ai.PlayerControllerAi;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.player.DelayedReveal;
import forge.game.player.Player;
import forge.game.player.PlayerActionConfirmMode;
import forge.game.replacement.ReplacementEffect;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.WrappedAbility;
import forge.util.collect.FCollectionView;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * What does uniform random play do on these decks? A seat that plays at random, the calibration's anchor
 * (docs/design_calibration_2026-12-09.md).
 *
 * <p>*** THE SPECIFICATION IS XMAGE'S OWN RANDOM PLAYER (SimulatedPlayerMCTS), DECISION FOR DECISION. *** The same random
 * player must sit in both engines, or a result against it cannot be compared across them. XMage's randomises exactly
 * these and leaves every other decision to its base AI, so this class randomises the same ones and leaves the rest to
 * Forge's AI ({@code super}): mana payment, combat damage assignment, scry, discard, London-mulligan bottoming.
 * <ul>
 *   <li>priority: uniform over the playable spells and abilities ({@link LegalMoves#enumerateLegalFor}, what our pilot is
 *   offered) and pass; the chosen one's targets uniform (below) and X uniform over what the mana allows; one that cannot
 *   be targeted is struck and the draw repeated, as XMage draws only from options that can be played;</li>
 *   <li>attacks: a uniform random subset of the creatures able to attack the opponent;</li>
 *   <li>blocks: each creature able to block independently uniform over the attackers and "no block";</li>
 *   <li>targets and multi-choices: random members until the minimum, then each further one kept with the stopping chance
 *   XMage uses (1 / (remaining + 1));</li>
 *   <li>mulligan, "may" (optional triggers, confirmations), piles, binary choices: a coin flip;</li>
 *   <li>modes, numbers, X announcements, replacement order, simultaneous-trigger order: uniform.</li>
 * </ul>
 * An attack or block Forge rules illegal is drawn again (at most {@link #REDRAWS} times), then left to Forge's AI, and
 * every such fallback is counted ({@link #FALLBACKS}) so a run says how often the spec could not be followed.
 *
 * <p>Randomness comes from Forge's per-thread {@code MyRandom}, which each game seeds, so a random game reproduces from
 * its seed.
 */
public final class RandomController extends PlayerControllerAi {
    static final int REDRAWS = 20;
    /** attacks or blocks left to Forge's AI after REDRAWS illegal random draws */
    public static final java.util.concurrent.atomic.AtomicLong FALLBACKS = new java.util.concurrent.atomic.AtomicLong();

    public RandomController(Game game, Player p, LobbyPlayer lp) {
        super(game, p, lp);
    }

    private static Random rnd() {
        return forge.util.MyRandom.getRandom();
    }

    private static <T> T pick(List<T> xs) {
        return xs.get(rnd().nextInt(xs.size()));
    }

    /** Random members of {@code options}: up to {@code min}, then each further one kept unless the stop draw says not. */
    private static <T> List<T> randomSubset(List<T> options, int min, int max) {
        final List<T> pool = new ArrayList<>(options);
        Collections.shuffle(pool, rnd());
        final List<T> out = new ArrayList<>();
        final int hi = Math.min(max, pool.size());
        while (out.size() < hi) {
            if (out.size() >= min && rnd().nextInt(pool.size() - out.size() + 1) == 0) {
                break;
            }
            out.add(pool.get(out.size()));
        }
        return out;
    }

    /** Random legal targets for an ability and every sub-ability in its chain; false when a minimum cannot be met. */
    private static boolean randomTargets(SpellAbility sa) {
        for (SpellAbility s = sa; s != null; s = s.getSubAbility()) {
            if (!s.usesTargeting()) {
                continue;
            }
            // clearTargets, not resetTargets: it also computes the amount a "divided as you choose" spell splits
            s.clearTargets();
            final List<GameObject> legal = new ArrayList<>();
            for (GameEntity e : s.getTargetRestrictions().getAllCandidates(s)) {
                if (s.canTarget(e)) {
                    legal.add(e);
                }
            }
            final boolean divided = s.isDividedAsYouChoose() && s.getDividedValue() != null;
            // each target of a divided spell takes at least 1, so no more targets than the amount
            final int maxT = divided ? Math.min(s.getMaxTargets(), s.getDividedValue()) : s.getMaxTargets();
            final List<GameObject> chosen = randomSubset(legal, s.getMinTargets(), maxT);
            for (GameObject o : chosen) {
                s.getTargets().add(o);
            }
            if (!s.isTargetNumberValid()) {
                return false;
            }
            if (divided && !chosen.isEmpty()) {
                // XMage's random divide: 1 to each target, the rest dealt one at a time to random targets
                final int[] part = new int[chosen.size()];
                java.util.Arrays.fill(part, 1);
                for (int r = s.getDividedValue() - chosen.size(); r > 0; r--) {
                    part[rnd().nextInt(part.length)]++;
                }
                for (int i = 0; i < part.length; i++) {
                    s.addDividedAllocation(chosen.get(i), part[i]);
                }
            }
        }
        return true;
    }

    @Override
    public List<SpellAbility> chooseSpellAbilityToPlay() {
        final List<SpellAbility> legal = new ArrayList<>(LegalMoves.enumerateLegalFor(player.getGame(), player));
        while (true) {
            final int k = rnd().nextInt(legal.size() + 1);
            if (k == legal.size()) {
                return null;                                          // pass
            }
            final SpellAbility sa = legal.get(k);
            if (randomTargets(sa)) {
                return Collections.singletonList(sa);
            }
            legal.remove(k);
        }
    }

    @Override
    public boolean chooseTargetsFor(SpellAbility currentAbility) {
        return randomTargets(currentAbility);
    }

    @Override
    public void declareAttackers(Player attacker, Combat combat) {
        GameEntity defender = null;
        for (GameEntity d : combat.getDefenders()) {
            if (d instanceof Player) {
                defender = d;
                break;
            }
        }
        if (defender == null) {
            return;
        }
        final List<Card> able = new ArrayList<>();
        for (Card c : attacker.getCreaturesInPlay()) {
            if (CombatUtil.canAttack(c, defender)) {
                able.add(c);
            }
        }
        for (int t = 0; t < REDRAWS; t++) {
            for (Card c : able) {
                if (rnd().nextBoolean()) {
                    combat.addAttacker(c, defender);
                }
            }
            if (CombatUtil.validateAttackers(combat)) {
                return;
            }
            for (Card c : new ArrayList<>(combat.getAttackers())) {
                combat.removeFromCombat(c);
            }
        }
        FALLBACKS.incrementAndGet();
        super.declareAttackers(attacker, combat);
    }

    @Override
    public void declareBlockers(Player defender, Combat combat) {
        final CardCollection attackers = combat.getAttackers();
        if (attackers.isEmpty()) {
            return;
        }
        for (int t = 0; t < REDRAWS; t++) {
            final List<Card> declared = new ArrayList<>();
            for (Card b : defender.getCreaturesInPlay()) {
                if (!CombatUtil.canBlock(b, combat)) {
                    continue;
                }
                final int k = rnd().nextInt(attackers.size() + 1);
                if (k < attackers.size() && CombatUtil.canBlock(attackers.get(k), b, combat)) {
                    combat.addBlocker(attackers.get(k), b);
                    declared.add(b);
                }
            }
            if (CombatUtil.validateBlocks(combat, defender) == null) {
                return;
            }
            for (Card b : declared) {
                combat.undoBlockingAssignment(b);
            }
        }
        FALLBACKS.incrementAndGet();
        super.declareBlockers(defender, combat);
    }

    @Override
    public boolean mulliganKeepHand(Player firstPlayer, int cardsToReturn) {
        return rnd().nextBoolean();
    }

    @Override
    public boolean confirmAction(SpellAbility sa, PlayerActionConfirmMode mode, String message, List<String> options,
                                 Card cardToShow, Map<String, Object> params) {
        return rnd().nextBoolean();
    }

    @Override
    public boolean confirmTrigger(WrappedAbility wrapper) {
        return rnd().nextBoolean();
    }

    @Override
    public boolean chooseCardsPile(SpellAbility sa, CardCollectionView pile1, CardCollectionView pile2, String faceUp) {
        return rnd().nextBoolean();
    }

    @Override
    public boolean chooseBinary(SpellAbility sa, String question, forge.game.player.PlayerController.BinaryChoiceType kind,
                                Boolean defaultVal) {
        return rnd().nextBoolean();
    }

    @Override
    public ReplacementEffect chooseSingleReplacementEffect(List<ReplacementEffect> possibleReplacers) {
        return pick(possibleReplacers);
    }

    @Override
    public List<SpellAbility> orderSimultaneousSa(List<SpellAbility> activePlayerSAs) {
        final List<SpellAbility> out = new ArrayList<>(activePlayerSAs);
        Collections.shuffle(out, rnd());
        return out;
    }

    @Override
    public List<AbilitySub> chooseModeForAbility(SpellAbility sa, List<AbilitySub> possible, int min, int num,
                                                 boolean allowRepeat) {
        final List<AbilitySub> out = new ArrayList<>();
        if (possible.isEmpty()) {
            return out;
        }
        if (allowRepeat) {
            for (int i = 0; i < num; i++) {
                out.add(pick(possible));
            }
            return out;
        }
        final List<AbilitySub> pool = new ArrayList<>(possible);
        Collections.shuffle(pool, rnd());
        return new ArrayList<>(pool.subList(0, Math.min(num, pool.size())));
    }

    @Override
    public int chooseNumber(SpellAbility sa, String title, int min, int max) {
        return max <= min ? min : min + rnd().nextInt(max - min + 1);
    }

    @Override
    public int chooseNumber(SpellAbility sa, String title, List<Integer> options, Player relatedPlayer) {
        return pick(options);
    }

    @Override
    public Integer announceRequirements(SpellAbility ability, int min, int max, String announce) {
        return max <= min ? min : min + rnd().nextInt(max - min + 1);
    }

    @Override
    public <T extends GameEntity> T chooseSingleEntityForEffect(FCollectionView<T> optionList, DelayedReveal delayedReveal,
                                                                SpellAbility sa, String title, boolean isOptional,
                                                                Player targetedPlayer, Map<String, Object> params) {
        if (optionList.isEmpty()) {
            return null;
        }
        final int k = rnd().nextInt(optionList.size() + (isOptional ? 1 : 0));
        return k < optionList.size() ? optionList.get(k) : null;
    }

    @Override
    public <T extends GameEntity> List<T> chooseEntitiesForEffect(FCollectionView<T> optionList, int min, int max,
                                                                  DelayedReveal delayedReveal, SpellAbility sa,
                                                                  String title, Player targetedPlayer,
                                                                  Map<String, Object> params) {
        return randomSubset(new ArrayList<>(optionList), min, max);
    }

    @Override
    public CardCollectionView chooseCardsForEffect(CardCollectionView sourceList, SpellAbility sa, String title, int min,
                                                   int max, boolean isOptional, Map<String, Object> params) {
        return new CardCollection(randomSubset(new ArrayList<>(sourceList), isOptional ? 0 : min, max));
    }

    @Override
    public SpellAbility chooseSingleSpellForEffect(List<SpellAbility> spells, SpellAbility sa, String title,
                                                   Map<String, Object> params) {
        return spells.isEmpty() ? null : pick(spells);
    }
}
