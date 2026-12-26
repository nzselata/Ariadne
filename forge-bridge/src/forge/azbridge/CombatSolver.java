package forge.azbridge;

import forge.ai.ComputerUtilCard;
import forge.ai.ComputerUtilCombat;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Combat, SOLVED rather than learned: enumerate attack and block declarations, resolve each with
 * Forge's own combat predictions, and rank the resulting states with the VALUE NET.
 *
 * <p>*** WHAT IS ENUMERATED. *** Blocks: per attacker, legal single blockers grouped into OUTCOME
 * classes (blocker dies / attacker dies / damage through -- a 3/1, 3/2 and 3/3 blocking a vanilla
 * 3/3 are one "trade"), plus double blocks by STRUCTURAL class (stats + combat keywords). Each class
 * commits its cheapest unused member (Forge's creature value). Attacks: count vectors over
 * structural classes of eligible attackers (three identical 2/2s are 4 options, not 8), each
 * answered by the defender's best block plan -- best meaning the plan that MINIMISES our value
 * (zero-sum minimax, depth 2). The value net sees the post-combat state, so the next-turn
 * counterattack and tricks are the value net's to learn, not the solver's.
 *
 * <p>*** THE LIVE COMBAT IS THE SCRATCHPAD, AND IT IS ALWAYS RESTORED. *** Forge's predictions
 * (attackerWouldBeDestroyed etc.) read a Combat, so hypothetical assignments are added to the real
 * one and removed in finally blocks. Add/remove are symmetric before damage (verified by the DAgger
 * hypothetical declarations, which never failed to undo), and nothing fires until the engine
 * finalises the declaration.
 *
 * <p>A creature with a non-keyword ability is never merged with another (its structural key is
 * its id): the collapse is exact only for stats + keywords (tools/combat_relevance.py).
 */
final class CombatSolver {

    /** cmd "solvercombat": -1 off, 0/1 that NET seat, 2 both seats. */
    static volatile int SEAT = -1;

    static boolean wants(int seat) {
        final int s = SEAT;
        return s == 2 || (s >= 0 && s == seat);
    }

    /*
     * The solver's counters and readout are SolverStats'. These names forward to them for the callers outside the combat
     * classes that still name CombatSolver (SelfPlay, DraftPlay, DraftRollout, ExternalController, NetAgent, PreCombat):
     * each is the same object as its SolverStats field, so a count through either name is one count.
     */
    static final AtomicLong FALLBACK = SolverStats.FALLBACK;
    static final FailureKinds FAIL_KINDS = SolverStats.FAIL_KINDS;
    static final AtomicLong REL_DECLS = SolverStats.REL_DECLS;
    static final AtomicLong TRICK_HANDOFF = SolverStats.TRICK_HANDOFF;
    static final AtomicLong TRICK_PLAYED = SolverStats.TRICK_PLAYED;
    static final AtomicLong TRICK_UNMATCHED = SolverStats.TRICK_UNMATCHED;
    static final AtomicLong ROOT_CUT = SolverStats.ROOT_CUT;
    static final AtomicLong ROOT_STOPPED = SolverStats.ROOT_STOPPED;
    static final String[] ATTACK_RULE_NAMES = SolverStats.ATTACK_RULE_NAMES;

    static long[] attackRuleCounts() {
        return SolverStats.attackRuleCounts();
    }

    static String readout() {
        return SolverStats.readout() + System.lineSeparator() + SolverStats.rollBandReport() + System.lineSeparator()
                + SolverStats.kindReport();
    }

    static void resetCounters() {
        SolverStats.resetCounters();
    }

    static void resetProf() {
        SolverStats.resetProf();
    }

    static String trickReadout() {
        return SolverDiagnostics.trickReadout();
    }

    /** Value-net calls per declaration before defender responses are pruned. BUDGET. */
    static final int BUDGET = 400;

    /** Can {@code b}, already blocking in the partial plan {@code cur}, take on one more attacker there? */
    private static boolean blocksMore(Card b, List<Card[]> cur) {
        if (!(b.canBlockAny() || b.canBlockAdditional() > 0)) {
            return false;
        }
        final CardCollection blocked = new CardCollection();
        for (Card[] pr : cur) {
            if (pr[1].getId() == b.getId()) {
                blocked.add(pr[0]);
            }
        }
        return CombatUtil.canBlockMoreCreatures(b, blocked);
    }

    /**
     * The blocker lists that can fill {@code slots}, one creature per slot. A slot takes its
     * cheapest member not yet blocking, as the search always did (the members of a class are interchangeable), or any
     * member already blocking in {@code cur} that may block one more. The fresh fill comes first, so with no such
     * creature the one list is the search's own.
     */
    private static List<List<Card>> fills(List<List<Card>> slots, Set<Integer> used, List<Card[]> cur) {
        List<List<Card>> out = new ArrayList<>();
        out.add(new ArrayList<>());
        for (List<Card> cls : slots) {
            final List<List<Card>> next = new ArrayList<>();
            for (List<Card> partial : out) {
                for (Card b : cls) {
                    if (!used.contains(b.getId()) && !partial.contains(b)) {
                        final List<Card> f = new ArrayList<>(partial);
                        f.add(b);
                        next.add(f);
                        break;
                    }
                }
                for (Card b : cls) {
                    if (used.contains(b.getId()) && !partial.contains(b) && blocksMore(b, cur)) {
                        final List<Card> f = new ArrayList<>(partial);
                        f.add(b);
                        next.add(f);
                    }
                }
            }
            out = next;
            if (out.isEmpty()) {
                break;
            }
        }
        return out;
    }

    /** The plan's creatures that block more than one attacker, as sorted "blocker>attacker" pairs; null for none. */
    private static String multiBlockKey(List<Card[]> plan) {
        final Map<Integer, Integer> n = new HashMap<>();
        for (Card[] pr : plan) {
            n.merge(pr[1].getId(), 1, Integer::sum);
        }
        final java.util.TreeSet<String> k = new java.util.TreeSet<>();
        for (Card[] pr : plan) {
            if (n.get(pr[1].getId()) > 1) {
                k.add(pr[1].getId() + ">" + pr[0].getId());
            }
        }
        return k.isEmpty() ? null : "M" + k;
    }
    /*
     * THE CRACK-BACK CHECK: an attack option is VETOED when the defender has a response after which it
     * survives this combat and has LETHAL on board against us next turn -- its creatures that can attack then, against
     * our creatures left untapped to block, against our life. The solver's own pick is kept only if EVERY option is
     * that unsafe (nothing to protect then).
     *
     * <p>*** THE VETO RUNS AFTER THE VALUATION, ON THE BOARDS THE SOLVER VALUED. *** A response the overlay cannot
     * model (an attack trigger, a lord dying, a watcher) is judged on the copy the engine resolved it on
     * ({@link CombatOverlay#rolledCrackback}); only the others are judged on the overlay, which is exact for them.
     * Judging every response on the overlay vetoed attacks whose trigger made them lethal (an attack pump the overlay
     * does not apply) or removed a blocker (an exile-on-attack), because the overlay's board still had the defender
     * alive, or the exiled creature back. The vetoed pick is removed and the minimax rerun on the rest, so the
     * replacement is the best SAFE option by its value, not by a stale bound.
     *
     * <p>*** LETHAL IS ARITHMETIC, NOT A VALUE. *** The value net rates board and card quality; it is trained on game
     * outcomes, which blur the one-point threshold of "they have exactly enough", and positions one swing from death
     * are rare in its data. It valued all-in attacks at 3 life, leaving no blockers, as clearly winning. The count is
     * exact given the board and costs no valuation. It ignores the defender's tricks and burn (it cannot see them).
     */

    /*
     * Planeswalkers and battles are attack TARGETS and combat damage to them is part
     * of an outcome.
     *
     * <p>*** THE PLAYER WAS THE ONLY TARGET. *** Every option sent every attacker at the defending player, so a
     * planeswalker was never attacked however much it was worth (a Jace milling us out while we raced a life total
     * we were already winning), and the overlay dropped damage dealt to one, ours or theirs, so no predicted board
     * ever showed a walker losing loyalty.
     *
     * <p>Options: the player-only options come first, in their old order, and then the same attacks with some of
     * their creatures sent at a planeswalker or battle instead ({@link #withWalkerTargets}), fewest redirected first,
     * at most {@link #WALKER_OPTS} of them. Outcomes: damage that reaches a planeswalker is summed per planeswalker; a
     * total at or above its loyalty removes it (the state-based action), any smaller total is sent to the engine
     * (gate reason "walker") unless the overlay carries it as lost loyalty (below).
     *
     * <p>*** A DECLARATION WITH NO PLANESWALKER OR BATTLE TO ATTACK, AND NO ATTACKER ON A PLANESWALKER OF OURS, IS
     * DECIDED AS IF NO PLANESWALKER EXISTED. *** Same options in the same order, same outcomes, same memo keys, same
     * rollout keys and seeds. Every walker path below is reached only through a non-player defender; keep it that way.
     *
     * <p>*** A PLANESWALKER'S LOST LOYALTY IS PART OF THE OVERLAY. *** Combat damage that does not kill a planeswalker
     * lowers its loyalty in the outcome (CombatOverlay.loyaltyLoss), and the encoder reads the lowered value; one left
     * to the engine unrolled would be valued with the planeswalker untouched, so an attack that chips a planeswalker
     * toward death over several turns would look like one that did nothing to it. A damaged battle still goes to the
     * engine.
     */
    /** most walker-target options added to one attack declaration. */
    static final int WALKER_OPTS = 64;

    /*
     * *** AN OPPOSING PLANESWALKER THAT DIES FOR FREE IS KILLED. *** When
     * the pick sends nobody at a planeswalker and does not win, and some option kills an opposing planeswalker in every
     * response while none of our creatures dies, is bounced or is exiled in any of them, the best such option replaces
     * it (by exact value, never one open to a lethal crack-back). The value head can rate the board without their
     * planeswalker below the one with it; a kill that costs nothing is not a judgement call. A kill that costs a creature
     * still is, so that stays the head's.
     */

    static {
        // Printed where the solver's other startup lines are, as the RESOLVED value: a flag nobody prints is invisible.
        System.out.println("COMBAT SOLVER: planeswalker/battle attack targets ON, up to " + WALKER_OPTS
                + " walker options per attack declaration");
    }

    /*
     * The overlay lets a creature it would kill REGENERATE.
     *
     * <p>*** FORGE'S DEATH PREDICTOR NEVER REGENERATES. *** attackerWouldBeDestroyed and blockerWouldBeDestroyed call
     * canDestroyAttacker / canDestroyBlocker WITHOUT abilities, and the regeneration check sits behind that flag, so
     * every regenerator was predicted to die: a block into a Troll whose controller held {G} open looked like a trade
     * (the Troll regenerates and only our blocker dies), and our own regenerators looked lost in blocks they survive.
     * Regeneration is not a gate reason either, so no rollout corrected it.
     *
     * <p>A creature the overlay kills survives instead when it holds a shield, or when its controller can pay a
     * regeneration for it (ComputerUtil.canRegenerate: that controller's abilities and mana) AND has mana left:
     * activations are charged against the player's available mana, dearest creature first, so one Forest does not
     * save two Trolls. Ours regenerate too, as ExternalController's regeneration rule regenerates them live. A regenerated
     * creature ends combat tapped and without damage.
     */

    /*
     * *** NO RULE RE-PICKS THE SEARCH'S COMBAT. *** A rule that replaces the search's pick judges it on a board the search
     * did not value: a throw or a forced chump on the trickless board is something else in the worlds where they hold a
     * trick, and the reads have priced those. What acts on the search's combat besides its values is the crack-back check
     * (an option their swing back kills us through is dropped, inside the refine loop) and, on attacks, the free
     * planeswalker kill, free in every world the attack read plays (walkerKillFreeInWorlds).
     */
    /*
     * *** WHAT HAPPENS AFTER BLOCKS IS PART OF THE COMBAT. *** Every outcome is played
     * out as a two-step game on its blocks ({@link #outcomeOfT}, {@link #resolvePending}): first our combat actions -- board pumps, and the
     * instant pumps, removal, damage and fogs in our hand ({@link CombatTricks}) -- then the opponent's answer with its
     * BOARD pumps; its hand is assumed empty until a learned belief replaces that. Each pair is composed exactly as an
     * outcome is (bands predicted with the pumps on the cards, a removed creature out of combat, a fog's no damage), the
     * mana paid shown as tapped sources and our spent cards moved to the graveyard, so the value head prices what they
     * cost; the outcome is the leaf at our best set against their worst-for-us answer. NetAgent.trickPick then plays
     * the same plan after the real blocks. An opposing pumper does not send an outcome to the engine for that alone.
     */
    static final int TRICKS_OURS_CAP = 24;
    static final int TRICKS_THEIRS_CAP = 8;
    /**
     * The steps the trick search plays in: after blocks, and after first-strike damage (that step is a node of the trick
     * game, and the live search runs in it).
     */
    static boolean trickStep(forge.game.phase.PhaseType p) {
        return p == forge.game.phase.PhaseType.COMBAT_DECLARE_BLOCKERS
                || p == forge.game.phase.PhaseType.COMBAT_FIRST_STRIKE_DAMAGE;
    }
    /** Timestamps for the temporary pumps of a trick leaf: far below any the game hands out, never reused. */
    private static final AtomicLong TRICK_TS = new AtomicLong(Long.MIN_VALUE / 2);
    /**
     * Timestamps for the step model's keyword removals ({@link #stepDamage}): after every timestamp the game and the
     * trick model hand out. Keyword changes apply in timestamp order, so a removal ordered before a static's grant (a
     * lord giving its Soldiers first strike) is undone by it, and the creature still strikes first in the wrong step.
     */
    private static final AtomicLong STEP_TS = new AtomicLong(Long.MAX_VALUE / 2);
    /** While a trick leaf is composed: bands and unblocked damage are predicted fresh (the cards carry its pumps). */
    private boolean trickMode;
    /** In a trick leaf: the players a played prevention shields from all damage (CombatTricks.Payoff#shields). */
    private Set<Player> trickShielded = Set.of();
    /** In a trick leaf: creatures removed before damage, and attackers whose every blocker was removed. */
    private final Set<Integer> trickRemoved = new HashSet<>();
    /** The creatures a trick leaf blinks out of combat (CombatTricks.BLINK). */
    private final Set<Card> trickBlinked = new HashSet<>();
    /** Of those, the ones whose return puts them back tapped (Mystifying Maze: CombatTricks.blinkReturnsTapped). */
    private final Set<Card> trickBlinkedTapped = new HashSet<>();
    private final Set<Integer> trickBlocked = new HashSet<>();

    /**
     * *** ONE DAMAGE STEP OF A COMBAT WITH FIRST STRIKE. *** Set while a trick leaf is composed for one step alone: the
     * first-strike step ({@code first}: only creatures with first or double strike deal damage) or the regular step
     * (creatures that dealt no first-strike damage, and double strikers). The leaf strips first and double strike from
     * the combat's creatures and takes the damage of those that deal none in this step to nothing ({@link #stepDamage}),
     * so Forge's predictors -- which fold both steps into one verdict -- judge this step alone. For the regular step
     * after a first-strike step the search played ({@link #fsNode}), {@code out} is what that step took out of play,
     * {@code marked} the damage it marked (laid as lost toughness, as a damage spell is), and {@code carryBoost} /
     * {@code carryKw} the pumps and keywords the sets played before it left on, and {@code carryKwLost} the keywords a lord
     * killed in the first-strike step took with it. Live in the first-strike damage step the
     * board is the real one, and only {@code dealtFirst} is read.
     */
    private record Step(boolean first, Set<Integer> dealtFirst, Map<Integer, Integer> marked, Set<Integer> out,
                        Map<Card, int[]> carryBoost, Map<Card, List<String>> carryKw,
                        Map<Card, List<String>> carryKwLost) {}

    private Step step;
    /** Set while bothSteps builds a plain outcome's two steps: their leaves carry nothing (the outcome carries). */
    private boolean noLeafCarry;
    /** A leaf composed under {@link #step} that the step model could not express (damage that is not its power). */
    private boolean stepFailed;
    /** The live first-strike step's search handed its decision to the policy ({@link #fsStepPlan}). */
    private boolean stepHandoff;

    /** Did the last {@link #trickPlan} hand its decision to the policy? */
    boolean stepHandoff() {
        return stepHandoff;
    }
    /**
     * Per declaration: the trick game's result by (attackers, blocks); a null value means neither side can act. Not final:
     * a read's world installs its own (TrickWorld), since its catalogue plays different games under the same keys.
     */
    private Map<String, CombatOverlay> trickMemo = new HashMap<>();
    private final Map<Integer, Boolean> mayTrickMemo = new HashMap<>();
    /**
     * *** A READ'S HIDDEN TRICKS DECIDE WHAT IS SEARCHED. *** This declaration's hidden tricks of the reading opponent
     * (buildWorlds), built before any plan is enumerated when the read is on; null otherwise. The enumeration's prunes
     * (the throw prune, free eats, plan merging) step aside for a creature a trick could change (mayTrick), so a chump
     * that only a hidden pump makes worth blocking with is still among the plans the read values. {@code hiddenTapped}
     * says which creatures of the fight are tapped targets.
     */
    private List<TrickWorld> hiddenSpec;
    private java.util.function.Predicate<Card> hiddenTapped;
    /**
     * After blocks, the opponent's action on the stack, read as a committed action resolving AFTER our response
     * ({@link #trickPlan(Combat, CombatTricks.Tpl, forge.game.spellability.SpellAbility)}); null otherwise.
     */
    private CombatTricks.Tpl committed;
    private forge.game.spellability.SpellAbility committedSa;
    /** Per declaration: each side's catalogue of combat actions, and Forge's targeting answers by (action, card, role). */
    private Map<Player, List<CombatTricks.Entry>> trickCatalogue = new HashMap<>();
    /** Per ability OBJECT (a roll-forward's copies share ids with the live game's): target key -> can it target. Looked
     *  up only, never iterated, so the identity map's order never matters. */
    private final java.util.IdentityHashMap<forge.game.spellability.SpellAbility, Map<String, Boolean>> trickTargetMemo =
            new java.util.IdentityHashMap<>();
    /** In a trick leaf: the pump (or lost toughness) each touched card carries, by id -- their bands are predicted fresh. */
    private final Map<Integer, int[]> trickTouched = new HashMap<>();
    /** In a trick leaf: the combat keywords each touched card was granted, by id (part of its band key). */
    private final Map<Integer, String> trickKw = new HashMap<>();
    /** Per declaration: bands predicted under a leaf's pumps, keyed by the band and the pumps on its cards. */
    private final Map<String, Band> trickBands = new HashMap<>();
    /*
     * In the race, each side's best mana pumper is pumped by everything that side's mana makes on its turn, every turn
     * -- the same opponent the crack-back check already counts.
     *
     * <p>*** A SIDE'S BOARD REMOVAL IS IN THE RACE. *** Read as creatures only, an untapped Royal Assassin would be a
     * 1/1 and every attack into it would run its full clock. Each side's repeatable board abilities that remove a creature (CombatTricks.boardRemoval: destroy, damage, a
     * toughness shrink; paid with mana and its host's tap, no sacrifice), as many as that side's mana pays together
     * every turn, are used on every attack of the other side: each kills the attacker dealing the most damage among
     * those it can target and kill -- a "tapped creature" ability only attackers without vigilance -- before blocks. A
     * creature host that taps stays home to use it (it cannot be tapped from attacking and still answer), and acts only
     * while alive and at home. The crack-back check counts our untapped removal the same way against their swing back.
     * A host that is summoning-sick now cannot answer the first attack when that attack comes before its controller's
     * next turn (their swing back after our attack, our attack after their combat). The race reads removal used on
     * attackers only: on a blocker, or a ping at a player, it is not modelled. A board past the race board's size
     * (clocksLive) reads none.
     * Encoder races (RaceFeatures) build their own pairings and never carry it.
     */


    /*
     * *** THE SIDE LOSING THE RACE DEFENDS. *** Racing all-out on both sides would make the loser swing into a race it
     * loses, which opens its blockers' side of the board and makes the winner's clock look shorter than any sensible
     * opponent allows. The race is first run all-out to find who wins (who strikes next
     * counts); then the loser keeps home every creature that can block one of the winner's attackers, attacks only with
     * the rest, and blocks EVERY turn -- the most damage stopped, then blocks its blocker survives, then trades, then
     * chumps -- while the winner races as before. If that defence turns the race, the roles swap once. Symmetric: we
     * defend when we lose. The encoder's race features ({@link RaceBoard#race}) keep the all-out race.
     *
     * <p>Each clock also carries its OVERKILL -- the damage its killing turn deals beyond the
     * defender's life. When two boards give the same turns on a clock of at most {@link #MARGIN_TURNS}, the margin
     * breaks the tie in the race checks: dying next turn at 3 life and at 6 is the same clock, but only one survives a
     * removal spell. Only short clocks: further out, any point of life saved would count as moving the race, and a
     * chump at 20 life would pass for one that matters.
     *
     * <p>*** DOUBLE BLOCKS IN THE RACE. *** After the one-blocker-per-attacker blocks, a creature
     * left at home may join a block so that it kills the attacker: an EAT (no blocker dies; two 1/3s on a 2/2) before
     * a TRADE (one blocker dies; two 3/3s on a 5/5) -- never two blockers lost for one attacker (a 2/2 and a 3/3 on a
     * 5/5). The hardest hitter is ganged first. A double block spends a blocker another attacker might have needed, so
     * every clock against blocks is run with and without double blocks and the defender keeps the better one: fewer
     * turns lost, then less overkill.
     *
     * <p>*** THE WINNER ATTACKS WITH WHAT ITS CLOCK NEEDS. *** Of
     * the race winner's attackers, each that could block one of the loser's spare attackers stays home if its clock
     * keeps its turns without it. What stays home blocks the loser's attacks with walls, eats and trades (double blocks
     * included) every turn, and chumps only against a lethal hit.
     */
    static final int MARGIN_TURNS = 2;

    /** Off the battlefield in {@code o}: dead, bounced to a hand, or put out of play (the race and crack-back's "gone"). */
    static boolean offBoard(CombatOverlay o, int id) {
        return o.gone.contains(id) || o.bounced.contains(id) || o.exiledFromPlay.contains(id) || o.pinned.contains(id);
    }

    /**
     * The board an overlay leaves, as the race board indexes it: {our creatures gone, ours tapped, theirs gone, our
     * life, their life} -- everything the race clocks and the crackback check read from it.
     */
    private long[] boardKey(CombatOverlay o, RaceBoard r, Player opp) {
        long gm = 0;
        long tm = 0;
        long go = 0;
        for (int i = 0; i < r.mine.length; i++) {
            final Card c = r.mine[i];
            if (offBoard(o, c.getId())) {
                gm |= 1L << i;
            } else if (o.tapped.getOrDefault(c.getId(), c.isTapped())) {
                tm |= 1L << i;
            }
        }
        for (int i = 0; i < r.theirs.length; i++) {
            if (offBoard(o, r.theirs[i].getId())) {
                go |= 1L << i;
            }
        }
        return new long[]{gm, tm, go, o.life.getOrDefault(me, me.getLife()), o.life.getOrDefault(opp, opp.getLife())};
    }

    /**
     * *** CRACKBACK IS ASKED ONCE PER BOARD. *** {@link CrackBack#crackbackLethal} reads only which creatures an outcome
     * leaves, which of ours it leaves tapped, and the two life totals (the rest -- our hand, both sides' mana, their
     * pumps -- is fixed within a declaration), so its answer is kept per declaration by that board. Every pick the
     * crackback loop vetoes and every race-math alternative re-asks the outcomes they share.
     */
    private final Map<java.util.List<Long>, Boolean> crackByBoard = new HashMap<>();

    private boolean crackbackLethalMemo(CombatOverlay o, Player opp) {
        SolverStats.CRACK_ASKED.incrementAndGet();
        final RaceBoard r = race(opp);
        if (r == null) {
            SolverStats.CRACK_RUN.incrementAndGet();
            return CrackBack.crackbackLethal(o, me, opp);
        }
        final long[] k = boardKey(o, r, opp);
        // the hand and the lands an outcome leaves differ between its trick plays: they are part of the board
        final CrackBack.Side sd = CrackBack.sideOf(o, me);
        long sideKey = sd.mana();
        for (Card c : sd.hand()) {
            sideKey = sideKey * 0x9E3779B97F4A7C15L + c.getId();
        }
        return crackByBoard.computeIfAbsent(java.util.List.of(k[0], k[1], k[2], k[3], k[4], sideKey), x -> {
            SolverStats.CRACK_RUN.incrementAndGet();
            return CrackBack.crackbackLethal(o, me, opp);
        });
    }

    /** The clocks read off the live cards, for a board too big for {@link RaceBoard}'s masks. */
    private int[] clocksLive(CombatOverlay o, Player opp) {
        final int myLife = o.life.getOrDefault(me, me.getLife());
        final int oppLife = o.life.getOrDefault(opp, opp.getLife());
        final List<Card> myAtk = new ArrayList<>();
        final List<Card> myBlk = new ArrayList<>();
        final List<Card> oppAtk = new ArrayList<>();
        final List<Card> oppBlk = new ArrayList<>();
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature() && !offBoard(o, c.getId())) {
                if (!o.tapped.getOrDefault(c.getId(), c.isTapped())) {
                    myBlk.add(c);                     // our attackers stay tapped through their next turn
                }
                if (CrackBack.attacksNextTurn(c, opp)) {
                    myAtk.add(c);
                }
            }
        }
        for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature() && !offBoard(o, c.getId())) {
                oppBlk.add(c);
                if (CrackBack.attacksNextTurn(c, me)) {
                    oppAtk.add(c);
                }
            }
        }
        return new int[]{raceClock(oppAtk, myBlk, myLife), raceClock(myAtk, oppBlk, oppLife), 0, 0};
    }

    /**
     * Turns until {@code atk} kills a player at {@code life} defended by {@code blk}, SIMULATED: each turn every
     * attacker swings, the defender blocks to stop the most damage (the exact search crackback uses, its assignment
     * read back from the memo), what gets through comes off life, and combat deaths are applied.
     *
     * <p>*** A BLOCKER IS NOT FOREVER. *** Dividing life by one turn's damage treated every blocker as blocking every
     * turn, so a chump blocker counted as a wall and a regenerator counted as no more than one. Here a creature that
     * takes lethal damage is gone unless it is indestructible or can regenerate ({@link CrackBack#regenerates}: its own
     * regeneration, payable from its controller's lands, which untap every turn), on both sides of every block.
     * {@link RaceBoard#NO_CLOCK} when the attack stops getting through and nothing more dies.
     */
    private static int raceClock(List<Card> atk0, List<Card> blk0, int life) {
        if (life <= 0) {
            return 0;
        }
        final List<Card> atk = new ArrayList<>(atk0);
        final List<Card> blk = new ArrayList<>(blk0);
        for (int t = 1; t <= RaceBoard.RACE_TURNS; t++) {
            if (atk.isEmpty()) {
                return RaceBoard.NO_CLOCK;
            }
            final int n = Math.min(atk.size(), 16);
            final int m = blk.size();
            final int[][] stop = new int[m][n];
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    final Card a = atk.get(j);
                    final Card b = blk.get(i);
                    if (a.hasKeyword(Keyword.MENACE) || !CrackBack.canBlockBack(a, b)) {
                        stop[i][j] = -1;
                    } else {
                        final int pw = Math.max(0, CardStats.damage(a));
                        stop[i][j] = a.hasKeyword(Keyword.TRAMPLE) ? Math.min(pw, Math.max(0, b.getNetToughness())) : pw;
                    }
                }
            }
            final Map<Long, Integer> memo = new HashMap<>();
            // *** THE MEMO SEARCH IS EXPONENTIAL IN THE ATTACKERS; ITS VALUES ARE AN ASSIGNMENT. *** prevented(i, used)
            // is the best assignment of blockers i.. to the attackers outside used, which the Hungarian method finds
            // in polynomial time. A board of many creatures (a SOM token race) ran the search for the whole game cap.
            // The reconstruction below asks the same questions either way, so the assignment it reads back -- the
            // lowest blocker first, its lowest attacker -- is the same, and so is every death it simulates.
            final boolean big = (long) m << n > CrackBack.PREVENTED_MEMO_MAX;
            if (big) {
                SolverStats.PREVENTED_BY_ASSIGNMENT.incrementAndGet();
            }
            final int prev = big ? CrackBack.assigned(0, 0, stop, m, n) : CrackBack.prevented(0, 0, stop, m, n, memo);
            int total = 0;
            for (Card a : atk) {
                total += Math.max(0, CardStats.damage(a));
            }
            final int through = total - prev;
            final int[] blockerOf = new int[n];
            java.util.Arrays.fill(blockerOf, -1);
            int used = 0;
            for (int i = 0; i < m; i++) {
                final int here = big ? CrackBack.assigned(i, used, stop, m, n) : CrackBack.prevented(i, used, stop, m, n, memo);
                if (here == (big ? CrackBack.assigned(i + 1, used, stop, m, n) : CrackBack.prevented(i + 1, used, stop, m, n, memo))) {
                    continue;                                // blocker i stays home in an optimal assignment
                }
                for (int j = 0; j < n; j++) {
                    if (stop[i][j] > 0 && (used & (1 << j)) == 0
                            && stop[i][j] + (big ? CrackBack.assigned(i + 1, used | (1 << j), stop, m, n)
                            : CrackBack.prevented(i + 1, used | (1 << j), stop, m, n, memo)) == here) {
                        blockerOf[j] = i;
                        used |= 1 << j;
                        break;
                    }
                }
            }
            life -= through;
            if (life <= 0) {
                return t;
            }
            final Set<Card> deadA = new HashSet<>();
            final Set<Card> deadB = new HashSet<>();
            for (int j = 0; j < n; j++) {
                if (blockerOf[j] < 0) {
                    continue;
                }
                final Card a = atk.get(j);
                final Card b = blk.get(blockerOf[j]);
                if (CrackBack.lethalTo(a, b) && !CrackBack.survivesDeath(b)) {
                    deadB.add(b);
                }
                if (CrackBack.lethalTo(b, a) && !CrackBack.survivesDeath(a)) {
                    deadA.add(a);
                }
            }
            if (through <= 0 && deadA.isEmpty() && deadB.isEmpty()) {
                return RaceBoard.NO_CLOCK;
            }
            atk.removeAll(deadA);
            blk.removeAll(deadB);
        }
        return RaceBoard.NO_CLOCK;
    }

    /** This declaration's race board ({@link RaceBoard}), built on first use against {@code opp}; null if too big. */
    private RaceBoard race;
    private boolean raceTried;

    private RaceBoard race(Player opp) {
        if (!raceTried || (race != null && !race.opp.equals(opp))) {
            raceTried = true;
            race = PreCombat.withoutEot(() -> RaceBoard.of(me, opp));
        }
        return race;
    }



    /**
     * Bloodthirst: our attack, a bloodthirst creature in hand that the declaration's sources
     * (less what the pre-combat set spent) can cast, and no opponent dealt damage yet this turn. Then the outcome values
     * carry the counters' worth and the race rules stand down (see the race block).
     */
    private boolean bloodthirstPending() {
        if (inverted || !declaringAttack || me.hasBloodthirst() || !ctl.isNetSeat()) {
            return false;
        }
        final List<Card> c = Bloodthirst.creatures(Bloodthirst.handOf(me, preBase));
        return !c.isEmpty() && !Bloodthirst.castSet(me, c, Bloodthirst.tappedIn(preBase)).isEmpty();
    }

    /**
     * Does every kept response of the option at {@code sp} kill an opposing planeswalker while none of our creatures dies,
     * is bounced or is exiled (the free planeswalker kill)? Read on each response's judged board, so a rolled one counts as the
     * engine resolved it.
     */
    private boolean killsWalkerFree(List<CombatOverlay> outs, int[] sp, List<GameEntity> walkers) {
        if (sp[1] == 0) {
            return false;
        }
        for (int k = 0; k < sp[1]; k++) {
            if (!freeWalkerKill(judged(outs.get(sp[0] + k)), walkers)) {
                return false;
            }
        }
        return true;
    }

    /** Does board {@code o} kill an opposing planeswalker while none of our creatures dies, is bounced or is exiled? */
    private boolean freeWalkerKill(CombatOverlay o, List<GameEntity> walkers) {
        boolean kills = false;
        for (GameEntity w : walkers) {
            if (w instanceof Card c && c.isPlaneswalker() && !me.equals(c.getController()) && o.gone.contains(c.getId())) {
                kills = true;
            }
        }
        if (!kills) {
            return false;
        }
        for (Card c : me.getCreaturesInPlay()) {
            final int id = c.getId();
            if (o.gone.contains(id) || o.bounced.contains(id) || o.exiledFromPlay.contains(id)) {
                return false;
            }
        }
        return true;
    }

    /** An alternative to the attack pick ({@link #bestAlternative}): its option, exact value and assumed response. */
    private record Alt(int i, float v, CombatOverlay resp) {
    }

    /**
     * The best option other than {@code best} that {@code accept} takes, by EXACT minimax value (rolled where the overlay
     * cannot be trusted; {@link #exactOption}), with the response that value assumes; null when none is taken. The race
     * math, race speed and forced-chump rules each ask it for their replacement.
     *
     * <p>{@code bounded}: options are visited by their upper bound ({@code conf}) and the visit stops once no bound left
     * can beat the best found -- an exact value is at most its bound -- so a lazily enumerated option past that point is
     * never enumerated. Otherwise every option is visited, in option order. {@code skip} rules an option out before it is
     * looked at (it neither stops the visit nor is enumerated); {@code site} names the caller in the lazy-enumeration
     * counts. An option is enumerated ({@link #lazyEnsure}) and valued before {@code accept} sees its response.
     *
     * <p>*** THE VISIT ORDER IS PART OF THE GAME. *** Enumerating a lazy option and rolling a response draw on the
     * declaration's generator, so which options are visited, and in what order, must stay as the rules had them.
     */
    private Alt bestAlternative(Combat combat, Player opp, List<CombatOverlay> outs, List<int[]> span,
                                List<List<Card>> legal, float[] conf, int best, boolean bounded,
                                java.util.function.IntPredicate skip, int site,
                                java.util.function.BiPredicate<Integer, CombatOverlay> accept) {
        final Integer[] order = new Integer[span.size()];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        if (bounded) {
            java.util.Arrays.sort(order, (x, y) -> Float.compare(conf[y], conf[x]));
        }
        int alt = -1;
        float altV = Float.NEGATIVE_INFINITY;
        CombatOverlay altResp = null;
        for (int i : order) {
            if (i == best || skip.test(i)) {
                continue;
            }
            if (bounded && alt >= 0 && conf[i] <= altV) {
                break;
            }
            if (openNow(i)) {
                continue;                                  // open to a crack-back: as if dropped before valuation
            }
            lazyEnsure(combat, opp, outs, span, legal, i, site);
            final float[] e = exactOption(outs, span.get(i), altV);
            if (e[1] < 0 || e[0] <= altV) {
                continue;
            }
            e[0] = attackReadValue(i, e[0], altV, outs, span, legal, combat, opp);   // at most e[0]
            if (e[0] <= altV) {
                continue;
            }
            final CombatOverlay o = outs.get((int) e[1]);
            if (!accept.test(i, o)) {
                continue;
            }
            alt = i;
            altV = e[0];
            altResp = o;
        }
        return alt < 0 ? null : new Alt(alt, altV, altResp);
    }

    /**
     * An attack option's exact minimax value and the index of the response that attains it (-1 when every response was
     * ruled out): every kept response valued, a gated one on its rolled value (rolled now if the pruning skipped it and
     * the cap allows), a response ruled out on the copy skipped. {value, response, 1}.
     */
    private float[] exactOption(List<CombatOverlay> outs, int[] sp) {
        return exactOption(outs, sp, Float.NEGATIVE_INFINITY);
    }

    /**
     * *** STOPPED AT THE BAR. *** {@link #exactOption} until its running minimum falls to {@code bar}: the option can
     * then no longer beat what it is measured against, and its remaining responses would only lower it further. The
     * free responses (the overlay is exact for them) first, then the gated ones worst-predicted first, in growing waves
     * of one trunk pass each. {value, response, 1 when every response is in it (exact), 0 when stopped (an upper
     * bound: the minimum over some of its responses)}.
     */
    private float[] exactOption(List<CombatOverlay> outs, int[] sp, float bar) {
        resolveSpans(outs, List.of(sp));
        final float[] ovSub = value(outs.subList(sp[0], sp[0] + sp[1]));
        final float[] ov = new float[outs.size()];
        float worst = Float.POSITIVE_INFINITY;
        int at = -1;
        final List<Integer> g = new ArrayList<>();
        for (int k = 0; k < sp[1]; k++) {
            final CombatOverlay o = outs.get(sp[0] + k);
            ov[sp[0] + k] = ovSub[k];
            if (gated(o)) {
                g.add(sp[0] + k);
            } else if (ovSub[k] < worst) {
                worst = ovSub[k];
                at = sp[0] + k;
            }
        }
        g.sort((x, y) -> Float.compare(ov[x], ov[y]));
        int done = 0;
        int wave = 1;
        while (done < g.size() && worst > bar) {
            final List<Integer> w = g.subList(done, Math.min(g.size(), done + wave));
            rolledBatch(outs, w, ov);
            for (int k : w) {
                final Float r = rollMemo.get(outs.get(k).rollKey);
                final float v = r != null ? r : ov[k];
                if (r != null && Float.isInfinite(r)) {
                    continue;                              // ruled out on the copy
                }
                if (v < worst) {
                    worst = v;
                    at = k;
                }
            }
            done += w.size();
            wave *= 2;
        }
        if (done < g.size()) {
            SolverStats.EXACT_STOPPED.addAndGet(g.size() - done);
        }
        return new float[]{worst, at, done < g.size() ? 0 : 1};
    }

    /**
     * *** REGENERATIONS ARE PAID BY THE PLANNER. *** A dying creature survives when it holds a shield, or when its
     * controller can activate a regeneration for it (ComputerUtil.canRegenerate: an ability that may shield it now) AND
     * that regeneration is payable together with the ones already paid in this outcome from the sources the combat
     * leaves its controller ({@link #payShields}: colours read, each source once). Dearest creature first.
     */
    private void applyRegeneration(CombatOverlay o, java.util.Collection<Card> participants, Combat combat) {
        final List<Card> dying = new ArrayList<>();
        for (Card c : participants) {
            if (c != null && c.isCreature() && o.gone.contains(c.getId())) {
                dying.add(c);
            }
        }
        if (dying.isEmpty()) {
            return;
        }
        dying.sort((x, y) -> Integer.compare(y.getCMC(), x.getCMC()));
        final Map<Player, List<CombatTricks.Use>> uses = new HashMap<>();
        final Map<Player, List<CombatTricks.Source>> free = new HashMap<>();
        for (Card c : dying) {
            final Player ctl = c.getController();
            if (ctl == null
                    || !shieldMemo.computeIfAbsent(c.getId(), k -> LiveMemo.get(c, LiveMemo.SHIELDABLE, c::canBeShielded))) {
                continue;
            }
            if (c.getShieldCount() <= 0) {
                if (!regenMemo.computeIfAbsent(c.getId(), k -> forge.ai.ComputerUtil.canRegenerate(ctl, c))) {
                    continue;
                }
                if (payShields(c, 1, uses.computeIfAbsent(ctl, p -> new ArrayList<>()),
                        free.computeIfAbsent(ctl, p -> sourcesOf(p, tappedByAttack(combat)))) == null) {
                    continue;
                }
            }
            o.revive(c);
            o.tapped.put(c.getId(), true);
            o.damage.remove(c.getId());
            SolverStats.REGEN_SAVED.incrementAndGet();
        }
    }

    /**
     * Per declaration (a solver is built for each): whether a creature's controller can pay a regeneration for it, and
     * each player's available mana. Both scan the battlefield and cost checks, and the overlay asks them for every
     * dying creature of every enumerated outcome; neither changes within a declaration.
     */
    private final Map<Integer, Boolean> regenMemo = new HashMap<>();
    /** Whether a creature can be regenerated at all (no "can't be regenerated" static applies): a sweep of every static
     *  on the board, asked for each dying creature of each outcome, and fixed while the live board is. */
    private final Map<Integer, Boolean> shieldMemo = new HashMap<>();
    /** Per solver: whether a creature's regeneration is payable from its controller's sources now (mayRegenerate). */
    private final Map<Integer, Boolean> regenNowMemo = new HashMap<>();

    /**
     * {@code c} shielded {@code times} more, paid together with {@code uses} (the shields already paid from the same
     * sources) from {@code avail}, by the planner: the cards that pay them all, and {@code uses} extended; null, and
     * {@code uses} unchanged, when no regeneration shields it or they are not payable together.
     */
    private static List<Card> payShields(Card c, int times, List<CombatTricks.Use> uses, List<CombatTricks.Source> avail) {
        final forge.game.spellability.SpellAbility sa = CombatTricks.regenFor(c);
        if (sa == null) {
            return null;
        }
        sa.setActivatingPlayer(c.getController());
        final CombatTricks.Use u = new CombatTricks.Use(sa, null, times,
                sa.usesTargeting() ? List.<forge.game.GameEntity>of(c) : null);
        final List<CombatTricks.Use> trial = new ArrayList<>(uses);
        trial.add(u);
        final List<Card> paid = CombatTricks.paySet(trial, avail, null);
        if (paid == null) {
            return null;
        }
        uses.add(u);
        return paid;
    }

    /** The attackers this combat taps (no vigilance): their mana is not free for a regeneration. */
    private Set<Integer> tappedByAttack(Combat combat) {
        final Set<Integer> out = new HashSet<>();
        for (Card a : attackersNow(combat)) {
            if (!a.hasKeyword(Keyword.VIGILANCE)) {
                out.add(a.getId());
            }
        }
        return out;
    }

    /**
     * *** A SAFETY THAT RESTS ON THE HAND IS A PLAN. *** The crack-back passes an attack because of creatures we can
     * cast in our second main phase and answers we can cast before their damage; nothing else makes the seat do
     * either. This is that plan, kept on the controller from the declaration to the opponent's combat: the creatures
     * to cast, the sorcery-speed answers to aim (their target, or -1), and the instant answers to hold with the mana
     * they need. NetAgent.crackPick plays it.
     */
    static final class CrackPlan {
        final int turn;
        final List<Integer> cast = new ArrayList<>();
        final List<int[]> aim = new ArrayList<>();
        final List<Integer> hold = new ArrayList<>();
        int reserve;
        boolean audited;

        CrackPlan(int turn) {
            this.turn = turn;
        }

        boolean contains(int id) {
            if (cast.contains(id) || hold.contains(id)) {
                return true;
            }
            for (int[] a : aim) {
                if (a[0] == id) {
                    return true;
                }
            }
            return false;
        }
    }


    private String nameOf(int id) {
        for (Player p : me.getGame().getPlayers()) {
            for (Card c : p.getAllCards()) {
                if (c.getId() == id) {
                    return c.getName();
                }
            }
        }
        return "#" + id;
    }

    /** The plan the picked option's crack-back rests on, over its enumerated responses; null when it rests on nothing. */
    private CrackPlan crackPlanFor(List<CombatOverlay> outs, int[] sp, Player opp) {
        resolveSpans(outs, List.of(sp));
        final CrackPlan plan = new CrackPlan(me.getGame().getPhaseHandler().getTurn());
        boolean any = false;
        for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
            final CombatOverlay o = outs.get(k);
            if (gated(o)) {
                SolverStats.REL_GATED.incrementAndGet();             // its verdict was read off the engine's board, not this one
                continue;
            }
            final CrackBack.Uses u = CrackBack.reliance(o, me, opp);
            if (u == null) {
                continue;
            }
            any = true;
            for (Card c : u.blockers) {
                if (!plan.cast.contains(c.getId())) {
                    plan.cast.add(c.getId());
                }
            }
            for (Card[] a : u.answers) {
                if (plan.contains(a[0].getId())) {
                    continue;
                }
                if (a[0].isInstant() || a[0].hasKeyword(Keyword.FLASH)) {
                    plan.hold.add(a[0].getId());
                    plan.reserve += a[0].getCMC();
                } else {
                    plan.aim.add(new int[]{a[0].getId(), a[1] == null ? -1 : a[1].getId()});
                }
            }
        }
        if (!any) {
            return null;
        }
        if (SolverStats.REL_DECLS.incrementAndGet() <= 40) {
            // the first plans of a run, one line each, so what they rest on can be read off the log
            final StringBuilder sb = new StringBuilder();
            for (int id : plan.cast) {
                sb.append(" cast ").append(nameOf(id));
            }
            for (int[] a : plan.aim) {
                sb.append(" aim ").append(nameOf(a[0])).append(a[1] < 0 ? "" : " at " + nameOf(a[1]));
            }
            for (int id : plan.hold) {
                sb.append(" hold ").append(nameOf(id));
            }
            System.out.printf("CRACKPLAN turn %d, life %d vs %d:%s; reserve %d of %d untapped lands%n", plan.turn,
                    me.getLife(), opp.getLife(), sb, plan.reserve, untappedLands(me));
        }
        if (!plan.cast.isEmpty()) {
            SolverStats.REL_CREATURES.incrementAndGet();
        }
        if (!plan.aim.isEmpty()) {
            SolverStats.REL_SORCERIES.incrementAndGet();
        }
        if (!plan.hold.isEmpty()) {
            SolverStats.REL_INSTANTS.incrementAndGet();
        }
        return plan;
    }

    /*
     * The opponent's mana pumps count in the swing back (see {@link CrackBack#lethalBack}), paid by sources that can make each
     * coloured pip of the pump's cost. The count is what a competent opponent can do, all of their mana into the one
     * best pump on an attacker that gets through: the solver plays against that opponent, not against one that forgets
     * its pumps.
     *
     * <p>OUR PUMPS, the mirror for OUR attack. An outcome in which our
     * unblocked attackers leave the defender alive, but one of them can pump the rest of the way -- its best
     * repeatable activated pump, paid from our untapped mana or by sacrificing creatures that are neither unblocked
     * attackers nor dead in the outcome ({@link Lethal#pumpTotal}) -- is a WON outcome. Only lethal is credited: short
     * of it the outcome stays the combat as declared, because a pump that does not finish the game is the policy's
     * choice after blocks. The minimax still lets the defender block the pumper. Execution is guaranteed by
     * NetAgent.lethalPick, which takes the same pump after blocks when it is still lethal.
     *
     * <p>THEIR PUMPS, the mirror of our pumps for THEIR attack. An outcome of our
     * blocks in which their unblocked attackers leave us alive, but one of them can pump the rest of the way -- its best
     * repeatable pump, paid from their untapped mana or by sacrificing creatures that are neither unblocked attackers
     * nor dead in the outcome ({@link Lethal#pumpTotal}) -- is a LOST outcome, so the minimax blocks the pumper or
     * chumps it. The crack-back check counts the same sacrifice fodder in their swing back.
     */
    /** Per declaration, each pump ability's activation count the planner pays (Lethal.pumpTotal's memo), ours and
     *  theirs: no outcome changes the sources; one solver serves one declaration. */
    private final Map<forge.game.spellability.SpellAbility, Integer> ourReps = new HashMap<>();
    private final Map<forge.game.spellability.SpellAbility, Integer> theirReps = new HashMap<>();
    /**
     * Per declaration, for our pumps: whether each of our cards can pump at all (asked once per card, so a
     * board with no pumper costs one lookup per unblocked attacker and nothing else), and a mana pumper's total, which
     * does not depend on the outcome. A sacrifice pumper's total does (its fodder is what the outcome leaves alive).
     */
    private final Map<Card, Boolean> pumper = new HashMap<>();
    private final Map<Card, Integer> manaPumpTotal = new HashMap<>();

    /** Our lands left untapped: they pay for our second main phase and our instants on their turn. */
    static int untappedLands(Player me) {
        int mana = 0;
        for (Card c : landsOf(me)) {
            if (!c.isTapped()) {
                mana++;
            }
        }
        return mana;
    }

    /**
     * The lands on {@code me}'s battlefield: the zone index's maintained land list (a phased-out card left out, as the
     * battlefield's view does), not a walk of the battlefield. Counts only: the list's order is not the zone's.
     */
    static List<Card> landsOf(Player me) {
        final forge.game.zone.Zone bf = me.getZone(ZoneType.Battlefield);
        final List<Card> out = new ArrayList<>();
        for (final Card c : Game.azCarriersIn(bf, ZoneCarriers.LANDS)) {
            if (!c.isPhasedOut() && c.isLand()) {
                out.add(c);
            }
        }
        return out;
    }

    /** Hard cap on block plans generated for one attack (singles first). */
    static final int MAX_PLANS = 600;
    /**
     * block plans per ATTACK declaration, shared across its attack options
     * (each gets min(MAX_PLANS, max(40, total / options))). Every option generated hundreds of defender responses
     * and scored them all to keep a few for the value net -- tens of thousands of plan scorings per declaration on a
     * token board, a large share of a stalled game's time. With identical attackers collapsed, far fewer plans cover
     * what the permutations did.
     */
    static final int TOTAL_PLANS = 20_000;
    /** The plan cap of the blockPlans call in progress. */
    private int planCap = MAX_PLANS;
    /** Nodes the current block-plan search has visited. */
    private long dfsNodes;
    /**
     * *** THE BLOCK-PLAN SEARCH IS CAPPED BY NODES TOO. *** {@link #planCap} counts the plans it keeps; when nearly
     * every complete plan is a pointless throw it keeps almost none, and on a board of many creatures one search ran
     * past the game cap. Past this many nodes it stops with the plans found so far, in its usual order. A count, so a
     * replay stops where its base did. An ordinary board's search never comes near it (the readout's max).
     */
    static final long DFS_NODE_CAP = 50_000L;

    /** Hard cap on attack options considered. */
    static final int MAX_ATTACKS = 128;


    /**
     * Every 20th hit in the JVM's fight table ({@link FightTable}) is recomputed beside the hit ({@link #tableAuditTick}),
     * every hit under -Daz.audit=solvermemoaudit; a mismatch is counted and logged, and the hit is what the search plays
     * on, so the audit's period never changes a game. A mismatch means the key misses something.
     */
    static final int XAUDIT = AzFlags.on("solvermemoaudit") ? 1 : 20;
    /** Which declaration is in progress: ours as the attacker, or a block. */
    private boolean declaringAttack;
    /** Which of this combat's taxes are still to be paid: an attack search pays neither yet, a block search the block
     *  taxes, a search after blocks none (withoutTax reserves only these). */
    private boolean attackTaxUnpaid;
    private boolean blockTaxUnpaid;
    private static final AtomicLong X_LOG_LEFT = new AtomicLong(40);

    /**
     * One game, one seat's cross-turn solver state (held by its ExternalController). Bounded LRU. Per seat, not per
     * game: the controller dies with the game, so nothing here can outlive it, where a static registry keyed on Game
     * would hold whole game graphs.
     */
    /** Responses the pool keeps per attack set: a later board that made one illegal can still be bounded by another. */
    static final int KEPT_RESPONSES = 3;

    private static boolean samePlan(List<int[]> x, List<int[]> y) {
        if (x.size() != y.size()) {
            return false;
        }
        for (int i = 0; i < x.size(); i++) {
            if (x.get(i)[0] != y.get(i)[0] || x.get(i)[1] != y.get(i)[1]) {
                return false;
            }
        }
        return true;
    }

    static final class Memo {
        /** The last attack this controller declared (attacker ids) and the creature board it was declared on. */
        Set<Integer> lastAttack;
        long lastAttackBoard;
        /**
         * *** ONE RESPONSE POOL PER SEAT. *** Per attack set (its attacker ids): the defender's strongest responses the
         * searches found, the newest search's first, at most {@link #KEPT_RESPONSES}. Every attack search writes it, the
         * declared one, a dry what-if, one on a game copy (copies keep card ids), and every attack search reads it: a
         * response is a bound only where it is legal on the searching board and valued there (lazyWitness), so where it
         * was found does not matter.
         */
        final Map<Set<Integer>, List<List<int[]>>> worstResp = lru(4_000);

        /** {@code found} (strongest first) ahead of what the pool held for {@code atk}, without repeats, cut to the cap. */
        void remember(Set<Integer> atk, List<List<int[]>> found) {
            final List<List<int[]>> was = worstResp.get(atk);
            final List<List<int[]>> now = new ArrayList<>(KEPT_RESPONSES);
            for (List<List<int[]>> src : java.util.Arrays.asList(found, was)) {
                if (src == null) {
                    continue;
                }
                for (List<int[]> r : src) {
                    if (now.size() < KEPT_RESPONSES && now.stream().noneMatch(x -> samePlan(x, r))) {
                        now.add(r);
                    }
                }
            }
            worstResp.put(atk, now);
        }
        /** The hand cards this controller's last attack's crack-back safety rests on (CrackPlan), or null. */
        CrackPlan crackPlan;

        private static <K, V> Map<K, V> lru(int cap) {
            return new LinkedHashMap<>(256, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<K, V> e) {
                    return size() > cap;
                }
            };
        }
    }



    private final ExternalController ctl;
    private final NetAgent agent;
    private final Player me;
    private final Map<Integer, Integer> valueCache = new HashMap<>();

    /**
     * A DRY declaration (PreCombat): the attack is searched on a combat no one will fight -- in the precombat main phase,
     * with a pre-combat action laid on the board -- only for its value, so nothing it finds may reach the controller's
     * memo, which describes the declarations actually made: the last attack, the defender's worst responses, the
     * crack-back plan.
     */
    private boolean dry;
    /** The minimax value of the attack the last declaration picked; NaN when nothing could attack. */
    private float lastAttackValue = Float.NaN;

    /**
     * The value of the best attack from the board as it stands, searched as the declaration would search it. With
     * nothing able to attack, the board after a combat with no attack, valued by the same net.
     */
    /**
     * The value of our best block against the attack {@code combat} holds, without declaring it anywhere that matters:
     * run on a COPY's combat (Ambush), whose blocks it assigns and nobody reads. Dry: no declaration is recorded for
     * training and no replay's recorded plan is consumed (chooseWithAgent, combatPiano). NaN if it could not be valued.
     */
    float dryBlockValue(Combat combat) {
        dry = true;
        lastBlockValue = Float.NaN;
        declareBlocks(combat);
        return lastBlockValue;
    }

    private float lastBlockValue = Float.NaN;

    /** The value of one block plan's outcome (dry searches whose plan was never in doubt: none, or the only one). */
    private float dryPlanValue(Combat combat, List<Card[]> plan) {
        final List<CombatOverlay> one = new ArrayList<>(List.of(outcomeOfT(combat, plan)));
        resolvePending(one);
        return (APPROX ? valueMax(one) : value(one))[0];
    }

    /** The outcomes of the attack the last dry search chose, and its span among them: see {@link #revalueChosen}. */
    private List<CombatOverlay> lastChosenOuts;
    private int[] lastChosenSpan;

    /**
     * The attack the last {@link #dryAttackValue} chose, valued again on the board as it stands NOW: each of its
     * outcomes' overlay valued fresh, the worst response kept, as the search's own minimum. For a caller that changed
     * the board after the search (PreCombat.endTurnOnCopy: the turn's temporary effects ended), so the outcomes are
     * valued as they will stand; a rolled outcome is valued by its overlay, since a roll replays a board that is gone.
     * The search's own value where no attack was chosen.
     */
    float revalueChosen() {
        valueMemo.clear();                             // the memo holds the values of the board before the change
        if (lastChosenOuts == null || lastChosenSpan == null) {
            return isolated(true, () -> overlayValues(List.of(newOutcome()))[0]);
        }
        final List<CombatOverlay> mine = lastChosenOuts.subList(lastChosenSpan[0], lastChosenSpan[0] + lastChosenSpan[1]);
        final float[] v = isolated(true, () -> overlayValues(new ArrayList<>(mine)));
        float worst = Float.POSITIVE_INFINITY;
        for (float x : v) {
            if (!Float.isNaN(x)) {
                worst = Math.min(worst, x);
            }
        }
        return Float.isInfinite(worst) ? Float.NaN : worst;
    }

    float dryAttackValue() {
        dry = true;
        lastAttackValue = Float.NaN;
        lastChosenOuts = null;
        lastChosenSpan = null;
        declareAttacks(new Combat(me));
        if (!Float.isNaN(lastAttackValue)) {
            return lastAttackValue;
        }
        return isolated(true, () -> overlayValues(List.of(newOutcome()))[0]);
    }

    CombatSolver(ExternalController ctl, NetAgent agent, Player me) {
        this(ctl, agent, me, false);
    }

    /**
     * {@code inverted}: the search for an OPPONENT ({@code me} is them) by our seat (OppPreCombat). Outcomes are valued from
     * {@code ctl}'s seat, as ever, and negated, so the attack maximised is the one worst for us and the blocks minimised
     * over are our best; the cross-turn memo, which holds our seat's values, is not read or written.
     */
    CombatSolver(ExternalController ctl, NetAgent agent, Player me, boolean inverted) {
        this(ctl, agent, me, inverted, new Live());
    }

    private CombatSolver(ExternalController ctl, NetAgent agent, Player me, boolean inverted, Live live) {
        this.ctl = ctl;
        this.agent = agent;
        this.me = me;
        this.valueSign = inverted ? -1f : 1f;
        this.inverted = inverted;
        this.canBlockMemo = live.canBlockMemo;
        this.sigsG = live.sigsG;
        this.bands = live.bands;
        this.bandsL = live.bandsL;
        this.unblockedDamage = live.unblockedDamage;
        this.unblockedWalker = live.unblockedWalker;
        this.trigMemo = live.trigMemo;
        this.lordMemo = live.lordMemo;
        this.clsById = live.clsById;
        this.twinKeys = live.twinKeys;
        this.attackTax = live.attackTax;
        this.blockTax = live.blockTax;
    }

    /**
     * The answers a search reads off the live cards alone -- legality, signatures, fights, unblocked damage, triggers,
     * classes, taxes -- shared by the branches of one pre-combat root ({@link #searchRoot}) for as long as the live
     * board under them is the same. A trick set changes no live card (it is an overlay), so the branch with nothing done
     * and every set share one group; a layer changes live cards, so each layer's branch has its own. Anything that
     * depends on the set itself (the trick catalogue, mana sources, the race, the crack-back, every overlay value) stays
     * with its branch's own search.
     */
    static final class Live {
        final Map<Integer, Boolean> canBlockMemo = new HashMap<>();
        final Map<Integer, String> sigsG = new HashMap<>();
        final Map<String, Band> bands = new HashMap<>();
        final LongObjMap<Band> bandsL = new LongObjMap<>();
        final Map<Integer, Integer> unblockedDamage = new HashMap<>();
        final Map<String, Integer> unblockedWalker = new HashMap<>();
        final Map<Integer, Boolean> trigMemo = new HashMap<>();
        final Map<Integer, Boolean> lordMemo = new HashMap<>();
        final Map<Integer, String> clsById = new HashMap<>();
        final Map<Integer, String> twinKeys = new HashMap<>();
        final Map<Long, java.util.Optional<forge.game.cost.Cost>> attackTax = new HashMap<>();
        final Map<Long, java.util.Optional<forge.game.cost.Cost>> blockTax = new HashMap<>();
        /** A root's shared block walks, by attack (CombatSolver.derived); null outside a root. */
        Map<String, Node> nodes;
    }

    /** The search is the opponent's ({@code me} is them): their hand is hidden from it, as from our seat. */
    private final boolean inverted;

    // ================================================================== a pre-combat set (PreCombat, OppPreCombat)
    //
    // *** A PRE-COMBAT ACTION IS A TRICK PLAYED BEFORE ATTACKERS. *** A window's candidate (a kill, tap, bounce or blink
    // of a creature, CombatTricks.preCombat) is a trick set laid on the board before this dry declaration: its board --
    // what leaf() makes of the set on an empty combat, the creature gone, tapped or blinked, the card spent, the paying
    // sources tapped -- is copied into every outcome, so the race, the crack-back, the gate and the judge all read it, and
    // the creatures it takes out of the combat are left out of the attacker and blocker lists, which are built from
    // Forge's legality on the live cards. Nothing on the live board changes; a roll-forward's copy plays the set itself.

    /** The set this declaration is searched after, or null. */
    private CombatTricks.Sel pre;
    /** Its board, copied into every outcome; null without a set (and, on an inverted search, their hand hidden even then). */
    private CombatOverlay preBase;
    /** Creatures the set takes out of this combat: killed, bounced, exiled, blinked or tapped. */
    private final Set<Integer> preOut = new HashSet<>();
    /** Cards the set spends from hand: not offered again after blocks. */
    private final Set<Card> preSpent = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());

    /** The value of the best attack after {@code set} (null: none) is played before it; NaN if it could not be laid. */
    float dryAttackValue(CombatTricks.Sel set) {
        withPre(set);
        try {
            return dryAttackValue();
        } finally {
            clearPre();
        }
    }

    /**
     * One child of the pre-combat node ({@link #searchRoot}): nothing done (no set, no layer), a trick set laid
     * (CombatTricks.preCombat), or a layer put on the live cards (PreCombat.Layer). Its search is kept with it: the
     * winning child's is the declaration ({@link #commitAttack}).
     */
    static final class Branch {
        final int option;
        final String what;
        final CombatTricks.Sel set;
        final PreCombat.Layer layer;
        /** What its score subtracts on the logit scale: what laying it alone does to our board (the window's term). */
        float shift;
        /** The value of the best attack after it (for the attacker of an inverted root); NaN if it could not be laid. */
        float attack = Float.NaN;
        /** Its score for us on the logit scale, the window's comparison; NaN if it could not be laid. */
        float score = Float.NaN;
        /** Cut by its siblings' bound: its score is at most the bound, not exact. */
        boolean cut;
        /** The bound it was searched against (its siblings' best, the gap included); -infinity for the first. */
        float bar = Float.NEGATIVE_INFINITY;
        CombatSolver search;
        long nanos;

        Branch(int option, String what, CombatTricks.Sel set, PreCombat.Layer layer) {
            this.option = option;
            this.what = what;
            this.set = set;
            this.layer = layer;
        }
    }

    /**
     * *** THE PRE-COMBAT CHOICE IS THE ROOT OF THE DECLARATION. *** Each branch -- nothing first, then every set and every
     * layer -- is this declaration's search with the branch laid under it, so the attack options, the blocks, the tricks
     * and the leaves below are the declaration's own, and the branches share what reads only the live cards
     * ({@link Live}). On our own turn each branch's search stops where the declaration's side effects begin
     * ({@link #deferTail}) and is kept: whichever branch the window plays, its search is the one declared when attackers
     * are, not searched again. On an inverted root -- their attack, by OppPreCombat -- nobody declares from it.
     */
    static void searchRoot(ExternalController ctl, NetAgent agent, Player me, boolean inverted, List<Branch> branches,
                           double gap) {
        if (agent == null) {
            searchRoot0(ctl, agent, me, inverted, branches, gap);
            return;
        }
        agent.valuer().holding(() -> {
            searchRoot0(ctl, agent, me, inverted, branches, gap);
            return null;
        });
    }

    private static void searchRoot0(ExternalController ctl, NetAgent agent, Player me, boolean inverted,
                                    List<Branch> branches, double gap) {
        final Live shared = new Live();
        shared.nodes = new HashMap<>();
        // *** A NODE PASSES ITS BOUND TO ITS CHILDREN. *** The first child, nothing done, is searched in full; every other
        // is played only if it beats nothing by the gap and every sibling before it, so it is searched against that
        // bar: on our turn its option loop starts there and cuts what cannot reach it; on their turn (their attack
        // after our set) it stops once one of their attacks leaves us below it. A cut child's score is a bound below
        // the bar, so it is never the one played; the child played was searched exactly.
        if (inverted) {
            searchRootInOrder(ctl, agent, me, branches, gap, shared);
            return;
        }
        // *** PREPARE EVERY CHILD, REFINE ONLY THOSE THAT CAN WIN. *** Each child's prepare half (its options, the shared
        // walk's responses filtered for it, their outcomes, one batched valuation of each option's first response) gives
        // an upper bound on its value. Nothing done is refined first: its score plus the gap is the bar every other child
        // must beat to be played. The others are refined best bound first, each against the bar so far; a child whose
        // bound cannot beat the bar is cut without its refine (its valuations past the first, its rolls, its rules).
        // the creatures the root's sets take out: the shared walk keeps what their absence opens; no set, no sharing
        final Set<Card> removable = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        for (Branch b : branches) {
            if (b.set != null) {
                for (CombatTricks.Tpl t : b.set.tpls) {
                    if (t.target != null) {
                        removable.add(t.target);
                    }
                }
            }
        }
        final boolean sharing = branches.stream().anyMatch(b -> b.set != null);
        if (sharing) {
            putRemovable(shared.nodes, removable);
        }
        // nothing done first, prepared and refined: its worst response per attack is every other child's witness
        Map<Set<Integer>, List<List<int[]>>> witness = Map.of();
        for (Branch b : branches) {
            final boolean first = b == branches.get(0);
            final long t0 = System.nanoTime();
            final CombatSolver s = new CombatSolver(ctl, agent, me, false, b.layer == null ? shared : new Live());
            if (b.layer == null && sharing) {
                s.nodes = shared.nodes;                    // nothing and every set: one live board, one walk per attack
            }
            s.deferTail = true;
            s.rootWitness = witness;
            b.search = s;
            final List<Runnable> undo = b.layer == null ? List.of() : PreCombat.apply(b.layer, me);
            try {
                b.attack = s.prepareRoot(b.set);
                if (first && s.isSuspended()) {
                    b.attack = s.finishRoot(Float.NEGATIVE_INFINITY);
                }
            } finally {
                for (int k = undo.size() - 1; k >= 0; k--) {
                    undo.get(k).run();
                }
            }
            if (first) {
                witness = s.deferredWorst;
            }
            b.nanos = System.nanoTime() - t0;
        }
        float bar = Float.NEGATIVE_INFINITY;
        final List<Branch> rest = new ArrayList<>(branches.subList(1, branches.size()));
        rest.sort((x, y) -> Float.compare(boundScore(y), boundScore(x)));
        final List<Branch> order = new ArrayList<>();
        order.add(branches.get(0));
        order.addAll(rest);
        for (Branch b : order) {
            final boolean first = b == branches.get(0);
            b.bar = first ? Float.NEGATIVE_INFINITY : bar;
            final CombatSolver s = b.search;
            if (s.isSuspended()) {
                if (!first && !Float.isInfinite(bar) && !Float.isNaN(bar) && boundScore(b) <= bar) {
                    // its bound cannot beat the bar: never refined, its score that bound
                    b.score = boundScore(b);
                    b.cut = true;
                    s.dropRoot();
                    SolverStats.ROOT_CUT.incrementAndGet();
                    ROOT_CUT_BY_BOUND.incrementAndGet();
                    continue;
                }
                final long t0 = System.nanoTime();
                final float seed = first || Float.isInfinite(bar) || Float.isNaN(bar) ? Float.NEGATIVE_INFINITY
                        : (float) Math.tanh(bar + b.shift);   // the attack value whose score is the bar
                final List<Runnable> undo = b.layer == null ? List.of() : PreCombat.apply(b.layer, me);
                try {
                    b.attack = s.finishRoot(seed);
                } finally {
                    for (int k = undo.size() - 1; k >= 0; k--) {
                        undo.get(k).run();
                    }
                }
                b.nanos += System.nanoTime() - t0;
            }
            b.score = Float.isNaN(b.attack) ? Float.NaN : PreCombat.logit(b.attack) - b.shift;
            b.cut = !first && !Float.isNaN(b.score) && !Float.isInfinite(bar) && b.score <= bar;
            if (b.cut) {
                SolverStats.ROOT_CUT.incrementAndGet();
            }
            if (first) {
                bar = Float.isNaN(b.score) ? Float.NEGATIVE_INFINITY : (float) (b.score + gap);
            } else if (!Float.isNaN(b.score) && b.score > bar) {
                bar = b.score;
            }
        }
    }

    /** A prepared child's bound on the logit scale (its score can be no higher); NaN when it could not be laid. */
    private static float boundScore(Branch b) {
        return Float.isNaN(b.attack) ? Float.NEGATIVE_INFINITY : PreCombat.logit(b.attack) - b.shift;
    }

    static final AtomicLong ROOT_CUT_BY_BOUND = new AtomicLong();

    /**
     * The inverted root (their attack, by OppPreCombat), each child searched in turn: a prepared bound bounds THEIR
     * attack from above, which bounds our score from below, so it cuts nothing there; their attack's search stops early
     * instead ({@link #stopAt}).
     */
    private static void searchRootInOrder(ExternalController ctl, NetAgent agent, Player me, List<Branch> branches,
                                          double gap, Live shared) {
        float bar = Float.NEGATIVE_INFINITY;
        for (Branch b : branches) {
            final long t0 = System.nanoTime();
            // a layer changes the live cards: its child reads them under the layer, apart from the others
            final CombatSolver s = new CombatSolver(ctl, agent, me, true, b.layer == null ? shared : new Live());
            if (b.layer == null) {
                s.nodes = shared.nodes;                    // nothing and every set: one live board, one walk per attack
            }
            s.deferTail = false;
            b.search = s;
            b.bar = b == branches.get(0) ? Float.NEGATIVE_INFINITY : bar;
            if (b != branches.get(0) && !Float.isInfinite(bar) && !Float.isNaN(bar)) {
                final float need = (float) Math.tanh(bar + b.shift);    // the attack value whose score is the bar
                s.stopAt = -need;
            }
            final List<Runnable> undo = b.layer == null ? List.of() : PreCombat.apply(b.layer, me);
            try {
                b.attack = s.dryAttackValue(b.set);
            } finally {
                for (int k = undo.size() - 1; k >= 0; k--) {
                    undo.get(k).run();
                }
            }
            b.nanos = System.nanoTime() - t0;
            b.score = Float.isNaN(b.attack) ? Float.NaN
                    : PreCombat.logit(-b.attack) - b.shift;
            b.cut = !Float.isNaN(b.score) && !Float.isInfinite(bar) && b.score <= bar;
            if (b.cut) {
                SolverStats.ROOT_CUT.incrementAndGet();
            }
            if (b == branches.get(0)) {
                bar = Float.isNaN(b.score) ? Float.NEGATIVE_INFINITY : (float) (b.score + gap);
            } else if (!Float.isNaN(b.score) && b.score > bar) {
                bar = b.score;
            }
        }
    }

    /** A child of the pre-combat node searched on a game copy of its own (its action cast there): its siblings' bound. */
    void bound(float seed, float stop) {
        this.seedBar = seed;
        this.stopAt = stop;
    }

    /** A child's bar from its siblings (searchRoot): its option loop starts there. */
    private float seedBar = Float.NEGATIVE_INFINITY;
    /** An inverted child's stop (searchRoot): their attack worth this much to them leaves us below the bar. */
    private float stopAt = Float.POSITIVE_INFINITY;

    /** The board after {@code set} (null: none) with no combat, as the overlay every outcome of it starts from. */
    CombatOverlay modelBoard(CombatTricks.Sel set) {
        withPre(set);
        try {
            return isolated(true, this::newOutcome);
        } finally {
            clearPre();
        }
    }

    /** The board after {@code set} (null: none), with no combat, valued for this search's side. */
    float dryBoardValue(CombatTricks.Sel set) {
        withPre(set);
        try {
            return isolated(true, () -> overlayValues(List.of(newOutcome()))[0]);
        } finally {
            clearPre();
        }
    }

    private void withPre(CombatTricks.Sel set) {
        pre = set;
        if (set == null && !inverted) {
            return;
        }
        final Player caster = set == null || set.tpls.isEmpty() ? null : set.tpls.get(0).host.getController();
        preCaster = caster;
        final CombatOverlay b = isolated(true, () -> {
            if (set == null) {
                final CombatOverlay o = new CombatOverlay();
                o.canBlockMemo = canBlockMemo;
                return o;
            }
            final Combat none = new Combat(me);
            combatChanged();
            final CombatTricks.Sel nothing = new CombatTricks.Sel();
            try {
                return me.equals(caster) ? leaf(none, List.of(), set, nothing) : leaf(none, List.of(), nothing, set);
            } finally {
                combatChanged();
            }
        });
        if (inverted) {
            b.hand.put(me, new ArrayList<>());             // their hand: hidden from our seat, so from their search
        }
        preBase = b;
        preOut.addAll(b.gone);
        preOut.addAll(b.bounced);
        preOut.addAll(b.exiledFromPlay);
        preOut.addAll(b.pinned);
        if (set != null) {
            for (CombatTricks.Tpl t : set.tpls) {
                if (t.kind == CombatTricks.BLINK && t.target != null) {
                    preOut.add(t.target.getId());          // out of this combat, back at the end step
                }
                if (t.fromHand) {
                    preSpent.add(t.host);
                }
            }
        }
        for (Map.Entry<Integer, Boolean> e : b.tapped.entrySet()) {
            if (e.getValue()) {
                preOut.add(e.getKey());                    // a tapped creature neither attacks nor blocks (lands too: harmless)
            }
        }
        CombatRollout.PRE.set(set == null ? null : new Object[]{set, caster});
        CombatRollout.HIDE_HAND.set(inverted ? me : null);
    }

    private void clearPre() {
        pre = null;
        preBase = null;
        preOut.clear();
        preSpent.clear();
        CombatRollout.PRE.remove();
        CombatRollout.HIDE_HAND.remove();
    }

    /** A new outcome: the pre-combat set's board when there is one, else the live board. */
    private CombatOverlay newOutcome() {
        final CombatOverlay o = new CombatOverlay();
        o.canBlockMemo = canBlockMemo;
        final CombatOverlay base = actBase != null ? actBase
                : declaringAttack && currentTrigState != null && currentTrigState.base() != null
                ? currentTrigState.base() : preBase;
        if (base != null) {
            o.copyBoardFrom(base);
            o.trickOurs = null;
            o.trickTheirs = null;
            o.trickHold = null;
        }
        return o;
    }

    /** Taken out of this combat by the pre-combat set: not an attacker, not a blocker. */
    private boolean outOfCombat(Card c) {
        if (declaringAttack && !currentSac.isEmpty() && currentSac.containsValue(c.getId())) {
            return true;                                   // sacrificed to an attack trigger as the attack begins
        }
        final TrigState ts = declaringAttack ? currentTrigState : null;
        if (ts != null && !ts.out().isEmpty()) {
            return ts.out().contains(c.getId());           // the option's trigger targets, the pre-combat set's included
        }
        return !preOut.isEmpty() && preOut.contains(c.getId());
    }

    /**
     * {@code p}'s combat actions as the trick game offers them: from hand only for this search's own side, and not on an
     * inverted search (their hand is hidden); without what the pre-combat set spent, removed or tapped for its ability.
     */
    private List<CombatTricks.Entry> catalogueOf(Player p) {
        final List<CombatTricks.Entry> c = catalogueOf0(p);
        if (actTapped.isEmpty()) {
            return c;
        }
        final List<CombatTricks.Entry> kept = new ArrayList<>(c.size());
        for (CombatTricks.Entry e : c) {
            if (!(e.tapsHost() && actTapped.contains(e.host().getId()))) {
                kept.add(e);                               // a host the defender's activation tapped cannot tap again
            }
        }
        return kept;
    }

    /**
     * {@code body} priced as after blocks from this search's step: where that is an earlier step (a declaration's search,
     * the first main phase's pre-combat root), the pool every player has floating now is gone by then
     * (ManaPlans.withPoolGone); in the after-blocks steps themselves (trickStep: the live trick plan) it is there.
     */
    private <T> T afterBlocks(java.util.function.Supplier<T> body) {
        return paidIn(CombatSolver::trickStep, body);
    }

    /**
     * {@code body} priced as paid in a step {@code step} accepts: the pool floating now counts only when this search runs
     * in such a step, since every pool empties as its step ends (ManaPlans.withPoolGone). An attack's taxes and triggers
     * are paid in the declare-attackers step, a block's taxes in the declare-blockers step.
     */
    private <T> T paidIn(java.util.function.Predicate<forge.game.phase.PhaseType> step,
                         java.util.function.Supplier<T> body) {
        final forge.game.phase.PhaseHandler ph = me.getGame().getPhaseHandler();
        if (ph != null && step.test(ph.getPhase())) {
            return body.get();
        }
        return ManaPlans.withPoolGone(me.getGame().getPlayers(), body);
    }

    private static boolean attackStep(forge.game.phase.PhaseType p) {
        return p == forge.game.phase.PhaseType.COMBAT_DECLARE_ATTACKERS;
    }

    private static boolean blockStep(forge.game.phase.PhaseType p) {
        return p == forge.game.phase.PhaseType.COMBAT_DECLARE_BLOCKERS;
    }

    private List<CombatTricks.Entry> catalogueOf0(Player p) {
        return trickCatalogue.computeIfAbsent(p, q -> afterBlocks(() -> {
            final List<CombatTricks.Entry> c0 = CombatTricks.catalogue(q, q.equals(me) && !inverted && !ownHandHidden);
            // a read's hidden trick (its world, TrickWorld, or a bluffer's type), in the hand of the player we cannot see
            final List<CombatTricks.Entry> c;
            if (hiddenTricks != null && (mirror ? q.equals(me) : !q.equals(me))) {
                c = new ArrayList<>(c0);
                c.addAll(hiddenTricks);
            } else {
                c = c0;
            }
            if (preBase == null || (preOut.isEmpty() && preSpent.isEmpty())) {
                return c;
            }
            final List<CombatTricks.Entry> kept = new ArrayList<>(c.size());
            for (CombatTricks.Entry e : c) {
                final boolean tappedHost = Boolean.TRUE.equals(preBase.tapped.get(e.host().getId()));
                if (preSpent.contains(e.host()) || preBase.gone.contains(e.host().getId())
                        || preBase.bounced.contains(e.host().getId()) || preBase.exiledFromPlay.contains(e.host().getId())
                        || (e.tapsHost() && tappedHost)) {
                    continue;
                }
                kept.add(e);
            }
            return kept;
        }));
    }

    /** {@code p}'s untapped mana sources less {@code tappedNow} and what the pre-combat set tapped. */
    private List<CombatTricks.Source> sourcesOf(Player p, Set<Integer> tappedNow) {
        if (!actTapped.isEmpty()) {
            final Set<Integer> withAct = new HashSet<>(tappedNow);
            withAct.addAll(actTapped);                     // what the defender's activation paid with
            tappedNow = withAct;
        }
        if (preBase == null || preBase.tapped.isEmpty()) {
            return CombatTricks.sources(p, tappedNow);
        }
        final Set<Integer> t = new HashSet<>(tappedNow);
        for (Map.Entry<Integer, Boolean> e : preBase.tapped.entrySet()) {
            if (e.getValue()) {
                t.add(e.getKey());
            }
        }
        return CombatTricks.sources(p, t);
    }

    /** 1, or -1 for an inverted search: the sign every outcome value carries for this search's side. */
    private final float valueSign;

    /** The outcomes' values for this search's side, on the game it searches (pcv: post-combat values). */
    private float[] pcv(List<CombatOverlay> outs) {
        final float[] v = agent.valuer().postCombatValues(ctl, me.getGame(), outs);
        if (valueSign == 1f) {
            return v;
        }
        final float[] s = new float[v.length];
        for (int i = 0; i < v.length; i++) {
            s[i] = -v[i];
        }
        return s;
    }

    // ================================================================== cross-turn keys

    private final Map<Integer, String> sigsG;  // from the Live group (searchRoot)

    /** {@link #cardSig} of a card, once per card (FightTable); null: not keyable. */
    private String sigG(Card c) {
        if (sigsG.containsKey(c.getId())) {
            return sigsG.get(c.getId());
        }
        final String v = cardSig(c);
        sigsG.put(c.getId(), v);
        return v;
    }

    /** A player's seat in its game: the same in every game of a deal, unlike its object. */
    static int seatOf(Player p) {
        return p == null || p.getGame() == null ? -1 : p.getGame().getPlayers().indexOf(p);
    }

    /**
     * Everything about one card a combat prediction can read, by CONTENT: no ids, timestamps or player objects, so
     * the key holds in any game of the deal. *** CLASS-LEVEL for a creature with no trigger or non-mana activated
     * ability: its NAME, not its id, *** so a stall that keeps adding identical tokens reuses their predictions. A card
     * with abilities is keyed by its twin key ({@link #twinKey0}); null (not keyable) when it has none.
     */
    private String cardSig(Card c) {
        final StringBuilder k = new StringBuilder(96);
        if (isDynamic(c)) {
            final String tk = twinKey0(c, true);
            if (tk.startsWith("!")) {
                return null;
            }
            k.append('#').append(tk);
        } else {
            k.append(c.getName());
        }
        k.append(c.hasSickness() ? "~S" : "~r").append(':')
                .append(c.getNetPower()).append('/').append(c.getNetToughness()).append('/').append(c.getDamage())
                .append(c.isTapped() ? 'T' : 'u').append(c.hasBeenDealtDeathtouchDamage() ? 'X' : '-')
                .append('s').append(c.getShieldCount()).append('p').append(c.getPreventNextDamageTotalShields())
                .append('c').append(c.getController() == null ? -1 : seatOf(c.getController()));
        final List<String> kws = new ArrayList<>();
        for (var kw : c.getKeywords()) {
            kws.add(kw.getOriginal());
        }
        java.util.Collections.sort(kws);
        k.append(kws);
        final List<String> cnt = new ArrayList<>();
        for (var e : c.getCounters().entrySet()) {
            cnt.add(e.getElement() + "=" + e.getCount());
        }
        java.util.Collections.sort(cnt);
        k.append(cnt);
        final List<String> att = new ArrayList<>();
        for (Card x : c.getAttachedCards()) {
            att.add(x.getName() + "@" + x.getCurrentState().getStateName() + "/s" + seatOf(x.getController()));
        }
        java.util.Collections.sort(att);
        k.append(att);
        // A pump ability's prediction reads the mana its controller has open.
        boolean pump = false;
        for (var sa : c.getSpellAbilities()) {
            if (sa != null && sa.isActivatedAbility() && !sa.isManaAbility()) {
                pump = true;
                break;
            }
        }
        if (pump && c.getController() != null) {
            int open = 0;
            for (Card l : c.getController().getCardsIn(ZoneType.Battlefield)) {
                if (l.isLand() && !l.isTapped()) {
                    open++;
                }
            }
            k.append('M').append(open);
        }
        return k.toString();
    }

    private String ctxSigG;

    /**
     * what can reach a fight from outside its creatures, by CONTENT: each battlefield card carrying a
     * combat-relevant trait (PairMemo.combatTraits: combat triggers, damage-changing statics, non-ETB replacements) and
     * every command-zone effect, as its name, state, zone, seat and the text of those traits (its tapped state where a
     * trait mentions it); and, when any of them has a condition or a variable amount, the whole board by content.
     */
    private String fightCtx() {
        if (ctxSigG == null) {
            final Game g = me.getGame();
            final List<String> parts = new ArrayList<>();
            boolean variable = false;
            for (ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Command}) {
                for (Card c : g.getCardsIn(z)) {
                    final List<forge.game.CardTraitBase> tr = z == ZoneType.Command ? allTraits(c) : PairMemo.combatTraits(c);
                    if (tr.isEmpty()) {
                        continue;
                    }
                    final int text = PairMemo.traitText(tr);
                    variable |= (text & 2) != 0;
                    final List<String> ts = new ArrayList<>();
                    for (forge.game.CardTraitBase t : tr) {
                        ts.add(t.getClass().getSimpleName() + ":" + t);
                    }
                    java.util.Collections.sort(ts);
                    parts.add(c.getName() + "@" + c.getCurrentState().getStateName() + "/" + z + "/s" + seatOf(c.getController())
                            + ((text & 1) != 0 ? (c.isTapped() ? "/T" : "/u") : "") + ts);
                }
            }
            java.util.Collections.sort(parts);
            final StringBuilder sb = new StringBuilder(String.join(",", parts));
            if (variable) {
                sb.append("|B").append(seatOf(g.getPhaseHandler().getPlayerTurn())).append(g.getPhaseHandler().getPhase());
                for (Player p : g.getPlayers()) {
                    sb.append("|s").append(seatOf(p)).append(":l").append(p.getLife()).append(":h")
                            .append(p.getCardsIn(ZoneType.Hand).size()).append(":g").append(p.getCardsIn(ZoneType.Graveyard).size());
                    final List<String> bf = new ArrayList<>();
                    for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
                        bf.add(c.getName() + "/" + c.getNetPower() + "/" + c.getNetToughness() + (c.isTapped() ? "T" : "u")
                                + c.getCounters());
                    }
                    java.util.Collections.sort(bf);
                    sb.append(bf);
                }
            }
            ctxSigG = sb.toString();
        }
        return ctxSigG;
    }

    private static List<forge.game.CardTraitBase> allTraits(Card c) {
        final List<forge.game.CardTraitBase> out = new ArrayList<>(c.getTriggers());
        out.addAll(c.getStaticAbilities());
        out.addAll(c.getReplacementEffects());
        return out;
    }

    private static void mismatch(String what, String key, Object memo, Object fresh) {
        if (X_LOG_LEFT.getAndDecrement() > 0) {
            System.out.println("[solver-memo] MISMATCH " + what + " key=" + key + "\n    memo : " + memo
                    + "\n    fresh: " + fresh);
        }
    }

    // ================================================================== blocks

    /** Declare this seat's blocks on the live combat. Returns false if it could not. */

    // *** THE SOLVER NEVER DRAWS FROM THE GAME'S GENERATOR. *** Valuing a declaration runs Forge code that rolls dice
    // (its combat AI), and a replay's prefix re-applies the base game's declaration without that work (the combat
    // piano). Drawing from the game's stream here would leave the replay's stream behind the base's, and the next
    // shuffle or random effect would then deal it a different game while every decision still matched. So the whole
    // declaration runs on a generator seeded from what base and replay share, and the game's is restored after.
    private <T> T isolated(boolean attack, java.util.function.Supplier<T> body) {
        final Game g = me.getGame();
        final long turn = g.getPhaseHandler() == null ? 0 : g.getPhaseHandler().getTurn();
        // a counting generator, so the attack and block memos can still replay the draws a hit skips
        return isolatedWith(new forge.util.MyRandom.CountingRandom(
                ((turn * 31L + g.getRegisteredPlayers().indexOf(me)) * 2L + (attack ? 1 : 0)) * 1_000_003L + 7L), body);
    }

    /** {@link #isolated} on the given generator: a deferred declaration's commit continues its search's own stream. */
    private <T> T isolatedWith(java.util.Random rng, java.util.function.Supplier<T> body) {
        final java.util.Random prior = forge.util.MyRandom.getRandom();
        final Game g = me.getGame();
        forge.util.MyRandom.setRandom(rng);
        final ExternalController priorJudge = CombatTricks.JUDGE.get();
        CombatTricks.JUDGE.set(ctl);
        final boolean liveMemo = LiveMemo.open(g);      // the declaration's outcome encodes ask the same live questions
        try {
            return body.get();
        } finally {
            if (liveMemo) {
                LiveMemo.close();
            }
            forge.util.MyRandom.setRandom(prior);
            if (priorJudge == null) {
                CombatTricks.JUDGE.remove();
            } else {
                CombatTricks.JUDGE.set(priorJudge);
            }
        }
    }

    // ================================================================== diagnostics beside the search

    /**
     * *** A DIAGNOSTIC OBSERVES; IT NEVER STEERS. *** An audit, log or probe that needs more than the search computed
     * (every response's value, trick games the lazy search left pending, rollouts the pruning skipped) computes it
     * between {@link #besideBegin} and {@link #besideEnd}: on a generator of its own, and with every piece of
     * per-declaration state the search reads afterwards put back as it was -- the pending trick games and their
     * leaves, the trick, roll, crack-back, probe and value memos, and the per-declaration roll count. Without that, a
     * diagnostic that rolled an outcome the pruning skipped would hand the search a memo hit where it would have rolled
     * (or hit the cap), a resolved trick game where it would have read a pending one, or a generator further on, and a
     * run with the diagnostic on would play other games than the run without it. A diagnostic works on copies of the
     * option lists ({@link #resolvedCopy}); the search's own lists are never touched. A diagnostic that fails is
     * counted and printed, never the declaration's failure.
     */
    private record Beside(java.util.Random rng, Map<CombatOverlay, Pending> pending,
                          Map<CombatOverlay, CombatOverlay> leafOf, Map<String, CombatOverlay> trickMemo,
                          Map<String, Float> rollMemo, Map<String, Boolean> crackMemo,
                          Map<String, CombatOverlay.Rolled> boardMemo, Map<Object, Float> valueMemo,
                          Set<String> probeSettled, Map<String, java.util.Optional<CombatRollout.AttackProbe>> probeCache,
                          int rollsThisDecl, int declValued, boolean wasBeside, Map<String, TrickGame> games) {
    }

    /** True while a diagnostic runs beside the search: its rollouts stay out of the rollout measurements. */
    private boolean besideRun;

    /** A diagnostic's own generator, seeded alike every time: what it draws is never the search's stream. */
    private static final long BESIDE_SEED = 0x5EEDD1A6L;

    private Beside besideBegin() {
        final Beside s = new Beside(forge.util.MyRandom.getRandom(), new java.util.IdentityHashMap<>(pending),
                new java.util.IdentityHashMap<>(leafOf), new HashMap<>(trickMemo), new HashMap<>(rollMemo),
                new HashMap<>(crackMemo), new HashMap<>(boardMemo), new HashMap<>(valueMemo), new HashSet<>(probeSettled),
                new HashMap<>(probeCache), rollsThisDecl, declValued, besideRun, games);
        games = new HashMap<>(games);
        besideRun = true;
        forge.util.MyRandom.setRandom(new forge.util.MyRandom.CountingRandom(BESIDE_SEED));
        return s;
    }

    private void besideEnd(Beside s) {
        forge.util.MyRandom.setRandom(s.rng());
        pending.clear();
        pending.putAll(s.pending());
        leafOf.clear();
        leafOf.putAll(s.leafOf());
        trickMemo.clear();
        trickMemo.putAll(s.trickMemo());
        rollMemo.clear();
        rollMemo.putAll(s.rollMemo());
        crackMemo.clear();
        crackMemo.putAll(s.crackMemo());
        boardMemo.clear();
        boardMemo.putAll(s.boardMemo());
        valueMemo.clear();
        valueMemo.putAll(s.valueMemo());
        probeSettled.clear();
        probeSettled.addAll(s.probeSettled());
        probeCache.clear();
        probeCache.putAll(s.probeCache());
        rollsThisDecl = s.rollsThisDecl();
        declValued = s.declValued();
        besideRun = s.wasBeside();
        games = s.games();
    }

    private static void besideFailed(String what, RuntimeException e) {
        Failures.fail("CombatSolver.beside." + what, e);   // in the one failures book, as every swallowed failure is
        if (SolverStats.BESIDE_FAILED.incrementAndGet() <= 5) {
            System.out.println("[solver-diagnostic] " + what + " FAILED (the declaration is unaffected): " + e);
            e.printStackTrace(System.out);
        }
    }

    /**
     * A copy of the option lists' outcomes with every pending trick game resolved to its leaf: what a search that
     * resolved everything would have valued. Only between besideBegin and besideEnd, which put the pending games back.
     */
    private List<CombatOverlay> resolvedCopy(List<CombatOverlay> outs) {
        final List<CombatOverlay> c = new ArrayList<>(outs);
        resolvePending(c);
        return c;
    }

    boolean declareBlocks(Combat combat) {
        return agent == null ? declareBlocks0(combat) : agent.valuer().holding(() -> declareBlocks0(combat));
    }

    private boolean declareBlocks0(Combat combat) {
        return isolated(false, () -> SolverDiagnostics.DECL_FILE.isEmpty() ? declareBlocksOn(combat)
                : logged(false, combat, () -> declareBlocksOn(combat)));
    }

    private static final AtomicLong UNTAP_TS = new AtomicLong(Long.MIN_VALUE / 8);

    private void untapProbe(List<CombatOverlay> outs, int[] sp, List<Card> atk, Player opp) {
        try {
            final float[] vv = value(outs.subList(sp[0], sp[0] + sp[1]));
            int k = 0;
            for (int i = 1; i < vv.length; i++) {
                if (vv[i] < vv[k]) {
                    k = i;
                }
            }
            final CombatOverlay o = outs.get(sp[0] + k);
            if (gated(o)) {
                return;                                    // the engine's board, not the overlay's: not this question
            }
            int oppCreatures = 0;
            for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
                if (c.isCreature() && !o.gone.contains(c.getId())) {
                    oppCreatures++;
                }
            }
            for (Card a : atk) {
                if (o.gone.contains(a.getId()) || a.hasKeyword(Keyword.VIGILANCE)
                        || !Boolean.TRUE.equals(o.tapped.get(a.getId()))) {
                    continue;
                }
                final float vT = pcv(List.of(o))[0];
                o.tapped.put(a.getId(), false);
                final float vU;
                final float vV;
                try {
                    vU = pcv(List.of(o))[0];
                    final long ts = UNTAP_TS.incrementAndGet();
                    a.addChangedCardKeywords(new ArrayList<>(List.of("Vigilance")), null, false, ts, null, false);
                    a.updateKeywordsCache();
                    try {
                        vV = pcv(List.of(o))[0];
                    } finally {
                        a.removeChangedCardKeywords(ts, 0L, false);
                        a.updateKeywordsCache();
                    }
                } finally {
                    o.tapped.put(a.getId(), true);
                }
                SolverDiagnostics.untapLine(agent.gameId() + "\t" + me.getGame().getPhaseHandler().getTurn() + "\t"
                        + o.life.getOrDefault(me, me.getLife()) + "\t" + opp.getLife() + "\t"
                        + o.life.getOrDefault(opp, opp.getLife()) + "\t" + a.getName() + "\t" + a.getNetPower() + "\t"
                        + a.getNetToughness() + "\t" + atk.size() + "\t" + oppCreatures + "\t"
                        + String.format("%.4f\t%.4f\t%.4f", vT, vU, vV));
            }
        } catch (RuntimeException e) {
            besideFailed("untapprobe", e);                 // a diagnostic never fails a declaration
        }
    }


    /**
     * The declaration log's race clocks on the board as it stands, read beside the search: not through {@link #race},
     * whose board the search builds at its own moment (before any attacker of ours is declared) and keeps, and with
     * the race's cross-declaration board ({@code RaceBoard.LAST}) and the generator put back, so the search finds both
     * as it would without the log.
     */
    private int[] clocksBeside(Player opp) {
        final RaceBoard last = RaceBoard.LAST.get();
        final java.util.Random prior = forge.util.MyRandom.getRandom();
        forge.util.MyRandom.setRandom(new forge.util.MyRandom.CountingRandom(BESIDE_SEED));
        try {
            final RaceBoard r = PreCombat.withoutEot(() -> RaceBoard.of(me, opp));
            return r == null ? null : r.clocks(0L, 0L, 0L, me.getLife(), opp.getLife(), false);
        } finally {
            forge.util.MyRandom.setRandom(prior);
            RaceBoard.LAST.set(last);
        }
    }

    private boolean logged(boolean attack, Combat combat, java.util.function.Supplier<Boolean> body) {
        final Game g = me.getGame();
        Player opp = attack ? null : combat.getAttackingPlayer();
        if (opp == null) {
            for (Player q : g.getPlayers()) {
                if (!q.equals(me)) {
                    opp = q;
                }
            }
        }
        final int mine = me.getCreaturesInPlay().size();
        final int theirs = opp == null ? 0 : opp.getCreaturesInPlay().size();
        int onUs = -2;
        int onThem = -2;
        final int[] c = opp == null ? null : clocksBeside(opp);
        if (c != null) {
            onUs = c[0] >= RaceBoard.NO_CLOCK ? -1 : c[0];
            onThem = c[1] >= RaceBoard.NO_CLOCK ? -1 : c[1];
        }
        final long board = creatureBoard();
        final long t0 = System.nanoTime();
        final boolean ok = body.get();
        final long ms = (System.nanoTime() - t0) / 1_000_000L;
        int declared = 0;
        if (attack) {
            for (Card a : combat.getAttackers()) {
                declared += me.equals(a.getController()) ? 1 : 0;
            }
        } else {
            for (Card b : combat.getAllBlockers()) {
                declared += me.equals(b.getController()) ? 1 : 0;
            }
        }
        SolverDiagnostics.declLine(Thread.currentThread().getName() + "	" + System.identityHashCode(g) + "	" + me.getId() + "	"
                + Long.toHexString(board) + "	" + (g.getPhaseHandler() == null ? -1 : g.getPhaseHandler().getTurn())
                + "	" + (attack ? "attack" : "block") + "	" + mine + "	" + theirs + "	" + me.getLife() + "	"
                + (opp == null ? -1 : opp.getLife()) + "	" + onUs + "	" + onThem + "	" + ms + "	" + declared);
        return ok;
    }

    private boolean declareBlocksOn(Combat combat) {
        final long t0 = System.nanoTime();
        final long declCpu0 = SolverStats.cpuNow();
        CrackBack.canBlockMemoReset(me.getGame());
        SolverStats.BLOCK_DECISIONS.incrementAndGet();
        SolverStats.tickPrint();
        declaringAttack = false;
        attackTaxUnpaid = false;
        blockTaxUnpaid = true;
        final Game game = me.getGame();
        game.azSuppressCombatView++;                       // see Game.azSuppressCombatView
        LureMemo.begin();                                  // the attackers are declared; our blocks are not assigned yet
        combatChanged();
        if (combat.getAttackingPlayer() != null) {
            race(combat.getAttackingPlayer());
        }
        try {
            final List<Card> attackers = attackersAgainst(combat, me);
            final List<Card> blockers = new ArrayList<>();
            for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
                if (c.isCreature() && !outOfCombat(c) && CombatUtil.canBlock(c, combat)) {
                    blockers.add(c);
                }
            }
            hiddenSpec = null;
            final Player readOppNow = attackers.isEmpty() ? null : attackers.get(0).getController();
            if (readOppNow != null && !blockers.isEmpty() && readsTricks()
                    && !readOppNow.getCardsIn(ZoneType.Hand).isEmpty()) {
                final java.util.LinkedHashSet<Card> fightSet = new java.util.LinkedHashSet<>(attackers);
                fightSet.addAll(blockers);
                final List<Card> fight = new ArrayList<>(fightSet);
                fight.sort(Comparator.comparingInt(Card::getId));
                try {
                    hiddenSpec = buildWorlds(readOppNow, fight, Card::isTapped, TRICK_READ_TYPES);
                    hiddenTapped = Card::isTapped;
                } catch (RuntimeException e) {
                    Failures.fail("CombatSolver.buildWorlds", e);
                    hiddenSpec = null;
                }
            }
            if (attackers.isEmpty() || blockers.isEmpty()) {
                if (dry) {
                    // no blocker: the attack lands; no attacker left: the board as it stands. A dry search is asked for a
                    // value, and an ambush that removes every attacker (Aetherspouts) left NaN here and was never weighed
                    lastBlockValue = dryPlanValue(combat, List.of());
                }
                return true;                                   // nothing to decide
            }
            final List<List<Card[]>> plans = rankOurBlocks(combat, attackers, blockers);
            if (plans.size() <= 1) {
                if (dry) {
                    lastBlockValue = dryPlanValue(combat, plans.isEmpty() ? List.of() : plans.get(0));
                }
                apply(combat, plans.isEmpty() ? List.of() : plans.get(0));
                return true;
            }
            final List<List<Card[]>> kept = plans;
            // A replay's prefix: the base game's plan, by index, with no valuation (NetAgent.combatPiano). Never in a
            // dry search: it would consume the replay's recorded plan for a declaration nobody makes.
            if (agent != null && !dry && kept.size() > 1) {
                final int pi = agent.combatPiano(false, kept.size());
                if (pi >= 0) {
                    apply(combat, kept.get(pi));
                    return true;
                }
            }
            final List<CombatOverlay> all = new ArrayList<>(kept.size());
            for (List<Card[]> p : kept) {
                all.add(outcomeOfT(combat, p));
            }
            resolvePending(all);
            final float[] vk = APPROX ? valueMax(all) : value(all);
            final float[] v = new float[all.size()];
            java.util.Arrays.fill(v, Float.NEGATIVE_INFINITY);
            for (int i = 0; i < vk.length; i++) {
                v[i] = vk[i];
            }
            int best = 0;
            for (int i = 0; i < v.length; i++) {
                if (v[i] > v[best]) {
                    best = i;
                }
            }
            if (SolverDiagnostics.LOG_LEFT.getAndDecrement() > 0) {
                final StringBuilder sb = new StringBuilder("SOLVER BLOCK turn ")
                        .append(me.getGame().getPhaseHandler().getTurn()).append(" life ")
                        .append(me.getLife()).append('\n');
                for (int i = 0; i < kept.size(); i++) {
                    sb.append(i == best ? "  * " : "    ").append(String.format("v=%+.3f h=%+.0f ",
                            v[i], heuristicForMe(all.get(i)))).append(describe(kept.get(i), attackers))
                            .append('\n');
                }
                System.out.print(sb);
            }
            if (!SolverDiagnostics.STATS_PATH.isEmpty()) {
                final long decl = SolverDiagnostics.STATS_DECL.incrementAndGet();
                final StringBuilder respText = new StringBuilder();
                if (decl % 25 == 0) {
                    for (int i = 0; i < kept.size(); i++) {
                        if (v[i] > Float.NEGATIVE_INFINITY) {
                            respText.append(String.format("[%+.3f] ", v[i])).append(plansText(kept.get(i))).append(" | ");
                        }
                    }
                }
                int valued = 0;
                for (float x : v) {
                    valued += x > Float.NEGATIVE_INFINITY ? 1 : 0;
                }
                SolverDiagnostics.statsRow("B\t" + decl + "\t" + me.getGame().getPhaseHandler().getTurn() + "\t" + me.getLife() + "\t"
                        + (attackers.isEmpty() ? "" : attackers.get(0).getController().getLife()) + "\t" + blockers.size()
                        + "\t\t" + attackers.size() + "\t\t\t" + plansText(kept.get(best)) + "\t" + plans.size() + "\t"
                        + MAX_PLANS + "\t" + (plans.size() >= MAX_PLANS ? 1 : 0) + "\t" + kept.size() + "\t" + valued
                        + "\t" + String.format("%.4f", v[best]) + "\t1\t\t\t" + respText);
            }
            if (SolverDiagnostics.DECL_LOG.getAndDecrement() > 0) {
                System.out.printf("DECL block turn %d: %d plans, %d kept, best %+.4f | %s%n",
                        me.getGame().getPhaseHandler().getTurn(), plans.size(), kept.size(), v[best],
                        describe(kept.get(best), attackers));
            }
            final Player attackerP = attackers.isEmpty() ? null : attackers.get(0).getController();
            // *** THE BLOCK IS THE SEARCH'S. *** With their hidden tricks read, the block is the equilibrium over the
            // search's own values (blockRead); no rule re-picks it after. A rollout replay's runner-up is taken on the
            // same scores, so a forced deviation is never undone by a later step.
            final float[] score = v.clone();
            if (attackerP != null && readsTricks()) {
                best = blockRead(combat, attackers, kept, all, v, best, attackerP, score);
            }
            best = chooseWithAgent(false, best, score[best], score, kept.size());
            if ((!TRICK_READ_DIAG.isEmpty() || DecisionRecord.Notes.on()) && !dry && !inverted && agent != null
                    && attackerP != null) {
                trickReadDiag(attackers, all.get(best), attackerP);
            }
            if (DecisionRecord.Notes.on() && !dry && !inverted) {
                blockNotes(kept, score, best);
            }
            lastBlockValue = score[best];
            apply(combat, kept.get(best));
            return true;
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("CombatSolver.declareBlocks", e);
            SolverStats.ERRORS.incrementAndGet();
            SolverStats.FAIL_KINDS.record("block: " + e.getClass().getSimpleName() + ": " + e.getMessage(), e);
            clearMyBlocks(combat);
            return false;
        } finally {
            LureMemo.end();
            game.azSuppressCombatView--;
            game.updateCombatForView();                    // once, on the declaration actually made
            SolverStats.NANOS.addAndGet(System.nanoTime() - t0);
            SolverStats.CPU_NANOS.addAndGet(SolverStats.cpuNow() - declCpu0);
            slowRow(false, System.nanoTime() - t0);
        }
    }

    /**
     * -Daz.trace=trickreaddiag (DEFAULT off; measurement only, no decision reads it): at each of our live block decisions,
     * one line per decision of what trick READING would see -- how many of their attackers our chosen (trickless) block
     * kills for nothing, the tricks of their estimate their untapped mana pays now (CombatTricks.hiddenCandidates) with
     * the chance each is in their hand, and, for measurement only, the payable tricks their REAL hand held. It sizes how
     * often reading would fire and how often a fired spot hides a real trick, and checks that the registry finds the
     * tricks real hands hold. Flushed per line.
     */
    static final String TRICK_READ_DIAG = AzFlags.tracePath("trickreaddiag");
    private static volatile AppendLog trickDiagLog;
    static final java.util.concurrent.atomic.AtomicLong TRICK_DIAG_FAILED = new java.util.concurrent.atomic.AtomicLong();

    private static AppendLog trickDiagLog() {
        AppendLog l = trickDiagLog;
        if (l == null) {
            synchronized (CombatSolver.class) {
                if (trickDiagLog == null) {
                    try {
                        trickDiagLog = AppendLog.at(java.nio.file.Paths.get(TRICK_READ_DIAG))
                                .header("game\tturn\tattackers\tthrown\thand\tunseen\tcandidates\tp_any\tcandidate_chances"
                                        + "\treal_payable\treal_in_candidates\tfunnel\n")
                                .headerIntoEmpty(false).createParent()
                                .onFail(e -> Failures.fail("CombatSolver.trickDiag", e)).open();
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                }
                l = trickDiagLog;
            }
        }
        return l;
    }

    /**
     * Pilot setting trickread (default on, Pilot.SETTINGS; "" off): *** READ THE ATTACKER'S HIDDEN TRICKS BY EQUILIBRIUM ({@link #blockRead}). *** "on"
     * for every seat this solver plays, "0" or "1" for that seat of the game only (a paired self-play arm, the other
     * seat plays as without it). TRICK_READ_TYPES caps the hidden tricks weighed (the likeliest), TRICK_READ_PLANS
     * the block plans a read starts from (the rest enter by their bound), -Daz.trace=trickreadlog writes one line per
     * reading (flushed).
     */
    static final String TRICK_READ = Pilot.setting("trickread");
    static final int TRICK_READ_TYPES = 6;
    static final int TRICK_READ_PLANS = 8;
    static final String TRICK_READ_LOG = AzFlags.tracePath("trickreadlog");
    static final java.util.concurrent.atomic.AtomicLong TRICK_READ_FIRED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TRICK_READ_MIXED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TRICK_READ_CHANGED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TRICK_READ_PLANS_READ = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TRICK_READ_PLANS_PRUNED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TRICK_READ_BOUND_BROKEN = new java.util.concurrent.atomic.AtomicLong();

    static String trickReadReport() {
        return String.format("TRICK READ (blocks): %,d declarations read, %,d plans read and %,d left out by their bound, %,d"
                        + " blocks mixed, %,d blocks other than the trickless best, %,d world cells above their trickless"
                        + " cell (the bound's audit; not taken)%n", TRICK_READ_FIRED.get(), TRICK_READ_PLANS_READ.get(),
                TRICK_READ_PLANS_PRUNED.get(), TRICK_READ_MIXED.get(), TRICK_READ_CHANGED.get(),
                TRICK_READ_BOUND_BROKEN.get());
    }
    private static volatile AppendLog trickReadLog;

    /** The hidden tricks the opponent's catalogue holds while one reading type is valued; null otherwise. */
    private List<CombatTricks.Entry> hiddenTricks;
    /**
     * While a type's cells are valued from their side (passValues): the reading's opponent, the type's trick (a template) and what we know of
     * their hidden cards. Set, the trick game picks THEIR answer by their own side's values (theirLeafValues), as they
     * would choose it seeing the trick they hold; our own choices stay on our values.
     */
    private Player readOpp;
    private Card readTrick;
    private ZoneEncode.TheirView readView;
    /** Set by passValues: resolveAt writes their best value with the hidden trick, and without casting it, here. */
    private float[] gainOut;

    /** Does their set {@code s} cast the reading's hidden trick? */
    private boolean usesReadTrick(CombatTricks.Sel s) {
        for (CombatTricks.Tpl t : s.tpls) {
            if (t.host == readTrick) {
                return true;
            }
        }
        return false;
    }

    /**
     * *** A TYPE ROW'S GAME IS PLAYED ON THE TYPE'S VALUES. *** While the bluffer builds a type row (mirror), every leaf
     * is valued from our seat with our hand as the type's trick plus mean cards ({@link #readView}), the function the
     * row's cells use, and both sides choose on it (zero-sum). Our ordinary values would price a leaf whose spent
     * hypothetical trick took a random real card out of our own hand: a hand that exists in no type.
     */
    private float[] typeLeafValues(List<CombatOverlay> leaves) {
        final long t0 = ZoneEncode.PROF ? System.nanoTime() : 0L;
        final List<CombatOverlay> h = new ArrayList<>(leaves.size());
        for (CombatOverlay l : leaves) {
            h.add(l.withHiddenHand(me, readTrick));
        }
        final float[] v = agent.valuer().valuesFromSeat(me.getGame(), seatOf(me), h, readView);
        if (ZoneEncode.PROF) {
            TYPE_LEAF_NS.addAndGet(System.nanoTime() - t0);
            TYPE_LEAF_STATES.addAndGet(leaves.size());
            TYPE_LEAF_CALLS.incrementAndGet();
        }
        return v;
    }

    /** Measurement (-Daz.trace=readprof): the type rows' leaf valuations, and option 1's ceiling (fightKeys). */
    static final AtomicLong TYPE_LEAF_NS = new AtomicLong();
    static final AtomicLong TYPE_LEAF_STATES = new AtomicLong();
    static final AtomicLong TYPE_LEAF_CALLS = new AtomicLong();
    static final AtomicLong FIGHT_PLANS = new AtomicLong();
    static final AtomicLong FIGHT_DISTINCT = new AtomicLong();

    /**
     * Measurement: for one type at one spot, how many of the reader's plans give the type's trick a DIFFERENT set of
     * fights to touch -- an attacker with its blockers, or alone if unblocked, kept when an entry of the trick can
     * target a creature of it. Plans with the same key share everything a per-fight composition would compute once.
     */
    private void fightKeys(List<Card> atk, List<List<Card[]>> plans, int[] resp, List<CombatTricks.Entry> es) {
        final java.util.Set<String> keys = new HashSet<>();
        for (int b : resp) {
            final Map<Card, List<Card>> by = new java.util.TreeMap<>(Comparator.comparingInt(Card::getId));
            for (Card a : atk) {
                by.put(a, new ArrayList<>());
            }
            for (Card[] pr : plans.get(b)) {
                by.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
            }
            final StringBuilder key = new StringBuilder();
            for (Map.Entry<Card, List<Card>> e : by.entrySet()) {
                final java.util.Set<Card> fight = new HashSet<>(e.getValue());
                fight.add(e.getKey());
                boolean touched = false;
                for (CombatTricks.Entry en : es) {
                    touched |= CombatTricks.canTouch(en, me, fight);
                }
                if (touched) {
                    key.append(e.getKey().getId()).append(':');
                    e.getValue().stream().map(Card::getId).sorted().forEach(id -> key.append(id).append(','));
                    key.append(';');
                }
            }
            keys.add(key.toString());
        }
        FIGHT_PLANS.addAndGet(resp.length);
        FIGHT_DISTINCT.addAndGet(keys.size());
    }

    /** Every leaf valued from the reading opponent's side, their hand as the type's (CombatOverlay.withHiddenHand). */
    private float[] theirLeafValues(List<CombatOverlay> leaves) {
        final List<CombatOverlay> h = new ArrayList<>(leaves.size());
        for (CombatOverlay l : leaves) {
            h.add(l.withHiddenHand(readOpp, readTrick));
        }
        return agent.valuer().valuesFromSeat(me.getGame(), seatOf(readOpp), h, readView);
    }

    /** While a throw is judged as the attacker sees it: our catalogue holds our board's abilities, not our hand. */
    private boolean ownHandHidden;

    /**
     * *** A THROW IS JUDGED WITHOUT OUR HAND. *** How many of {@code opp}'s attackers {@code plan} kills for nothing when
     * our side plays its board abilities only: the attacker cannot see our hand, so an attack that dies only to a trick of
     * ours is no sign of a trick of theirs. The plan's trick game is built again with our hand left out of our catalogue,
     * and the caches it leaves are cleared both ways.
     */
    private int thrownWithoutOurHand(Combat combat, List<Card[]> plan, Player opp) {
        ownHandHidden = true;
        resetTrickGames();
        try {
            final List<CombatOverlay> one = new ArrayList<>(List.of(outcomeOfT(combat, plan)));
            resolvePending(one);
            return thrownBy(one.get(0), opp);
        } finally {
            ownHandHidden = false;
            resetTrickGames();
        }
    }

    // ================================================================== the reading equilibrium, attacker's side

    /** Pilot setting bluff: this seat's attack search values reading spots by the reading equilibrium. */
    static final String BLUFF = Pilot.setting("bluff");
    /** -Daz.trace=blufflog: one line per declaration that had reading spots. */
    static final String BLUFF_LOG = AzFlags.tracePath("blufflog");
    private static volatile AppendLog bluffLog;
    static final AtomicLong READ_DECLS = new AtomicLong();
    static final AtomicLong READ_CANDIDATES = new AtomicLong();
    static final AtomicLong READ_SPOTS = new AtomicLong();
    static final AtomicLong READ_ROWS = new AtomicLong();
    static final AtomicLong READ_SOLVES = new AtomicLong();
    static final AtomicLong READ_NS = new AtomicLong();
    static final AtomicLong READ_DRAWN = new AtomicLong();
    static final AtomicLong READ_DRAW_MOVED = new AtomicLong();
    static final AtomicLong READ_OFF_SUPPORT = new AtomicLong();
    static final AtomicLong READ_BOUNDED = new AtomicLong();
    static final AtomicLong READ_FORCED_CALL = new AtomicLong();
    /** Diagnostic: while the type stage runs, the trick games' own overlay valuations (their leaves, our real seat). */
    private boolean inTypeStage;
    static final AtomicLong TS_OVERLAY_NS = new AtomicLong();
    static final AtomicLong TS_OVERLAY_STATES = new AtomicLong();
    static final AtomicLong TS_NS = new AtomicLong();
    /** -Daz.trace=readprof (diagnostic): one line per attack search that valued reading candidates, by stage. */
    static final String READ_PROF = AzFlags.tracePath("readprof");
    private static volatile AppendLog readProf;
    private long profBlindNs;
    private long profTypeNs;
    private int profBlindN;
    private int profTypeN;

    private static AppendLog readProf() {
        AppendLog l = readProf;
        if (l == null) {
            synchronized (CombatSolver.class) {
                if (readProf == null) {
                    try {
                        readProf = AppendLog.at(java.nio.file.Paths.get(READ_PROF))
                                .header("game\tturn\tseat\tdry\tpre\toptions\tcands\tlive\tspots\tbounded\tblind_built"
                                        + "\ttypes_built\tblind_ms\ttypes_ms\tlp_ms\ttotal_ms\n")
                                .headerIntoEmpty(false).createParent()
                                .onFail(e -> Failures.fail("CombatSolver.readProf", e)).open();
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                }
                l = readProf;
            }
        }
        return l;
    }

    static String readReport() {
        return String.format("  READING EQUILIBRIUM (attacker): %,d declarations with a spot, %,d candidates (%,d "
                        + "bounded out), %,d reading spots (%,d where the reader has to call), %,d trick games for their "
                        + "rows, %,d joint programs, %.1f s; %,d picks drawn from our type's strategy (%,d moved), %,d "
                        + "searched picks outside its support%n",
                READ_DECLS.get(), READ_CANDIDATES.get(), READ_BOUNDED.get(), READ_SPOTS.get(), READ_FORCED_CALL.get(),
                READ_ROWS.get(),
                READ_SOLVES.get(), READ_NS.get() / 1e9, READ_DRAWN.get(), READ_DRAW_MOVED.get(),
                READ_OFF_SUPPORT.get())
                + (!ZoneEncode.PROF ? "" : String.format("  READING EQUILIBRIUM measurement: type-row leaf valuations "
                        + "%.1f s (%,d states in %,d calls); mean-card candidate lists built %,d times, %.1f s; mean-card "
                        + "slot vectors %,d, %.1f s; per-fight ceiling: %,d (type, plan) pairs at type stages, %,d distinct "
                        + "touched-fight sets%n", TYPE_LEAF_NS.get() / 1e9, TYPE_LEAF_STATES.get(), TYPE_LEAF_CALLS.get(),
                        ZoneEncode.CAND_CALLS.get(), ZoneEncode.CAND_NS.get() / 1e9, Net.MEAN_SLOTS.get(),
                        Net.MEAN_NS.get() / 1e9, FIGHT_PLANS.get(), FIGHT_DISTINCT.get()))
                + String.format("  READING EQUILIBRIUM type stage: %.1f s; its trick games' own leaf valuations %.1f s "
                        + "(%,d states); valued from the holder's seat %.1f s (%,d states, all callers)%n", TS_NS.get() / 1e9,
                TS_OVERLAY_NS.get() / 1e9, TS_OVERLAY_STATES.get(), Valuer.SEAT_NS.get() / 1e9,
                Valuer.SEAT_STATES.get());
    }

    private boolean bluffs() {
        if (BLUFF.isEmpty() || inverted || agent == null || trickMode) {
            return false;
        }
        return "on".equals(BLUFF) || String.valueOf(seatOf(me)).equals(BLUFF);
    }

    /** While a reading spot's rows are built: the hidden tricks are on OUR side of the trick game, read as they read us. */
    private boolean mirror;

    /**
     * This declaration's types of our hand as the defender reads them: the tricks of our deck as they estimate it
     * ({@code OppEstimate.unseenExpected} of our side, {@code CombatTricks.hiddenCandidates}), payable now, weighted by the
     * deal ({@code readChance}, typeWeights), the likeliest kept; and our REAL hand's type among them.
     */
    private record ReadTypes(List<String> names, Map<String, List<CombatTricks.Entry>> byName, double[] w, int real,
                             Map<String, Double> unseen) {}

    private ReadTypes readTypes;
    /** This declaration's candidates (an attack a trick of the types can touch), by option. */
    private final Map<List<Card>, Boolean> readCand = new java.util.IdentityHashMap<>();
    /** Each candidate's reading game, built once per declaration (NOT_SPOT when the reader would not read it). */
    private final Map<List<Card>, Spot> spotRows = new java.util.IdentityHashMap<>();

    /**
     * One reading spot's game, as the reader builds it: {@code resp} the option's own responses that are the reader's
     * plans (offsets into its span, the reader's plain block first), {@code cells[t][b]} the reader's value of plan b
     * against type t, valued from our seat with our hand the type's trick plus mean cards of their estimate, and
     * {@code off[t]} the type's hand alone (the plain block with the trick held and not cast). {@code blind[b]}: our
     * search's own value of plan b with our hand hidden, the reader's view on the search's scale. Built in two stages:
     * the blind stage (plans, trigger, {@code blind}, {@code plainBlind}; {@code cells} null) and, only for a spot the
     * bound keeps, the type rows.
     */
    private record Spot(int[] resp, double[][] cells, double[] off, double[] blind, int thrown, boolean multi,
                        CombatOverlay plainBlind) {}

    private static final Spot NOT_SPOT = new Spot(new int[0], new double[0][], new double[0], new double[0], 0, false,
            null);

    /** Our real type's equilibrium strategy over this declaration's options, where it puts weight. */
    private record ReadPick(List<List<Card>> opts, double[] p, int spots, int real, List<Card> prunedPick,
                            float[] conf, Map<List<Card>, Double> plainY) {}

    /** Set by prunedAttack when reading spots were valued; carried to the commit by the tail. */
    private ReadPick readPick;

    /** Block plans valued blind per candidate before keeping the reader's few: the option's first responses. */
    static final int READ_RESPONSES = 24;

    private ReadTypes readTypes(Player opp) {
        final Game g = me.getGame();
        final int hand = me.getCardsIn(ZoneType.Hand).size();
        if (hand == 0) {
            return null;                                   // the reader reads only a hand that could hold a trick
        }
        final Map<String, Double> unseen = OppEstimate.unseenExpected(g, me, agent.pool(seatOf(me)));
        final int unseenN = me.getZone(ZoneType.Library).size() + hand;
        final Map<String, List<CombatTricks.Entry>> byName = new java.util.TreeMap<>();
        final Map<String, Double> q = new HashMap<>();
        for (CombatTricks.Hidden h : afterBlocks(() -> CombatTricks.hiddenCandidates(me, unseen))) {
            byName.computeIfAbsent(h.name(), k -> new ArrayList<>()).add(h.entry());
            q.put(h.name(), CombatTricks.readChance(h.expected(), hand, unseenN));
        }
        final List<String> names = new ArrayList<>();
        for (String n : byName.keySet()) {
            if (q.get(n) > 1e-6) {
                names.add(n);
            }
        }
        if (names.isEmpty()) {
            return null;
        }
        names.sort((x, y) -> Double.compare(q.get(y), q.get(x)) != 0 ? Double.compare(q.get(y), q.get(x))
                : x.compareTo(y));
        while (names.size() > TRICK_READ_TYPES) {
            names.remove(names.size() - 1);
        }
        int real = 0;
        final List<CombatTricks.Entry> re = new ArrayList<>();
        for (Card c : me.getCardsIn(ZoneType.Hand)) {
            re.clear();
            CombatTricks.handEntriesInto(me, c, re, true);
            for (CombatTricks.Entry e : re) {
                if (!CombatTricks.readable(e.kind()) || !Boolean.TRUE.equals(ManaPlans.hasPlan(e.sa(), me))) {
                    continue;
                }
                final int t = names.indexOf(c.getName().toLowerCase(java.util.Locale.ROOT)) + 1;
                if (t > 0 && (real == 0 || t < real)) {
                    real = t;                              // names are by chance: the lower index is the likelier
                }
            }
        }
        final Map<String, List<CombatTricks.Entry>> kept = new java.util.TreeMap<>();
        for (String n : names) {
            kept.put(n, byName.get(n));
        }
        return new ReadTypes(names, kept, typeWeights(names, q), real, unseen);
    }

    /** With {@code atk} declared: can a trick of the types touch its attackers or a creature that could block them? */
    private boolean readCandidate(Combat combat, List<Card> atk, Player opp) {
        final java.util.Set<Card> fight = new java.util.HashSet<>(atk);
        for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature() && CombatUtil.canBlock(c, combat)) {
                fight.add(c);
            }
        }
        for (List<CombatTricks.Entry> es : readTypes.byName().values()) {
            for (CombatTricks.Entry e : es) {
                if (CombatTricks.canTouch(e, me, fight)) {
                    READ_CANDIDATES.incrementAndGet();
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * Of the candidates {@code idx} (their first responses' search values {@code firstV}, NaN where gated), the reading
     * spots whose bound beats {@code bestV}, each one's game built once per declaration; the spots the bound drops go to
     * {@code bounded}. Per candidate: the blind stage (the reader's view, its plans and trigger), then the bound over the
     * reader's plans, then, only if it survives, the type rows.
     */
    private List<Integer> readSpots(Combat combat, Player opp, List<CombatOverlay> outs, List<int[]> span,
                                    List<List<Card>> legal, List<Integer> idx, Map<Integer, float[]> firstV,
                                    float bestV, Map<Integer, Float> bounded) {
        final List<Integer> out = new ArrayList<>();
        final Map<CombatOverlay, Pending> pend0 = new java.util.IdentityHashMap<>(pending);
        final Map<String, CombatOverlay> memo0 = new HashMap<>(trickMemo);
        final Map<String, TrickGame> games0 = games;
        final Map<Player, List<CombatTricks.Entry>> cat0 = new HashMap<>(trickCatalogue);
        final Map<CombatOverlay, CombatOverlay> leaf0 = new java.util.IdentityHashMap<>(leafOf);
        final boolean lazy0 = lazyTricks;
        boolean built = false;
        try {
            for (int i : idx) {
                final List<Card> atk = legal.get(i);
                Spot s = spotRows.get(atk);
                if (s == null) {
                    if (!built) {
                        lazyTricks = false;                // a spot's rows are resolved now, as the reader resolves them
                        built = true;
                    }
                    s = blindStage(combat, opp, atk, outs, span.get(i));
                    spotRows.put(atk, s);
                }
                if (s == NOT_SPOT) {
                    continue;
                }
                // *** THE BOUND, OVER THE READER'S OWN PLANS. *** Whatever mix the reader plays here, our value is an
                // average of the search's values of its plans, so at most the largest; a gated plan bounds nothing.
                final float[] fv = firstV.get(i);
                float bound = Float.NEGATIVE_INFINITY;
                for (int b : s.resp()) {
                    bound = Math.max(bound, fv == null || b >= fv.length || Float.isNaN(fv[b]) ? Float.POSITIVE_INFINITY
                            : fv[b]);
                }
                if (bound <= bestV) {
                    bounded.put(i, bound);
                    READ_BOUNDED.incrementAndGet();
                    continue;
                }
                if (s.cells() == null) {
                    if (!built) {
                        lazyTricks = false;
                        built = true;
                    }
                    s = typeStage(combat, opp, atk, outs, span.get(i), s);
                    spotRows.put(atk, s);
                }
                out.add(i);
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.readSpots", e);
            out.clear();
        } finally {
            if (built) {
                lazyTricks = lazy0;
                mirror = false;
                ownHandHidden = false;
                hiddenTricks = null;
                resetTrickGames();
                games = games0;
                pending.putAll(pend0);
                trickMemo.putAll(memo0);
                trickCatalogue.putAll(cat0);
                leafOf.putAll(leaf0);
                combatChanged();
            }
        }
        if (!out.isEmpty()) {
            READ_DECLS.incrementAndGet();
        }
        return out;
    }

    /** The plans of an option's first responses, as its overlays carry them. */
    private static List<List<Card[]>> firstPlans(List<CombatOverlay> outs, int[] sp, int k) {
        final List<List<Card[]>> plans = new ArrayList<>(k);
        for (int j = 0; j < k; j++) {
            final List<Card[]> p = outs.get(sp[0] + j).plan;
            plans.add(p == null ? List.of() : p);
        }
        return plans;
    }

    /**
     * A candidate's blind stage, or NOT_SPOT: its first responses re-solved with our hand hidden (the reader's view: our
     * side plays its board only), the reader's plain block the worst of them for us; the reader reads only when that
     * block throws one of our attackers or blocks one with two (from our seat). Its plans are the
     * reader's best few by that view.
     */
    private Spot blindStage(Combat combat, Player opp, List<Card> atk, List<CombatOverlay> outs, int[] sp) {
        final int k = Math.min(sp[1], READ_RESPONSES);
        if (k == 0) {
            return NOT_SPOT;
        }
        final List<List<Card[]>> plans = firstPlans(outs, sp, k);
        final long tp = System.nanoTime();
        profBlindN++;
        try {
            declareOption(combat, atk, opp);
            combatChanged();
            LureMemo.begin();
            ownHandHidden = true;
            resetTrickGames();
            final List<CombatOverlay> blind = new ArrayList<>(k);
            for (List<Card[]> p : plans) {
                blind.add(outcomeOfT(combat, p));
            }
            resolvePending(blind);
            READ_ROWS.addAndGet(k);
            final float[] bv = overlayValues(blind);
            final Integer[] ord = new Integer[k];
            for (int j = 0; j < k; j++) {
                ord[j] = j;
            }
            java.util.Arrays.sort(ord, (x, y) -> Float.compare(bv[x], bv[y]) != 0 ? Float.compare(bv[x], bv[y]) : x - y);
            final Map<Card, Integer> per = new HashMap<>();
            for (Card[] pr : plans.get(ord[0])) {
                per.merge(pr[0], 1, Integer::sum);
            }
            boolean multi = false;
            for (int n : per.values()) {
                multi |= n >= 2;
            }
            final int thrown = thrownBy(blind.get(ord[0]), me, opp);
            if (thrown == 0 && !multi) {
                return NOT_SPOT;
            }
            final int nb = Math.min(TRICK_READ_PLANS, k);
            final int[] resp = new int[nb];
            final double[] blindV = new double[nb];
            for (int b = 0; b < nb; b++) {
                resp[b] = ord[b];
                blindV[b] = bv[ord[b]];
            }
            return new Spot(resp, null, null, blindV, thrown, multi, blind.get(resp[0]));
        } finally {
            profBlindNs += System.nanoTime() - tp;
            ownHandHidden = false;
            LureMemo.end();
            for (Card a : atk) {
                combat.removeFromCombat(a);
            }
            combatChanged();
        }
    }

    /**
     * A spot's type rows: the reader's plans' trick games with each type's trick on our side, valued from our seat with
     * our hand the type's trick plus mean cards of their estimate, valued from the holder's seat;
     * the no-trick row is the blind plans valued the same way.
     *
     * <p>*** WHERE THE READER HAS TO CALL, THE SPOT IS ITS PLAIN BLOCK ALONE. *** Holding a trick never makes a block
     * better for the reader: the holder can always decline to cast it, so against any plan a type is worth at least its
     * hand with the trick held and not cast. That holding is valued without a trick game, so the first pass builds only
     * the plain block's trick game per type, and values every plan with each type's trick held. If no other plan, even
     * at that bound, beats the reader's plain block for any type (calling stays best even when the trick blows it out),
     * every other plan is dominated, the reader's equilibrium mix there is the plain block, and the spot enters the
     * joint game with that one plan: exact, at one trick game per type. Otherwise the second pass builds the rest.
     */
    private Spot typeStage(Combat combat, Player opp, List<Card> atk, List<CombatOverlay> outs, int[] sp, Spot s0) {
        final Game g = me.getGame();
        final int k = Math.min(sp[1], READ_RESPONSES);
        final List<List<Card[]>> plans = firstPlans(outs, sp, k);
        final int[] resp = s0.resp();
        final int nb = resp.length;
        final List<String> names = readTypes.names();
        final int nt = names.size() + 1;
        final double[][] cells = new double[nt][nb];
        final double[][] held = new double[nt][nb];
        final double[] off = new double[nt];
        final double[] bl = s0.blind();
        final int mySeat = seatOf(me);
        final ZoneEncode.TheirView view = theirView(me, readTypes.unseen());
        final long tp = System.nanoTime();
        profTypeN++;
        inTypeStage = true;
        try {
            declareOption(combat, atk, opp);
            combatChanged();
            LureMemo.begin();
            ownHandHidden = true;
            resetTrickGames();
            final List<CombatOverlay> blind = new ArrayList<>(nb);
            for (int b = 0; b < nb; b++) {
                blind.add(outcomeOfT(combat, plans.get(resp[b])));
            }
            resolvePending(blind);
            READ_ROWS.addAndGet(nb);
            final List<CombatOverlay> none = new ArrayList<>(nb);
            for (CombatOverlay o : blind) {
                none.add(o.withHiddenHand(me, null));
            }
            final float[] p0 = agent.valuer().valuesFromSeat(g, mySeat, none, view);
            for (int b = 0; b < nb; b++) {
                cells[0][b] = -p0[b];
            }
            mirror = true;
            // first pass: per type, the plain block's trick game, and every plan with the trick held and not cast
            readView = view;
            for (int t = 1; t < nt; t++) {
                hiddenTricks = readTypes.byName().get(names.get(t - 1));
                if (ZoneEncode.PROF) {
                    fightKeys(atk, plans, resp, hiddenTricks);
                }
                final Card trick = hiddenTricks.get(0).host();
                readTrick = trick;
                resetTrickGames();
                final List<CombatOverlay> plainOut = new ArrayList<>(List.of(outcomeOfT(combat, plans.get(resp[0]))));
                resolvePending(plainOut);
                READ_ROWS.incrementAndGet();
                final List<CombatOverlay> h = new ArrayList<>(nb + 1);
                h.add(plainOut.get(0).withHiddenHand(me, trick));
                for (CombatOverlay o : blind) {
                    h.add(o.withHiddenHand(me, trick));
                }
                final float[] tv = agent.valuer().valuesFromSeat(g, mySeat, h, view);
                cells[t][0] = -tv[0];
                for (int b = 0; b < nb; b++) {
                    held[t][b] = -tv[1 + b];
                }
                off[t] = held[t][0] - cells[0][0];
            }
            // the reader's values on the search's scale (as readValue builds them): plan b against type t is at most
            // its blind value plus the type's held-not-cast difference; the plain block against t is its trick game
            boolean forced = true;
            for (int t = 0; t < nt && forced; t++) {
                final double plainR = -bl[0] + (t == 0 ? 0 : cells[t][0] - cells[0][0]);
                for (int b = 1; b < nb; b++) {
                    final double ub = -bl[b] + (t == 0 ? 0 : held[t][b] - cells[0][b]);
                    if (ub > plainR + 1e-9) {
                        forced = false;
                        break;
                    }
                }
            }
            if (forced) {
                READ_FORCED_CALL.incrementAndGet();
                READ_SPOTS.incrementAndGet();
                final double[][] one = new double[nt][1];
                for (int t = 0; t < nt; t++) {
                    one[t][0] = cells[t][0];
                }
                return new Spot(new int[]{resp[0]}, one, off, new double[]{bl[0]}, s0.thrown(), s0.multi(),
                        s0.plainBlind());
            }
            // second pass: the other plans' trick games, per type
            for (int t = 1; t < nt; t++) {
                hiddenTricks = readTypes.byName().get(names.get(t - 1));
                final Card trick = hiddenTricks.get(0).host();
                readTrick = trick;
                resetTrickGames();
                final List<CombatOverlay> rowOuts = new ArrayList<>(nb - 1);
                for (int b = 1; b < nb; b++) {
                    rowOuts.add(outcomeOfT(combat, plans.get(resp[b])));
                }
                resolvePending(rowOuts);
                READ_ROWS.addAndGet(nb - 1);
                final List<CombatOverlay> hidden = new ArrayList<>(nb - 1);
                for (CombatOverlay o : rowOuts) {
                    hidden.add(o.withHiddenHand(me, trick));
                }
                final float[] tv = agent.valuer().valuesFromSeat(g, mySeat, hidden, view);
                for (int b = 1; b < nb; b++) {
                    cells[t][b] = -tv[b - 1];
                }
            }
            READ_SPOTS.incrementAndGet();
            return new Spot(resp, cells, off, bl, s0.thrown(), s0.multi(), s0.plainBlind());
        } finally {
            profTypeNs += System.nanoTime() - tp;
            TS_NS.addAndGet(System.nanoTime() - tp);
            inTypeStage = false;
            readTrick = null;
            readView = null;
            mirror = false;
            ownHandHidden = false;
            hiddenTricks = null;
            LureMemo.end();
            for (Card a : atk) {
                combat.removeFromCombat(a);
            }
            combatChanged();
        }
    }

    /**
     * *** THE READING SPOTS' VALUES: OUR REAL TYPE AGAINST THE READER'S EQUILIBRIUM MIXES. *** Every other option has
     * been valued by the search (its worst response); the joint game is then solved once (MixedBlock.solveJoint): the
     * reader's mix at every spot, against each type of our hand choosing among the spots and its best other option.
     * *** ONE SCALE: THE SEARCH'S. *** A spot's no-trick row is the search's own value of each plan with our hand hidden
     * (the reader's view of it); a type's row is that plus the type's own difference from the no-trick row, as the
     * holder's-seat cells measure it. The other options enter as the search's best of them, with each type's hand
     * offset, as the 11-19 design carries the alternative. A spot is then worth what the search's own values of its responses (rolled where gated) are
     * worth against the reader's mix there: our real type's equilibrium value, which competes in the search's argmax.
     * Returns {best, unused}; sets {@link #readPick}.
     */
    private int[] readValue(List<CombatOverlay> outs, List<int[]> span, float[] conf, List<Integer> cands,
                            List<List<Card>> legal, int best, float bestV, Combat combat, Player opp) {
        final long t0 = System.nanoTime();
        profBlindNs = 0;
        profTypeNs = 0;
        profBlindN = 0;
        profTypeN = 0;
        long lpNs = 0;
        int nLive = 0;
        int nSpots = 0;
        int nBounded = 0;
        try {
            // *** THE BOUND: A MIX IS NO BETTER THAN ITS BEST BLOCK FOR US. *** Whatever mix the reader plays at a spot,
            // our value there is an average of the search's values of its responses, so at most the largest of them
            // (the reader's plans are among a candidate's first READ_RESPONSES responses). A candidate whose largest is
            // at or below the best value already confirmed can never be the pick: it keeps that bound and builds
            // nothing. A gated response counts as unbounded (its overlay value bounds nothing about its roll). Exact for
            // our pick; the joint game then lacks that spot for the types we do not hold, which moves the reader's mixes
            // elsewhere only slightly.
            final Set<Integer> unvalued = new HashSet<>();
            final List<Integer> live = new ArrayList<>();
            final Map<Integer, float[]> firstV = new HashMap<>();
            for (int oi : cands) {
                final int[] sp = span.get(oi);
                final int k = Math.min(sp[1], READ_RESPONSES);
                if (lazyTricks) {
                    resolveSpans(outs, List.of(new int[]{sp[0], k}));
                }
                final List<CombatOverlay> first = new ArrayList<>(outs.subList(sp[0], sp[0] + k));
                final float[] ov = overlayValues(first);
                float bound = Float.NEGATIVE_INFINITY;
                for (int b = 0; b < k; b++) {
                    if (gated(first.get(b))) {
                        ov[b] = Float.NaN;                 // a gated response bounds nothing
                        bound = Float.POSITIVE_INFINITY;
                    } else {
                        bound = Math.max(bound, ov[b]);
                    }
                }
                firstV.put(oi, ov);
                if (k > 0 && bound <= bestV) {             // no response at all beats the best: not even a spot's
                    conf[oi] = bound;
                    unvalued.add(oi);
                    READ_BOUNDED.incrementAndGet();
                } else {
                    live.add(oi);
                }
            }
            final Map<Integer, Float> boundedOut = new HashMap<>();
            final List<Integer> spots = live.isEmpty() ? List.of()
                    : readSpots(combat, opp, outs, span, legal, live, firstV, bestV, boundedOut);
            nLive = live.size();
            nSpots = spots.size();
            nBounded = unvalued.size() + boundedOut.size();
            for (Map.Entry<Integer, Float> e : boundedOut.entrySet()) {
                conf[e.getKey()] = e.getValue();           // a spot whose reader's plans cannot beat the best
                unvalued.add(e.getKey());
            }
            final Set<Integer> spotSet = new HashSet<>(spots);
            for (int oi : live) {
                if (!spotSet.contains(oi) && !unvalued.contains(oi)) {
                    conf[oi] = worstOf(outs, span.get(oi));    // no reading spot: valued as the search values any option
                    if (conf[oi] > bestV) {
                        bestV = conf[oi];
                        best = oi;
                    }
                }
            }
            if (spots.isEmpty()) {
                return new int[]{best, 0};
            }
            final int nr = spots.size();
            final int nt = readTypes.names().size() + 1;
            int bestN = -1;
            for (int i = 0; i < conf.length; i++) {
                if (!spotSet.contains(i) && !unvalued.contains(i) && (bestN < 0 || conf[i] > conf[bestN])) {
                    bestN = i;
                }
            }
            final double[][][] dd = new double[nr][][];
            final double[] offMean = new double[nt];
            for (int r = 0; r < nr; r++) {
                final Spot s = spotRows.get(legal.get(spots.get(r)));
                dd[r] = new double[nt][s.resp().length];
                for (int t = 0; t < nt; t++) {
                    for (int b = 0; b < s.resp().length; b++) {
                        dd[r][t][b] = -s.blind()[b] + (s.cells()[t][b] - s.cells()[0][b]);
                    }
                    offMean[t] += s.off()[t] / nr;
                }
            }
            final double[] d = new double[nt];
            for (int t = 0; t < nt; t++) {
                d[t] = bestN < 0 ? Double.POSITIVE_INFINITY : -conf[bestN] + offMean[t];
            }
            final long tl = System.nanoTime();
            final MixedBlock.Joint j = MixedBlock.solveJoint(dd, d, readTypes.w(), new int[nr]);
            lpNs = System.nanoTime() - tl;
            READ_SOLVES.incrementAndGet();
            if (j == null) {
                return new int[]{best, 0};
            }
            for (int r = 0; r < nr; r++) {
                final int oi = spots.get(r);
                final int[] sp = span.get(oi);
                final Spot s = spotRows.get(legal.get(oi));
                final List<int[]> heads = new ArrayList<>();
                for (int b : s.resp()) {
                    heads.add(new int[]{sp[0] + b, 1});
                }
                if (lazyTricks) {
                    resolveSpans(outs, heads);
                }
                final List<CombatOverlay> rs = new ArrayList<>();
                for (int b : s.resp()) {
                    rs.add(outs.get(sp[0] + b));
                }
                final float[] ov = overlayValues(rs);
                double v = 0;
                for (int b = 0; b < s.resp().length; b++) {
                    final Float rv = gated(rs.get(b)) ? rolled(rs.get(b), ov[b]) : null;
                    v += j.y()[r][b] * (rv != null ? rv : ov[b]);
                }
                conf[oi] = (float) v;
                if (conf[oi] > bestV) {
                    bestV = conf[oi];
                    best = oi;
                }
            }
            final int real = readTypes.real();
            final List<List<Card>> sup = new ArrayList<>();
            final List<Double> ps = new ArrayList<>();
            for (int r = 0; r < nr; r++) {
                if (j.choose()[real][r] > 1e-6) {
                    sup.add(legal.get(spots.get(r)));
                    ps.add(j.choose()[real][r]);
                }
            }
            if (bestN >= 0 && j.other()[real] > 1e-6) {
                sup.add(legal.get(bestN));
                ps.add(j.other()[real]);
            }
            final double[] p = new double[ps.size()];
            for (int i = 0; i < p.length; i++) {
                p[i] = ps.get(i);
            }
            // per reading spot: the chance the reader's equilibrium mix plays its plain block there (the bluff log)
            final Map<List<Card>, Double> plainY = new java.util.IdentityHashMap<>();
            for (int r = 0; r < nr; r++) {
                plainY.put(legal.get(spots.get(r)), j.y()[r][0]);
            }
            readPick = new ReadPick(sup, p, nr, real, legal.get(best), conf.clone(), plainY);
            return new int[]{best, 0};
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.readValue", e);
            return new int[]{best, 0};
        } finally {
            final long total = System.nanoTime() - t0;
            READ_NS.addAndGet(total);
            if (!READ_PROF.isEmpty()) {
                readProf().line(String.format(java.util.Locale.ROOT,
                        "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.1f\t%.1f\t%.2f\t%.1f",
                        agent.gameId(), me.getGame().getPhaseHandler().getTurn(), seatOf(me), dry ? 1 : 0,
                        pre != null ? 1 : 0, conf.length, cands.size(), nLive, nSpots, nBounded, profBlindN,
                        profTypeN, profBlindNs / 1e6, profTypeNs / 1e6, lpNs / 1e6, total / 1e6));
            }
        }
    }

    /** An option's worst response: the overlay where trusted, the roll where gated, every response resolved. */
    private float worstOf(List<CombatOverlay> outs, int[] sp) {
        if (sp[1] == 0) {
            return Float.NEGATIVE_INFINITY;
        }
        if (lazyTricks) {
            resolveSpans(outs, List.of(sp));
        }
        final List<CombatOverlay> rs = new ArrayList<>(outs.subList(sp[0], sp[0] + sp[1]));
        final float[] ov = overlayValues(rs);
        float m = Float.POSITIVE_INFINITY;
        for (int k = 0; k < rs.size(); k++) {
            final Float rv = gated(rs.get(k)) ? rolled(rs.get(k), ov[k]) : null;
            m = Math.min(m, rv != null ? rv : ov[k]);
        }
        return m;
    }

    /**
     * *** THE EQUILIBRIUM MIXES, AND ONLY THERE. *** The search's pick stands unless it lies in the support of our real
     * type's equilibrium strategy with other options beside it: our type is then indifferent between them, and the
     * equilibrium has it choose among them with its strategy's chances (a seeded draw). A pick outside the support (the
     * search's own values disagree with the game's) stands, and is counted.
     */
    private int drawRead(ReadPick rp, List<List<Card>> legal, int best, Player opp) {
        int at = -1;
        for (int i = 0; i < rp.opts().size(); i++) {
            if (rp.opts().get(i) == legal.get(best)) {
                at = i;
            }
        }
        int pick = best;
        double u = Double.NaN;
        if (at < 0) {
            READ_OFF_SUPPORT.incrementAndGet();
        } else if (rp.opts().size() > 1) {
            READ_DRAWN.incrementAndGet();
            final java.util.Random rnd = new java.util.Random(java.util.Objects.hash(agent.gameId(),
                    me.getGame().getPhaseHandler().getTurn(), seatOf(me), 0xB1FF));
            u = rnd.nextDouble();
            double acc = 0;
            int k = rp.opts().size() - 1;
            for (int i = 0; i < rp.p().length; i++) {
                acc += rp.p()[i];
                if (u < acc) {
                    k = i;
                    break;
                }
            }
            for (int i = 0; i < legal.size(); i++) {
                if (legal.get(i) == rp.opts().get(k)) {
                    pick = i;
                }
            }
            if (pick != best) {
                READ_DRAW_MOVED.incrementAndGet();
            }
        }
        if (!BLUFF_LOG.isEmpty()) {
            final StringBuilder sup = new StringBuilder();
            for (int i = 0; i < rp.opts().size(); i++) {
                final StringBuilder nm = new StringBuilder();
                for (Card c : rp.opts().get(i)) {
                    nm.append(nm.length() == 0 ? "" : "+").append(c.getName());
                }
                sup.append(i == 0 ? "" : " | ").append(nm.length() == 0 ? "(none)" : nm)
                        .append(String.format(java.util.Locale.ROOT, " %.3f", rp.p()[i]));
            }
            final StringBuilder sv = new StringBuilder();
            for (List<Card> o : rp.opts()) {
                for (int i = 0; i < legal.size(); i++) {
                    if (legal.get(i) == o && i < rp.conf().length) {
                        sv.append(sv.length() == 0 ? "" : ",")
                                .append(String.format(java.util.Locale.ROOT, "%.4f", rp.conf()[i]));
                    }
                }
            }
            final Double py = rp.plainY().get(legal.get(pick));
            bluffLog().line(String.format(java.util.Locale.ROOT, "%d\t%d\t%d\t%d\t%s\t%d\t%s\t%d\t%d\t%s\t%d\t%s\t%s\t%d\t%s",
                    agent.gameId(), me.getGame().getPhaseHandler().getTurn(), seatOf(me), rp.spots(),
                    rp.real() == 0 ? "none" : readTypes == null ? "?" : readTypes.names().get(rp.real() - 1),
                    at < 0 ? 0 : 1, sup, best, pick, Double.isNaN(u) ? "" : String.format(java.util.Locale.ROOT, "%.4f", u),
                    legal.get(best) == rp.prunedPick() ? 1 : 0,
                    best < rp.conf().length ? String.format(java.util.Locale.ROOT, "%.4f", rp.conf()[best]) : "", sv,
                    py == null ? 0 : 1, py == null ? "" : String.format(java.util.Locale.ROOT, "%.4f", py)));
        }
        return pick;
    }

    private static AppendLog bluffLog() {
        AppendLog l = bluffLog;
        if (l == null) {
            synchronized (CombatSolver.class) {
                if (bluffLog == null) {
                    try {
                        bluffLog = AppendLog.at(java.nio.file.Paths.get(BLUFF_LOG))
                                .header("game\tturn\tseat\tspots\treal_type\tpick_in_support\tsupport\tsearched\tplayed"
                                        + "\tdraw\tsearched_is_pruned_pick\tsearched_value\tsupport_values\tplayed_is_spot"
                                        + "\tpredicted_plain_y\n")
                                .headerIntoEmpty(false).createParent()
                                .onFail(e -> Failures.fail("CombatSolver.bluffLog", e)).open();
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                }
                l = bluffLog;
            }
        }
        return l;
    }

    /** -Daz.trace=readwhy (diagnostic): one line per block declaration where reading was asked, and how it ended. */
    static final String READ_WHY = AzFlags.tracePath("readwhy");
    private static volatile AppendLog readWhyLog;

    private void readWhy(List<Card> attackers, List<Card[]> best, String why, String detail, int thrown, boolean multi) {
        if (READ_WHY.isEmpty() && !DecisionRecord.Notes.on()) {
            return;
        }
        final StringBuilder at = new StringBuilder();
        for (Card a : attackers) {
            at.append(at.length() == 0 ? "" : "+").append(a.getName()).append(' ').append(a.getNetPower()).append('/')
                    .append(a.getNetToughness());
        }
        final String line = String.format(java.util.Locale.ROOT, "%d\t%d\t%d\t%s\t%s\t%s\t%d\t%d\t%s", agent.gameId(),
                me.getGame().getPhaseHandler().getTurn(), seatOf(me), why, at, plansText(best), thrown, multi ? 1 : 0,
                detail);
        DecisionRecord.Notes.add("[readwhy] " + line);
        if (READ_WHY.isEmpty()) {
            return;                                    // kept with a recorded decision only
        }
        AppendLog l = readWhyLog;
        if (l == null) {
            synchronized (CombatSolver.class) {
                if (readWhyLog == null) {
                    try {
                        readWhyLog = AppendLog.at(java.nio.file.Paths.get(READ_WHY))
                                .header("game\tturn\tseat\twhy\tattackers\tbest_block\tthrown\tmulti\tdetail\n")
                                .headerIntoEmpty(false).createParent()
                                .onFail(e -> Failures.fail("CombatSolver.readWhyLog", e)).open();
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                }
                l = readWhyLog;
            }
        }
        l.line(line);
    }

    private boolean readsTricks() {
        if (TRICK_READ.isEmpty() || dry || inverted || agent == null) {
            return false;
        }
        return "on".equals(TRICK_READ) || String.valueOf(seatOf(me)).equals(TRICK_READ);
    }

    private static AppendLog trickReadLog() {
        AppendLog l = trickReadLog;
        if (l == null) {
            synchronized (CombatSolver.class) {
                if (trickReadLog == null) {
                    try {
                        trickReadLog = AppendLog.at(java.nio.file.Paths.get(TRICK_READ_LOG))
                                .header("game\tturn\tseat\thand\ttypes\tweights\talt\tplans\tread\trows\tmix"
                                        + "\tattacks\tplain\tpicked\n")
                                .headerIntoEmpty(false).createParent()
                                .onFail(e -> Failures.fail("CombatSolver.trickReadLog", e)).open();
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                }
                l = trickReadLog;
            }
        }
        return l;
    }

    /** Clears every per-declaration cache a trick game reads, so the next one is built from the catalogue afresh. */
    private void resetTrickGames() {
        games = new HashMap<>();
        trickCatalogue.clear();
        trickMemo.clear();
        pending.clear();
        leafOf.clear();
    }

    /** Reading's type weights from per-trick chances: exclusive single tricks (a hand of two is read as its likelier),
     *  no trick the rest; normalised. */
    private static double[] typeWeights(List<String> names, Map<String, Double> q) {
        final double[] qs = new double[names.size()];
        for (int k = 0; k < qs.length; k++) {
            qs[k] = q.get(names.get(k));
        }
        return typeWeights(qs);
    }

    /** {@link #typeWeights(List, Map)} on the types' chances, in order. */
    private static double[] typeWeights(double[] qs) {
        final int nt = qs.length + 1;
        final double[] w = new double[nt];
        double none = 1;
        for (double qt : qs) {
            none *= 1 - qt;
        }
        w[0] = none;
        double sum = none;
        for (int t = 1; t < nt; t++) {
            final double qt = qs[t - 1];
            w[t] = none / Math.max(1e-9, 1 - qt) * qt;
            sum += w[t];
        }
        for (int t = 0; t < nt; t++) {
            w[t] /= sum;
        }
        return w;
    }

    /**
     * How many of {@code opp}'s attackers block {@code o} kills for NOTHING: none of our blockers on it dies, and *** NO
     * CARD OF OURS PAYS FOR THE KILL. *** A kill that costs a card is not free: a creature sacrificed to an outlet, a host
     * sacrificed for its ability, anything of ours exiled or returned to hand. So when a card of ours leaves play in
     * {@code o} and was blocking nothing (a blocker on another attacker is that attacker's trade, not a cost), no attacker
     * is thrown. Mana and taps are not cards.
     */
    private int thrownBy(CombatOverlay o, Player opp) {
        return thrownBy(o, opp, me);
    }

    /** {@link #thrownBy} with the defending side {@code def} named: whose card paying for a kill makes it no throw. */
    private int thrownBy(CombatOverlay o, Player opp, Player def) {
        int thrown = 0;
        final Map<Card, List<Card>> byA = new HashMap<>();
        final Set<Integer> blocking = new HashSet<>();
        if (o.plan != null) {
            for (Card[] pr : o.plan) {
                byA.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
                blocking.add(pr[1].getId());
            }
        }
        for (Card c : def.getCardsIn(ZoneType.Battlefield)) {
            final int id = c.getId();
            if (!blocking.contains(id)
                    && (o.gone.contains(id) || o.exiledFromPlay.contains(id) || o.bounced.contains(id))) {
                return 0;                                      // a card of the defender's paid for this combat's kills
            }
        }
        for (Map.Entry<Card, List<Card>> en : byA.entrySet()) {
            final Card a = en.getKey();
            if (!opp.equals(a.getController()) || !o.gone.contains(a.getId())) {
                continue;
            }
            boolean killed = false;
            for (Card b : en.getValue()) {
                killed |= o.gone.contains(b.getId());
            }
            if (!killed && !deathWorthSomething(List.of(a))) {
                thrown++;
            }
        }
        return thrown;
    }

    /**
     * What we know of {@code opp}'s hidden cards, for valuing a cell from their side: {@code unseen} (our estimate of
     * their library and hand together) as the mean card's source, and as their library zone the same estimate scaled to
     * their library's size in whole cards (largest remainder), the form that zone always has.
     */
    private static ZoneEncode.TheirView theirView(Player opp, Map<String, Double> unseen) {
        final int lib = opp.getZone(ZoneType.Library).size();
        double total = 0;
        for (double v : unseen.values()) {
            total += Math.max(0, v);
        }
        final Map<String, Integer> whole = new java.util.TreeMap<>();
        if (total > 0 && lib > 0) {
            final List<Map.Entry<String, Double>> rem = new ArrayList<>();
            int placed = 0;
            for (Map.Entry<String, Double> e : new java.util.TreeMap<>(unseen).entrySet()) {
                final double x = Math.max(0, e.getValue()) * lib / total;
                final int n = (int) Math.floor(x);
                if (n > 0) {
                    whole.put(e.getKey(), n);
                    placed += n;
                }
                rem.add(Map.entry(e.getKey(), x - n));
            }
            rem.sort((a, b) -> Double.compare(b.getValue(), a.getValue()) != 0 ? Double.compare(b.getValue(), a.getValue())
                    : a.getKey().compareTo(b.getKey()));
            for (int i = 0; i < rem.size() && placed < lib; i++, placed++) {
                whole.merge(rem.get(i).getKey(), 1, Integer::sum);
            }
        }
        return new ZoneEncode.TheirView(seatOf(opp), unseen, whole);
    }

    /**
     * *** TRICK READING BY EQUILIBRIUM, AS THE BLOCK DECISION. *** When they attack and hold cards, each hidden trick
     * their open mana pays now and that can touch the fight (hiddenSpec, built before our plans are enumerated:
     * buildWorlds on the attackers and our blockers) is a TYPE of attacker; the block is the mix over our plans no type can exploit
     * ({@link MixedBlock#solve}), each type weighed by the chance its trick is the hand's (typeWeights), each type's
     * alternative their best trickless attack ({@link OppPreCombat#tricklessAttack}): their attack is a choice that
     * tells us about their hand, so a type that would do better not attacking so is read as not here.
     *
     * <p>*** ONE SCALE: THE SEARCH'S. *** The no-trick row is each plan's search value (rolled where the search rolled
     * it); a type's row is that plus what its trick changes there -- the plan's trick game played again with the trick in
     * their catalogue (a world, TrickWorld), their answer the one worst for us, as for any trick they show -- against the
     * plan's trickless cell, never above zero. Our seat reads their hand as a count, so holding a trick moves no value.
     * A kill or bounce they hold can be cast after combat whatever we block: each cell also offers that use (laterUses)
     * and takes the worse, and each type's alternative carries the same use on the plain best block.
     *
     * <p>*** PLANS ENTER BY THE SEARCH'S OWN BOUND (column generation, exact). *** No cell of a plan exceeds its
     * trickless value, or for a gated plan never rolled, its overlay value plus the roll's upper bound. After each solve
     * the attacker's side of the equilibrium weighs the types (x_t: a type's weight times the chance it attacks so); a
     * plan can only raise the value if its bound times sum x reaches the best plan's sum x_t * row; one that cannot is
     * never rolled or played in any world. One that can is rolled if gated, read in every world and added; the program
     * is solved again until no plan can. The alternative is searched once some row first differs from the no-trick row.
     *
     * <p>Returns the plan to declare (drawn from the mix by a generator seeded by the game, turn and seat, so a replay
     * draws the same); {@code score} gets each plan's value against the attacker's equilibrium types, a plan never read
     * keeping its bound. {@code best} with {@code score} = {@code v} when they hold nothing readable.
     */
    private int blockRead(Combat combat, List<Card> attackers, List<List<Card[]>> kept, List<CombatOverlay> all,
                          float[] v, int best, Player opp, float[] score) {
        System.arraycopy(v, 0, score, 0, v.length);
        if (opp.getCardsIn(ZoneType.Hand).isEmpty()) {
            readWhy(attackers, kept.get(best), "hand0", "", -1, false);
            return best;
        }
        final List<TrickWorld> ws = hiddenSpec == null ? List.of() : hiddenSpec;
        if (ws.isEmpty()) {
            readWhy(attackers, kept.get(best), "no_type", "", -1, false);
            return best;
        }
        TRICK_READ_FIRED.incrementAndGet();
        try {
            return blockRead0(combat, attackers, kept, all, v, best, opp, score, ws);
        } catch (RuntimeException e) {
            System.arraycopy(v, 0, score, 0, v.length);
            Failures.fail("CombatSolver.blockRead", e);
            return best;
        }
    }

    private int blockRead0(Combat combat, List<Card> attackers, List<List<Card[]>> kept, List<CombatOverlay> all,
                           float[] v, int best, Player opp, float[] score, List<TrickWorld> ws) {
        final int n = all.size();
        final int nt = ws.size() + 1;
        final double[] qs = new double[ws.size()];
        for (int k = 0; k < qs.length; k++) {
            qs[k] = ws.get(k).q;
        }
        final double[] w = typeWeights(qs);
        final float[] ov = overlayValues(all);
        // each plan's search value where exact, and its upper bound: a gated plan never rolled is bounded by its roll's
        // top (bound), as valueMax bounds it
        final double[] s = new double[n];
        final double[] ub = new double[n];
        final boolean[] exact = new boolean[n];
        for (int i = 0; i < n; i++) {
            final CombatOverlay o = all.get(i);
            s[i] = v[i];
            ub[i] = v[i];
            exact[i] = o.rollKey == null || o.rollControl || rollMemo.containsKey(o.rollKey);
            if (!exact[i]) {
                ub[i] = ov[i] + bound(o, 0);
            }
        }
        final List<Integer> cols = new ArrayList<>();
        final List<double[]> rows = new ArrayList<>();          // per column: its value against each type, row 0 none
        final double[][] late = new double[1][];                // the plain best's after-combat use per type
        final boolean[] matters = {false};
        double alt = Float.NaN;
        boolean altDone = false;
        final java.util.Set<Integer> tried = new HashSet<>();
        // the plain best first, then the best bounded
        final Integer[] ord = new Integer[n];
        for (int i = 0; i < n; i++) {
            ord[i] = i;
        }
        java.util.Arrays.sort(ord, (x, y) -> Double.compare(ub[y], ub[x]) != 0 ? Double.compare(ub[y], ub[x]) : x - y);
        final List<Integer> first = new ArrayList<>();
        first.add(best);
        for (int i : ord) {
            if (first.size() >= TRICK_READ_PLANS) {
                break;
            }
            if (i != best && Double.isFinite(ub[i])) {
                first.add(i);
            }
        }
        addBlockColumns(combat, kept, all, ov, s, exact, first, ws, best, cols, rows, late, matters, tried, opp);
        MixedBlock.Mix mix = null;
        double[] x = null;
        while (true) {
            if (matters[0] && !altDone) {
                altDone = true;
                final long seed = (long) me.getGame().getPhaseHandler().getTurn() * 1_000_003L + seatOf(me) * 7_919L + 101L;
                alt = OppPreCombat.tricklessAttack(ctl, agent, me.getGame(), me, opp, attackers, seed);
            }
            final int nc = cols.size();
            final double[][] m = new double[nt][nc];
            for (int j = 0; j < nc; j++) {
                for (int t = 0; t < nt; t++) {
                    m[t][j] = rows.get(j)[t];
                }
            }
            final double[] a = new double[nt];
            for (int t = 0; t < nt; t++) {
                // their trickless attack, carried onto the search's scale by its difference from the plain best block,
                // with the type's trick still to use after it
                a[t] = Double.isNaN(alt) ? Double.POSITIVE_INFINITY
                        : alt - ov[best] + s[best] + (t == 0 || late[0] == null ? 0.0 : late[0][t]);
            }
            mix = MixedBlock.solve(m, a, w, 0);
            if (mix == null) {
                return best;
            }
            x = new double[nt];
            double sx = 0;
            for (int t = 0; t < nt; t++) {
                x[t] = w[t] * mix.attack()[t];
                sx += x[t];
            }
            double lam = Double.NEGATIVE_INFINITY;
            for (int j = 0; j < nc; j++) {
                double r = 0;
                for (int t = 0; t < nt; t++) {
                    r += x[t] * m[t][j];
                }
                lam = Math.max(lam, r);
            }
            // the plans whose bound can still raise the value, best bounded first
            final List<Integer> more = new ArrayList<>();
            if (sx > 1e-12) {
                for (int i : ord) {
                    if (more.size() >= ROLL_WAVE) {
                        break;
                    }
                    if (!tried.contains(i) && Double.isFinite(ub[i]) && ub[i] * sx > lam + 1e-9) {
                        more.add(i);
                    }
                }
            }
            if (more.isEmpty()) {
                break;
            }
            addBlockColumns(combat, kept, all, ov, s, exact, more, ws, best, cols, rows, late, matters, tried, opp);
        }
        TRICK_READ_PLANS_READ.addAndGet(cols.size());
        TRICK_READ_PLANS_PRUNED.addAndGet(n - tried.size());
        double sx = 0;
        for (double xt : x) {
            sx += xt;
        }
        for (int i = 0; i < n; i++) {
            score[i] = (float) Math.min(ub[i], Float.MAX_VALUE);
        }
        for (int j = 0; j < cols.size(); j++) {
            double r = 0;
            for (int t = 0; t < nt; t++) {
                r += (sx > 1e-12 ? x[t] / sx : w[t]) * rows.get(j)[t];
            }
            score[cols.get(j)] = (float) r;
        }
        final java.util.Random rnd = new java.util.Random(java.util.Objects.hash(agent.gameId(),
                me.getGame().getPhaseHandler().getTurn(), seatOf(me), 0x7EAD));
        final double u = rnd.nextDouble();
        double acc = 0;
        int picked = cols.size() - 1;
        for (int j = 0; j < cols.size(); j++) {
            acc += mix.y()[j];
            if (u < acc) {
                picked = j;
                break;
            }
        }
        int support = 0;
        for (double y : mix.y()) {
            support += y > 1e-9 ? 1 : 0;
        }
        if (support > 1) {
            TRICK_READ_MIXED.incrementAndGet();
        }
        final int pick = cols.get(picked);
        if (pick != best) {
            TRICK_READ_CHANGED.incrementAndGet();
        }
        readWhy(attackers, kept.get(best), "read", cols.size() + "/" + n + " plans read", -1, false);
        if (!TRICK_READ_LOG.isEmpty()) {
            final StringBuilder tys = new StringBuilder("none");
            final StringBuilder wsb = new StringBuilder();
            for (int t = 0; t < nt; t++) {
                wsb.append(t == 0 ? "" : ",").append(String.format(java.util.Locale.ROOT, "%.4f", w[t]));
                if (t > 0) {
                    tys.append('|').append(ws.get(t - 1).label);
                }
            }
            final StringBuilder ys = new StringBuilder();
            final StringBuilder rs = new StringBuilder();
            for (int j = 0; j < cols.size(); j++) {
                if (mix.y()[j] > 1e-9) {
                    ys.append(ys.length() == 0 ? "" : ",").append(cols.get(j)).append(':')
                            .append(String.format(java.util.Locale.ROOT, "%.4f", mix.y()[j]));
                }
                rs.append(j == 0 ? "" : " / ").append(cols.get(j)).append('=');
                for (int t = 0; t < nt; t++) {
                    rs.append(t == 0 ? "" : ",").append(String.format(java.util.Locale.ROOT, "%.4f", rows.get(j)[t]));
                }
            }
            final StringBuilder att = new StringBuilder();
            for (int t = 0; t < nt; t++) {
                att.append(t == 0 ? "" : ",").append(String.format(java.util.Locale.ROOT, "%.4f", mix.attack()[t]));
            }
            trickReadLog().line(String.format(java.util.Locale.ROOT,
                    "%d\t%d\t%d\t%d\t%s\t%s\t%.4f\t%d\t%d\t%s\t%s\t%s\t%s\t%s",
                    agent.gameId(), me.getGame().getPhaseHandler().getTurn(), seatOf(me),
                    opp.getCardsIn(ZoneType.Hand).size(), tys, wsb, alt, n, cols.size(), rs, ys, att,
                    plansText(kept.get(best)), plansText(kept.get(pick))));
        }
        return pick;
    }

    /**
     * The block read's columns for {@code plans} (blockRead): each rolled now if gated and not yet rolled, then its trick
     * game played in every world (one batch per world), each cell on the search's scale with the trick's after-combat
     * use taken where it is worse. A plan ruled out by its roll is tried and never a column.
     */
    private void addBlockColumns(Combat combat, List<List<Card[]>> kept, List<CombatOverlay> all, float[] ov, double[] s,
                                 boolean[] exact, List<Integer> plans, List<TrickWorld> ws, int best, List<Integer> cols,
                                 List<double[]> rows, double[][] late, boolean[] matters, java.util.Set<Integer> tried,
                                 Player opp) {
        final List<Integer> roll = new ArrayList<>();
        for (int i : plans) {
            tried.add(i);
            if (!exact[i]) {
                roll.add(i);
            }
        }
        if (!roll.isEmpty()) {
            rolledBatch(all, roll, ov);
            for (int i : roll) {
                exact[i] = true;
                final Float r = rollMemo.get(all.get(i).rollKey);
                if (r != null) {
                    s[i] = r;
                }
            }
        }
        final List<Integer> add = new ArrayList<>();
        for (int i : plans) {
            if (Double.isFinite(s[i])) {
                add.add(i);
            }
        }
        if (add.isEmpty()) {
            return;
        }
        final int nt = ws.size() + 1;
        final double[][] r = new double[add.size()][nt];
        for (int j = 0; j < add.size(); j++) {
            r[j][0] = s[add.get(j)];
        }
        final List<List<Card[]>> plansA = new ArrayList<>(add.size());
        final List<CombatOverlay> plainA = new ArrayList<>(add.size());
        final float[] plainVA = new float[add.size()];
        for (int j = 0; j < add.size(); j++) {
            plansA.add(kept.get(add.get(j)));
            plainA.add(all.get(add.get(j)));
            plainVA[j] = ov[add.get(j)];
        }
        for (int k = 0; k < ws.size(); k++) {
            final TrickWorld w = ws.get(k);
            final int t = k + 1;
            {
                final List<CellPick> picks = worldCells(k, w, plansA, plainA, plainVA, combat);
                final float[] c = new float[picks.size()];
                final List<CombatOverlay> cells = new ArrayList<>(picks.size());
                for (int j = 0; j < picks.size(); j++) {
                    c[j] = picks.get(j).value();
                    cells.add(picks.get(j).leaf());
                }
                final List<CombatOverlay> later = new ArrayList<>();
                final List<Integer> of = new ArrayList<>();
                for (int j = 0; j < cells.size(); j++) {
                    final int i = add.get(j);
                    double d = c[j] - ov[i];
                    if (d > 1e-6) {
                        TRICK_READ_BOUND_BROKEN.incrementAndGet();
                    }
                    d = Math.min(d, 0.0);
                    r[j][t] = s[i] + d;
                    for (CombatOverlay lb : laterUses(cells.get(j), w.entries, opp)) {
                        later.add(lb);
                        of.add(j);
                    }
                }
                final double[] bestLate = new double[cells.size()];
                if (!later.isEmpty()) {
                    final float[] lv = overlayValues(later);
                    for (int q = 0; q < lv.length; q++) {
                        final int j = of.get(q);
                        bestLate[j] = Math.min(bestLate[j], lv[q] - c[j]);
                    }
                }
                for (int j = 0; j < cells.size(); j++) {
                    r[j][t] = Math.min(r[j][t], r[j][t] + bestLate[j]);
                    if (add.get(j) == best) {
                        if (late[0] == null) {
                            late[0] = new double[nt];
                        }
                        late[0][t] = bestLate[j];
                    }
                }
            }
        }
        for (int j = 0; j < add.size(); j++) {
            for (int t = 1; t < nt && !matters[0]; t++) {
                matters[0] = Math.abs(r[j][t] - r[j][0]) > 1e-6;
            }
            cols.add(add.get(j));
            rows.add(r[j]);
        }
    }

    /**
     * Pilot setting attackread (default on, Pilot.SETTINGS; "" off): *** READ THE DEFENDER'S HIDDEN TRICKS WHEN WE ATTACK ({@link #attackRead}). ***
     * "on" for every seat this solver plays, "0" or "1" for that seat of the game only (a paired self-play arm).
     * ATTACK_READ_TYPES caps the tricks weighed (the likeliest after merging), -Daz.trace=attackreadlog writes one line
     * per read (flushed).
     */
    static final String ATTACK_READ = Pilot.setting("attackread");
    static final int ATTACK_READ_TYPES = 6;
    static final String ATTACK_READ_LOG = AzFlags.tracePath("attackreadlog");
    /** -Daz.trace=attackreadcells: per option read and trick, their best response there (blocks, sets, what died, life). */
    static final String ATTACK_READ_CELLS = AzFlags.tracePath("attackreadcells");
    private static volatile AppendLog attackReadCells;
    static final java.util.concurrent.atomic.AtomicLong ATTACK_READ_FIRED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong ATTACK_READ_OPTIONS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong ATTACK_READ_CUT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong ATTACK_READ_BOUND_BROKEN = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong ATTACK_READ_LATER = new java.util.concurrent.atomic.AtomicLong();
    private static volatile AppendLog attackReadLog;

    private boolean readsAttack() {
        if (ATTACK_READ.isEmpty() || dry || inverted || agent == null) {
            return false;
        }
        return "on".equals(ATTACK_READ) || String.valueOf(seatOf(me)).equals(ATTACK_READ);
    }

    static String attackReadReport() {
        return String.format("ATTACK READ: %,d option tables with hidden tricks to read, %,d options read, %,d reads stopped "
                        + "at the bar before their last world, %,d world cells above their trickless cell (the bound's "
                        + "audit; not taken), %,d after-combat uses of a held trick valued%n",
                ATTACK_READ_FIRED.get(), ATTACK_READ_OPTIONS.get(), ATTACK_READ_CUT.get(),
                ATTACK_READ_BOUND_BROKEN.get(), ATTACK_READ_LATER.get())
                + String.format("READ WORLDS: %,d sets of theirs added to the search's trick games%s%n", WORLD_COLS.get(),
                WORLD_AUDIT ? String.format("; worldaudit: %,d cells against a replay, %,d differ; %,d visible cells, %,d"
                        + " differ from the search's", WORLD_AUDIT_CELLS.get(), WORLD_AUDIT_DIFF.get(),
                        WORLD_AUDIT_VISIBLE.get(), WORLD_AUDIT_VISIBLE_DIFF.get()) : "");
    }

    private static AppendLog attackReadLog() {
        AppendLog l = attackReadLog;
        if (l == null) {
            synchronized (CombatSolver.class) {
                if (attackReadLog == null) {
                    try {
                        attackReadLog = AppendLog.at(java.nio.file.Paths.get(ATTACK_READ_LOG))
                                .header("game\tturn\tseat\thand\ttricks\tchances\tattack\ttrickless\tread\tworlds\n")
                                .headerIntoEmpty(false).createParent()
                                .onFail(e -> Failures.fail("CombatSolver.attackReadLog", e)).open();
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                }
                l = attackReadLog;
            }
        }
        return l;
    }

    /**
     * What one hidden trick does to this combat, independent of the card that does it: each catalogue entry's kind,
     * amounts, keywords, costs and payoff, and for each of its targeting links the creatures of {@code fight} it can
     * aim at. Two cards with the same signature play the same trick game in every option of this declaration.
     */
    private String trickSignature(List<CombatTricks.Entry> es, Player opp, List<Card> fight,
                                  java.util.function.Predicate<Card> tapped) {
        final List<String> parts = new ArrayList<>();
        for (CombatTricks.Entry e : es) {
            final StringBuilder b = new StringBuilder();
            b.append(e.kind()).append(',').append(e.p()).append(',').append(e.t()).append(',')
                    .append(java.util.Arrays.toString(e.cost())).append(',').append(e.max()).append(',').append(e.self())
                    .append(',').append(e.attach()).append(',').append(e.kws()).append(',').append(e.x()).append(',')
                    .append(e.tapsHost()).append(',').append(e.sacsHost()).append(',').append(e.payoff().isEmpty())
                    .append(',').append(e.mode() == null ? "" : e.mode().getDescription()).append(',')
                    .append(e.etb() != null);
            for (forge.game.spellability.SpellAbility link = e.sa(); link != null; link = link.getSubAbility()) {
                if (!link.usesTargeting()) {
                    continue;
                }
                b.append('|');
                for (Card c : fight) {
                    b.append(CombatTricks.canTargetInCombat(link, c, opp, tapped.test(c)) ? '1' : '0');
                }
            }
            parts.add(b.toString());
        }
        java.util.Collections.sort(parts);
        return String.join(";", parts);
    }

    /**
     * One hidden trick of a read (the attack read, the block read): the catalogue entries of the cards that are this
     * trick on the fight, the chance their hand holds one of them, and its label. Its world is columns of the search's
     * own trick games ({@link TrickGame}, {@link #worldCols}).
     */
    private static final class TrickWorld {
        final List<CombatTricks.Entry> entries;
        final double q;
        final String label;

        TrickWorld(List<CombatTricks.Entry> entries, double q, String label) {
            this.entries = entries;
            this.q = q;
            this.label = label;
        }
    }


    /**
     * A read's worlds: per hidden trick {@code opp}'s open mana pays now (CombatTricks.hiddenCandidates) and that can
     * touch {@code fight} (touchesInCombat, each creature tapped as {@code tapped} says), cards with the same trick on it
     * merged (trickSignature) with their chances combined as 1 - prod(1 - q), the likeliest {@code max} kept, most likely
     * first.
     */
    private List<TrickWorld> buildWorlds(Player opp, List<Card> fight, java.util.function.Predicate<Card> tapped, int max) {
        final Game g = me.getGame();
        final int hand = opp.getCardsIn(ZoneType.Hand).size();
        final int unseenN = opp.getZone(ZoneType.Library).size() + hand;
        final Map<String, Double> unseen = OppEstimate.unseenExpected(g, opp, agent.pool(seatOf(me)));
        final Map<String, List<CombatTricks.Entry>> byName = new java.util.TreeMap<>();
        final Map<String, Double> q = new HashMap<>();
        for (CombatTricks.Hidden h : afterBlocks(() -> CombatTricks.hiddenCandidates(opp, unseen))) {
            byName.computeIfAbsent(h.name(), k -> new ArrayList<>()).add(h.entry());
            q.put(h.name(), CombatTricks.readChance(h.expected(), hand, unseenN));
        }
        // on our attack a creature of ours is a TAPPED target once it attacks (unless vigilant): Swift Reckoning's
        // "target tapped creature" reaches the attacker, as the trick game's own aiming takes it (canTargetInCombat)
        byName.values().removeIf(es -> es.stream().noneMatch(e -> touchesInCombat(e, opp, fight, tapped)));
        final Map<String, List<String>> bySig = new java.util.TreeMap<>();
        for (Map.Entry<String, List<CombatTricks.Entry>> e : byName.entrySet()) {
            if (q.get(e.getKey()) > 1e-6) {
                bySig.computeIfAbsent(trickSignature(e.getValue(), opp, fight, tapped), k -> new ArrayList<>())
                        .add(e.getKey());
            }
        }
        final List<TrickWorld> ws = new ArrayList<>();
        for (List<String> grp : bySig.values()) {
            double none = 1;
            for (String n : grp) {
                none *= 1 - q.get(n);
            }
            ws.add(new TrickWorld(byName.get(grp.get(0)), 1 - none, String.join("/", grp)));
        }
        ws.sort((x, y) -> Double.compare(y.q, x.q) != 0 ? Double.compare(y.q, x.q) : x.label.compareTo(y.label));
        return new ArrayList<>(ws.subList(0, Math.min(max, ws.size())));
    }

    /**
     * *** READING THEIR HAND WHEN WE ATTACK: ONE READ, INSIDE THE SEARCH. *** We declare first and hide nothing by it;
     * they answer with the hand they hold, so an attack option is worth its expectation over their hand. Per hidden
     * trick (hiddenSpec) the option's responses are played with that trick in their catalogue: the
     * search's own trick games, each world its columns ({@link #worldCells}), valued by the search's own values, their answer the one worst for us, as for any trick
     * they show. A trick they hold is one they would cast if it paid, so holding it hides nothing from the game.
     *
     * <p>*** ONE SCALE: THE SEARCH'S. *** A response's value in a trick's world is the search's value of it (rolled where
     * the search rolled it) plus what the trick changes there: the world's trick game against the trickless one, both
     * overlay values. A trick only adds to what they can do, so that change is never above zero (one above is counted,
     * ATTACK_READ_BOUND_BROKEN, and not taken), and no world is worth more than the option's trickless value. Our seat
     * reads their hand as a count, so holding a trick moves no value; casting one leaves their hand a card short.
     *
     * <p>*** A HAND'S VALUE IS ITS WORST TRICK'S FOR US. *** Their hand holds trick k with the calibrated chance q_k
     * (CombatTricks.readChance), independently, and answers with its best trick or none: the option is worth the
     * expectation over hands of the least of its worlds' values and the trickless one (handValue).
     *
     * <p>*** THE SEARCH'S BOUND IS THE READ'S. *** That expectation never exceeds the trickless value {@code m}, so every
     * cut the pruning makes on trickless values is exact for the read, and only an option whose trickless value beats
     * the bar is read. A read stops once its value, every unread world taken at {@code m}, falls to the bar, and returns
     * that bound. A response that is a defender token activation (DefenderTokens) keeps its search value in every world.
     *
     * <p>*** A LASTING TRICK IS NOT THE ATTACK'S EXPOSURE. *** A kill or bounce they hold can be cast after combat
     * whatever we do, so in each world the two responses worst for us also offer that use (laterUses), and the response
     * is worth the worse of the two: what is left between options is what combat adds.
     *
     * @param m   the option's trickless value, as the search computed it
     * @param bar the value the option must beat to matter; NEGATIVE_INFINITY for none
     */
    private float attackReadValue(int oi, float m, float bar, List<CombatOverlay> outs, List<int[]> span,
                                  List<List<Card>> legal, Combat combat, Player opp) {
        if (!readsAttack() || legal.size() < 2 || Float.isInfinite(m) || Float.isNaN(m) || m <= bar
                || opp.getCardsIn(ZoneType.Hand).isEmpty()) {
            return m;
        }
        final List<TrickWorld> ws = hiddenSpec == null ? List.of() : hiddenSpec;
        if (ws.isEmpty()) {
            return m;
        }
        final List<Card> atk = legal.get(oi);
        final int[] sp = span.get(oi);
        resolveSpans(outs, List.of(sp));
        final List<CombatOverlay> resp = new ArrayList<>(outs.subList(sp[0], sp[0] + sp[1]));
        final float[] ov = overlayValues(resp);
        final float[] s = new float[resp.size()];          // the search's value of each response; NaN = ruled out
        final List<Integer> at = new ArrayList<>();        // the responses a world plays again
        for (int r = 0; r < s.length; r++) {
            s[r] = ov[r];
            final CombatOverlay o = resp.get(r);
            if (gated(o)) {
                final Float rv = rollMemo.get(o.rollKey);
                if (rv != null) {
                    s[r] = Float.isInfinite(rv) ? Float.NaN : rv;
                }
            }
            if (o.defAct == null && !Float.isNaN(s[r])) {
                at.add(r);
            }
        }
        ATTACK_READ_OPTIONS.incrementAndGet();
        final double[] q = new double[ws.size()];
        final double[] vk = new double[ws.size()];
        for (int k = 0; k < ws.size(); k++) {
            q[k] = ws.get(k).q;
            vk[k] = m;                                     // unread: at most the trickless value
        }
        final int[] read = {0};
        try {
            declaredForRead(atk, combat, opp, () -> {
                for (int k = 0; k < ws.size(); k++) {
                    final TrickWorld w = ws.get(k);
                    vk[k] = worldValue(k, w, atk, resp, at, ov, s, m, combat, opp);
                    read[0]++;
                    if (k + 1 < ws.size() && handValue(vk, q, m) <= bar) {
                        ATTACK_READ_CUT.incrementAndGet();
                        break;
                    }
                }
                return null;
            });
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.attackReadValue", e);
            return m;
        }
        final float v = (float) handValue(vk, q, m);
        if (!ATTACK_READ_LOG.isEmpty()) {
            final StringBuilder ls = new StringBuilder();
            final StringBuilder qs = new StringBuilder();
            final StringBuilder vs = new StringBuilder();
            for (int k = 0; k < ws.size(); k++) {
                ls.append(k == 0 ? "" : "|").append(ws.get(k).label);
                qs.append(k == 0 ? "" : ",").append(String.format(java.util.Locale.ROOT, "%.4f", q[k]));
                vs.append(k == 0 ? "" : ",").append(k < read[0] ? String.format(java.util.Locale.ROOT, "%.4f", vk[k]) : "-");
            }
            attackReadLog().line(String.format(java.util.Locale.ROOT, "%d\t%d\t%d\t%d\t%s\t%s\t%s\t%.4f\t%.4f\t%s",
                    agent.gameId(), me.getGame().getPhaseHandler().getTurn(), seatOf(me),
                    opp.getCardsIn(ZoneType.Hand).size(), ls, qs, attackText(atk), m, v, vs));
        }
        return v;
    }

    /**
     * {@code body} with the option {@code atk} declared, as the read plays its worlds on it; the combat and the
     * option state the declaration sets (its pays, sacrifices, X, trigger targets, unblockables) put back after, since
     * the search that calls the read goes on with its other options.
     */
    private <T> T declaredForRead(List<Card> atk, Combat combat, Player opp, java.util.function.Supplier<T> body) {
        final Set<Card> pays0 = currentPays;
        final Map<Integer, Integer> sac0 = currentSac;
        final Map<Integer, Integer> x0 = currentX;
        final Map<Card, GameEntity> trig0 = currentTrig;
        final TrigState trigState0 = currentTrigState;
        final Set<Integer> unblockable0 = UNBLOCKABLE.get();
        boolean lure = false;
        try {
            declareOption(combat, atk, opp);
            combatChanged();
            LureMemo.begin();
            lure = true;
            return body.get();
        } finally {
            if (lure) {
                LureMemo.end();
            }
            for (Card a : atk) {
                combat.removeFromCombat(a);
            }
            currentPays = pays0;
            currentSac = sac0;
            currentX = x0;
            currentTrig = trig0;
            currentTrigState = trigState0;
            attackPumpMemo.clear();
            UNBLOCKABLE.set(unblockable0);
            combatChanged();
        }
    }

    /**
     * *** ONE TRICK GAME PER PLAN; A READ'S WORLD IS COLUMNS OF IT. *** The search's trick game of a plan
     * ({@link #buildTricks0}) is kept for the declaration with its context and its leaves' values. A hidden trick's world
     * adds to it only their sets that cast that trick ({@link #worldCols}): their leaves against each set of ours, the
     * hold answers and the first-strike nodes; the world's value is the same game solved with their answers among the
     * visible sets and the world's ({@link #worldCell}, through resolveAt's own {@link #pickCell}). Nothing the search
     * played is played again, and a trick that can touch nothing in the plan's fight adds nothing.
     */
    private static final class TrickGame {
        final String key;
        final List<Card[]> plan;
        final CombatOverlay base;
        CombatOverlay base0;
        Player opp;
        Set<Integer> tappedByAttack = Set.of();
        boolean fsAllowed;
        /** Both sides' aimed templates, ours then theirs; null when no catalogue was aimed. */
        List<List<CombatTricks.Tpl>> tp;
        List<CombatTricks.Source> srcMe;
        List<CombatTricks.Source> srcOpp;
        List<CombatTricks.Sel> ours;
        List<CombatTricks.Sel> oursAll;
        List<CombatTricks.Sel> theirs;
        /** The visible game; for a plan with no sets on either side, its one cell, made on demand (ensureVisible). */
        Pending p;
        List<CombatOverlay> leaves;
        Map<String, Integer> byKey;
        /** The values of {@code leaves[0, vals.length)}. */
        float[] vals;
        /** The visible sets' results with our side doing nothing (their collapse's keys). */
        Set<String> theirKeys;
        /** Their visible templates' counts, as the game's set enumeration read them. */
        List<int[]> countsOpp;
        /** Per visible cell, its first-strike node's context (fsNode); null outside a game with nodes. */
        NodeCtx[][] nodes;
        final Map<Integer, WorldCols> worlds = new HashMap<>();

        TrickGame(String key, List<Card[]> plan, CombatOverlay base) {
            this.key = key;
            this.plan = plan;
            this.base = base;
            this.base0 = base;
        }
    }

    /**
     * One world's columns of a {@link TrickGame}: their sets casting its trick, with each cell's leaf or node, hold
     * answers; and {@code fsVis}, the visible columns' first-strike nodes with the trick among what they may cast
     * between the steps (null where a visible cell has no node).
     */
    private record WorldCols(List<CombatTricks.Sel> sets, int[][] at, Fs[][] fs, int[][] hold,
                             List<List<CombatTricks.Sel>> holdSets, int[][] laterHold, Fs[][] fsVis, int[][] visAt) {
        static final WorldCols NONE = new WorldCols(List.of(), null, null, null, null, null, null, null);
        /** visAt's "no override": the visible cell keeps its own leaf or node. */
        static final int KEEP = Integer.MIN_VALUE;
    }

    /** A solved cell of a plan's game: its value, the leaf it is taken at, and the sets that leaf plays. */
    private record CellPick(float value, CombatOverlay leaf, CombatTricks.Sel ours, CombatTricks.Sel theirs) {}

    /** Our answers to one of their sets acting first (the hold row): each answer's leaf, and the sets. */
    private record HoldRow(int[] idx, List<CombatTricks.Sel> sets) {}

    /**
     * This declaration's trick games by key ({@link #buildTricks0}); not final: cleared and put back with the trick memo,
     * so a game played with another catalogue (the bluffer's types) never stands for the search's.
     */
    private Map<String, TrickGame> games = new HashMap<>();

    /**
     * The trick game's key of {@code plan} with this combat's attackers: the attackers, the paid attack triggers, the
     * defender's activation, the blocks. Null with no attackers (no combat, no game).
     */
    private String trickKey(Combat combat, List<Card[]> plan) {
        final List<Card> atk = attackersNow(combat);
        if (atk.isEmpty()) {
            return null;
        }
        final StringBuilder kb = new StringBuilder();
        atk.stream().mapToInt(Card::getId).sorted().forEach(id -> kb.append(id).append(','));
        final Set<Card> paysNow = triggerPaysNow();
        if (!paysNow.isEmpty()) {
            kb.append("$p");
            paysNow.stream().mapToInt(Card::getId).sorted().forEach(id -> kb.append(id).append(','));
        }
        if (actKey != null) {
            kb.append("$d").append(actKey);                // the defender's activation: less of their mana, a tapped host
        }
        kb.append('|');
        plan.stream().map(pr -> pr[0].getId() + ">" + pr[1].getId()).sorted().forEach(s -> kb.append(s).append(','));
        return kb.toString();
    }

    /**
     * The kept trick game of {@code plan} with this combat's attackers; played now (and its outcome resolved) when the
     * search has not played it this declaration. Null with no attackers.
     */
    private TrickGame gameFor(Combat combat, List<Card[]> plan) {
        final String key = trickKey(combat, plan);
        if (key == null) {
            return null;
        }
        TrickGame g = games.get(key);
        if (g == null) {
            final List<CombatOverlay> one = new ArrayList<>(List.of(outcomeOfT(combat, plan)));
            resolvePending(one);
            g = games.get(key);
            if (g == null) {
                Failures.fail("CombatSolver.gameFor", "no trick game kept for " + key);
            }
        }
        return g;
    }

    /** A game with no sets on either side: its one cell, the plan's outcome, as the visible game. */
    private void ensureVisible(TrickGame g) {
        if (g.p != null) {
            return;
        }
        final List<CombatTricks.Sel> nothing = List.of(new CombatTricks.Sel());
        if (g.ours == null) {
            g.ours = nothing;
            g.oursAll = nothing;
        }
        if (g.theirs == null) {
            g.theirs = nothing;
        }
        g.leaves = new ArrayList<>();
        g.byKey = new HashMap<>();
        leafIndex(g.leaves, g.byKey, g.base0);
        if (g.theirKeys == null) {
            g.theirKeys = new HashSet<>(Set.of(resultKey(g.base0)));   // their doing nothing is all they had
        }
        // as buildTricks0 would lay it: one cell, its no-trick leaf the board, no set of ours charged
        g.p = new Pending(g.key, g.ours, g.theirs, g.leaves, new int[][]{{0}}, null, null, null, new int[]{-1}, null, 0);
    }

    /** World {@code k}'s columns of {@code g} ({@link #worldCols0}), made once per game. */
    private WorldCols worldCols(TrickGame g, int k, TrickWorld w, Combat combat) {
        ensureVisible(g);
        final WorldCols have = g.worlds.get(k);
        if (have != null) {
            return have;
        }
        final WorldCols c = committed != null || g.opp == null ? WorldCols.NONE
                : afterBlocks(() -> worldCols0(g, w, combat));
        g.worlds.put(k, c);
        return c;
    }

    /**
     * Their sets that cast {@code w}'s trick in {@code g}'s game, aimed as the game aims its templates (the plan's
     * blocks assigned, an attacker this combat taps a tapped target, its target tax settled), paid from the sources the
     * game left them, one hidden trick per set (a hand holds one); a set whose result with our side doing nothing a
     * visible set already gives is dropped, the cheapest kept per new result. Each new set's cells against every set of
     * ours are the game's own leaves or first-strike nodes, and its hold row our answers to it.
     */
    private WorldCols worldCols0(TrickGame g, TrickWorld w, Combat combat) {
        final Player opp = g.opp;
        final List<Card> parts = participants(combat, g.plan);
        final List<Card> atk = attackersNow(combat);
        // the attackers this combat taps, as buildTricks0 reads them: a game that stopped before aiming never recorded them
        final Set<Integer> tapped = new HashSet<>();
        for (Card a : atk) {
            if (!a.hasKeyword(Keyword.VIGILANCE)) {
                tapped.add(a.getId());
            }
        }
        final Set<Integer> blockingIds = new HashSet<>();
        for (Card[] pr : g.plan) {
            blockingIds.add(pr[1].getId());
        }
        final List<CombatTricks.Tpl> tpW = new ArrayList<>();
        withBlocks(combat, g.plan, () -> tpW.addAll(CombatTricks.aim(w.entries, opp, parts, (sa, c) ->
                trickTargetMemo.computeIfAbsent(sa, x -> new HashMap<>()).computeIfAbsent(c.getId() + ":"
                        + (atk.contains(c) ? "A" : "") + (blockingIds.contains(c.getId()) ? "B" : ""),
                        kk -> CombatTricks.canTargetInCombat(sa, c, opp, tapped.contains(c.getId()))))));
        for (CombatTricks.Tpl t : tpW) {
            if (t.target != null) {
                t.settleTax(tapped.contains(t.target.getId()));
            }
        }
        tpW.removeIf(x -> x.tapCard() != null && tapped.contains(x.tapCard().getId()));
        if (tpW.isEmpty()) {
            return WorldCols.NONE;
        }
        if (CombatTricks.SAC_IN_COMBAT) {
            setCombatCtx(combat, g.plan, g.base);
        }
        try {
            if (g.srcOpp == null) {
                g.srcOpp = withoutTax(opp, sourcesOf(opp, tapped), combat, g.plan);
            }
            // our sources matter only to our sets, and a game left without ours aimed has none
            final List<CombatTricks.Source> srcMe = g.srcMe == null ? List.of() : g.srcMe;
            final List<CombatTricks.Tpl> joint = new ArrayList<>(g.tp == null ? List.of() : g.tp.get(1));
            joint.addAll(tpW);
            final Set<CombatTricks.Tpl> mine = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
            mine.addAll(tpW);
            // counts are read template by template: the game's own for its templates, the trick's added
            final List<int[]> jointCounts = new ArrayList<>(g.countsOpp != null ? g.countsOpp
                    : candidateCounts(combat, g.plan, g.base, g.tp == null ? List.of() : g.tp.get(1), g.srcOpp, me));
            jointCounts.addAll(candidateCounts(combat, g.plan, g.base, tpW, g.srcOpp, me));
            final List<CombatTricks.Sel> sets = CombatTricks.combos(joint, jointCounts, g.srcOpp, TRICKS_THEIRS_CAP,
                    s -> s.tpls.stream().anyMatch(mine::contains));
            sets.remove(0);
            final List<List<CombatTricks.Tpl>> tpBoth = new ArrayList<>();
            tpBoth.add(g.tp == null ? new ArrayList<>() : g.tp.get(0));
            tpBoth.add(joint);
            // *** A HELD TRICK IS CAST AT A FIRST-STRIKE NODE TOO. *** A visible cell's node lets each side play again
            // after first-strike damage from its templates: in this world theirs include the trick, so every visible
            // cell of a game with nodes is played again at its node -- a cell with no node of its own (neither side had
            // a second set there) gets one when the trick is their second
            Fs[][] fsVis = null;
            int[][] visAt = null;
            final List<CombatTricks.Sel> theirsPlus = new ArrayList<>(g.theirs);
            theirsPlus.addAll(sets);
            if (g.nodes != null) {
                fsVis = new Fs[g.ours.size()][g.theirs.size()];
                for (int i = 0; i < g.ours.size(); i++) {
                    for (int j = 0; j < g.theirs.size(); j++) {
                        final NodeCtx nc = g.nodes[i][j];
                        if (nc == null) {
                            continue;                      // no step modelled there: no node in any world
                        }
                        final boolean[] failed = {false};
                        fsVis[i][j] = fsExtend(combat, g.plan, nc, tpW, mine, g.srcOpp, g.leaves, g.byKey, failed);
                        if (failed[0]) {
                            if (visAt == null) {
                                visAt = new int[g.ours.size()][g.theirs.size()];
                                for (int[] row : visAt) {
                                    java.util.Arrays.fill(row, WorldCols.KEEP);
                                }
                            }
                            visAt[i][j] = leafIndex(g.leaves, g.byKey, gridLeaf(combat, g.plan, g.ours.get(i),
                                    g.theirs.get(j)));
                        }
                    }
                }
            } else if (g.fsAllowed && !sets.isEmpty() && fsPossible(combat, g.plan, g.ours, theirsPlus)) {
                // a game that never had nodes: with the trick, its visible cells get theirs, built here once
                fsVis = new Fs[g.ours.size()][g.theirs.size()];
                for (int i = 0; i < g.ours.size(); i++) {
                    for (int j = 0; j < g.theirs.size(); j++) {
                        fsVis[i][j] = fsNode(combat, g.plan, g.ours.get(i), g.theirs.get(j), tpBoth, srcMe, g.srcOpp,
                                opp, g.leaves, g.byKey);
                    }
                }
            }
            if (sets.isEmpty()) {
                return fsVis == null && visAt == null ? WorldCols.NONE : new WorldCols(List.of(),
                        new int[g.ours.size()][0], null, null, null, null, fsVis, visAt);
            }
            // *** A COLUMN'S KEY LEAF IS ITS ROW-0 CELL. *** Each set's result is read off its leaf against our casting
            // nothing -- row 0 of the grid when our side's first set is the empty one -- so the kept set's leaf is that
            // cell, handed on rather than built again; its divisions wait for leafIndex (gridLeaf), so a dropped set's
            // are never composed.
            final CombatTricks.Sel row0 = g.ours.get(0);
            final boolean keyIsCell = row0.tpls.isEmpty();
            final CombatTricks.Sel none = keyIsCell ? row0 : new CombatTricks.Sel();
            final Map<String, CombatTricks.Sel> best = new LinkedHashMap<>();
            final Map<String, CombatOverlay> bestLeaf = new HashMap<>();
            for (CombatTricks.Sel s : sets) {
                final CombatOverlay kl = gridLeaf(combat, g.plan, none, s);
                final String rk = resultKey(kl);
                if (g.theirKeys.contains(rk)) {
                    continue;                              // a visible set already leaves this: holding adds nothing
                }
                final CombatTricks.Sel b = best.get(rk);
                if (b == null || s.cardsSpent() < b.cardsSpent()
                        || (s.cardsSpent() == b.cardsSpent() && s.manaSpent() < b.manaSpent())) {
                    best.put(rk, s);
                    bestLeaf.put(rk, kl);
                }
            }
            if (best.isEmpty()) {
                return fsVis == null && visAt == null ? WorldCols.NONE : new WorldCols(List.of(),
                        new int[g.ours.size()][0], null, null, null, null, fsVis, visAt);
            }
            final List<CombatTricks.Sel> cols = new ArrayList<>(best.values());
            final List<CombatOverlay> colLeaf = new ArrayList<>(bestLeaf.size());
            final List<String> colKey = new ArrayList<>(best.keySet());
            for (String rk : best.keySet()) {
                colLeaf.add(keyIsCell ? bestLeaf.get(rk) : null);
            }
            final List<CombatTricks.Sel> allTheirs = new ArrayList<>(g.theirs);
            allTheirs.addAll(cols);
            final boolean fsW = g.fsAllowed && fsPossible(combat, g.plan, g.ours, allTheirs);
            final int no = g.ours.size();
            final int n = cols.size();
            final int[][] at = new int[no][n];
            final Fs[][] fs = fsW ? new Fs[no][n] : null;
            for (int i = 0; i < no; i++) {
                for (int jj = 0; jj < n; jj++) {
                    if (fsW) {
                        final Fs f = fsNode(combat, g.plan, g.ours.get(i), cols.get(jj), tpBoth, srcMe, g.srcOpp, opp,
                                g.leaves, g.byKey);
                        if (f != null) {
                            fs[i][jj] = f;
                            at[i][jj] = -1;
                            continue;
                        }
                    }
                    final CombatOverlay cell = i == 0 && colLeaf.get(jj) != null ? colLeaf.get(jj)
                            : gridLeaf(combat, g.plan, g.ours.get(i), cols.get(jj));
                    at[i][jj] = leafIndex(g.leaves, g.byKey, cell);
                }
            }
            int[][] hold = null;
            List<List<CombatTricks.Sel>> holdSets = null;
            if (g.oursAll.size() > 1) {
                hold = new int[n][];
                holdSets = new ArrayList<>(java.util.Collections.nCopies(n, (List<CombatTricks.Sel>) null));
                respondOrder = true;
                try {
                    for (int jj = 0; jj < n; jj++) {
                        final HoldRow h = holdRow(combat, g.plan, g.oursAll, cols.get(jj), g.leaves, g.byKey, colKey.get(jj));
                        if (h != null) {
                            hold[jj] = h.idx();
                            holdSets.set(jj, h.sets());
                            CombatTricks.HOLD_ROWS.incrementAndGet();
                        }
                    }
                } finally {
                    respondOrder = false;
                }
            }
            int[][] laterHold = null;
            if (hold != null && g.p.later() != null && g.p.noneAt() >= 0) {
                final CombatOverlay noneLeaf = g.leaves.get(g.p.noneAt());
                laterHold = new int[n][];
                for (int jj = 0; jj < n; jj++) {
                    if (hold[jj] == null) {
                        continue;
                    }
                    laterHold[jj] = new int[hold[jj].length];
                    for (int r = 0; r < hold[jj].length; r++) {
                        final CombatOverlay lb = laterBoard(noneLeaf, holdSets.get(jj).get(r));
                        laterHold[jj][r] = lb == null ? -1 : leafIndex(g.leaves, g.byKey, lb);
                    }
                }
            }
            WORLD_COLS.addAndGet(n);
            return new WorldCols(cols, at, fs, hold, holdSets, laterHold, fsVis, visAt);
        } finally {
            if (CombatTricks.SAC_IN_COMBAT) {
                CombatTricks.COMBAT_CTX.remove();
            }
        }
    }

    /** Value every leaf of {@code gs} not valued yet, in one batch. */
    private void valueGames(List<TrickGame> gs) {
        final Set<TrickGame> seen = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        final List<TrickGame> todo = new ArrayList<>();
        final List<CombatOverlay> batch = new ArrayList<>();
        for (TrickGame g : gs) {
            if (g == null || !seen.add(g)) {
                continue;
            }
            final int from = g.vals == null ? 0 : g.vals.length;
            if (from < g.leaves.size()) {
                todo.add(g);
                batch.addAll(g.leaves.subList(from, g.leaves.size()));
            }
        }
        if (batch.isEmpty()) {
            return;
        }
        final float[] v = overlayValues(batch);
        int at = 0;
        for (TrickGame g : todo) {
            final int from = g.vals == null ? 0 : g.vals.length;
            final float[] nv = g.vals == null ? new float[g.leaves.size()] : java.util.Arrays.copyOf(g.vals, g.leaves.size());
            System.arraycopy(v, at, nv, from, g.leaves.size() - from);
            at += g.leaves.size() - from;
            g.vals = nv;
        }
    }

    /** {@code p} with {@code c}'s columns after its own: the game a hand holding that world's trick plays. */
    private static Pending worldView(Pending p, WorldCols c) {
        final int nv = p.theirs().size();
        final int nw = c.sets().size();
        final int no = p.ours().size();
        final List<CombatTricks.Sel> theirs = new ArrayList<>(p.theirs());
        theirs.addAll(c.sets());
        final int[][] at = new int[no][nv + nw];
        Fs[][] fs = p.fs() != null || c.fs() != null || c.fsVis() != null ? new Fs[no][nv + nw] : null;
        for (int i = 0; i < no; i++) {
            System.arraycopy(p.at()[i], 0, at[i], 0, nv);
            System.arraycopy(c.at()[i], 0, at[i], nv, nw);
            if (fs != null) {
                for (int j = 0; j < nv; j++) {
                    if (c.visAt() != null && c.visAt()[i][j] != WorldCols.KEEP) {
                        at[i][j] = c.visAt()[i][j];        // the world's node cannot be modelled: the one-step leaf
                        fs[i][j] = null;
                        continue;
                    }
                    // the world's node where it extended or built one, else the visible game's own
                    final Fs w = c.fsVis() == null ? null : c.fsVis()[i][j];
                    fs[i][j] = w != null ? w : p.fs() == null ? null : p.fs()[i][j];
                }
                if (c.fs() != null) {
                    System.arraycopy(c.fs()[i], 0, fs[i], nv, nw);
                }
            }
        }
        int[][] hold = null;
        List<List<CombatTricks.Sel>> holdSets = null;
        if (p.hold() != null || c.hold() != null) {
            hold = new int[nv + nw][];
            holdSets = new ArrayList<>(java.util.Collections.nCopies(nv + nw, (List<CombatTricks.Sel>) null));
            for (int j = 0; j < nv; j++) {
                hold[j] = p.hold() == null ? null : p.hold()[j];
                holdSets.set(j, p.holdSets() == null ? null : p.holdSets().get(j));
            }
            for (int j = 0; j < nw; j++) {
                hold[nv + j] = c.hold() == null ? null : c.hold()[j];
                holdSets.set(nv + j, c.holdSets() == null ? null : c.holdSets().get(j));
            }
        }
        int[][] laterHold = null;
        if (p.laterHold() != null || c.laterHold() != null) {
            laterHold = new int[nv + nw][];
            for (int j = 0; j < nv; j++) {
                laterHold[j] = p.laterHold() == null ? null : p.laterHold()[j];
            }
            for (int j = 0; j < nw; j++) {
                laterHold[nv + j] = c.laterHold() == null ? null : c.laterHold()[j];
            }
        }
        return new Pending(p.key(), p.ours(), theirs, p.leaves(), at, fs, hold, holdSets, p.later(), laterHold,
                p.noneAt());
    }

    /** {@code g}'s game with world columns {@code c}, solved as resolveAt solves a game: its value and leaf. */
    private CellPick worldCell(TrickGame g, WorldCols c) {
        final Pending p = c.sets().isEmpty() && c.fsVis() == null && c.visAt() == null ? g.p : worldView(g.p, c);
        final int nt = p.theirs().size();
        final int[] holdLeaf = new int[nt];
        final int[] holdPick = new int[nt];
        final int[] pk = pickCell(p, g.vals, null, 0, holdLeaf, holdPick, false);
        final int bi = pk[0];
        final int bj = pk[1];
        final boolean held = bi == 0 && holdLeaf[bj] >= 0;
        final int leaf = held ? holdLeaf[bj] : p.fs() != null && p.fs()[bi][bj] != null
                ? fsBest(p.fs()[bi][bj], g.vals, null, 0).leaf() : p.at()[bi][bj];
        return new CellPick(g.vals[leaf], g.leaves.get(leaf), p.ours().get(bi), p.theirs().get(bj));
    }

    /**
     * World {@code k}'s cell of each of {@code plans} (this combat's attackers declared): the plan's kept game with the
     * world's columns, solved; a null plan (no combat) is its own trickless cell, {@code plain} valued {@code plainV}.
     * With -Daz.audit=worldaudit each cell is also played from scratch with the trick in their catalogue, beside the
     * search, and the two compared.
     */
    private List<CellPick> worldCells(int k, TrickWorld w, List<List<Card[]>> plans, List<CombatOverlay> plain,
                                      float[] plainV, Combat combat) {
        final List<TrickGame> gs = new ArrayList<>(plans.size());
        final List<WorldCols> cs = new ArrayList<>(plans.size());
        for (List<Card[]> pl : plans) {
            final TrickGame g = pl == null ? null : gameFor(combat, pl);
            gs.add(g);
            cs.add(g == null ? null : worldCols(g, k, w, combat));
        }
        valueGames(gs);
        final List<CellPick> out = new ArrayList<>(plans.size());
        for (int j = 0; j < plans.size(); j++) {
            final TrickGame g = gs.get(j);
            out.add(g == null ? new CellPick(plainV[j], plain.get(j), null, null) : worldCell(g, cs.get(j)));
        }
        if (WORLD_AUDIT) {
            for (int j = 0; j < plans.size(); j++) {
                if (gs.get(j) == null) {
                    continue;
                }
                final float vis = worldCell(gs.get(j), WorldCols.NONE).value();
                WORLD_AUDIT_VISIBLE.incrementAndGet();
                if (Math.abs(vis - plainV[j]) > 1e-6f) {
                    WORLD_AUDIT_VISIBLE_DIFF.incrementAndGet();
                }
                final CombatOverlay[] rp = new CombatOverlay[1];
                final TrickGame[] rg = new TrickGame[1];
                final float old = replayCell(w, combat, plans.get(j), rp, rg);
                WORLD_AUDIT_CELLS.incrementAndGet();
                final float d = Math.abs(old - out.get(j).value());
                if (d > 1e-6f) {
                    WORLD_AUDIT_DIFF.incrementAndGet();
                    if (WORLD_AUDIT_DIFF.get() <= 30) {
                        System.out.printf(java.util.Locale.ROOT, "WORLD AUDIT DIFF %s | %s | one-game %.6f replay %.6f | "
                                        + "visible sets %d, world sets %d | one-game picks ours [%s] theirs [%s] | replay picks"
                                        + " ours [%s] theirs [%s] | world sets: %s | one-game ours %d (fs %s) | replay ours %d theirs %s"
                                + " (fs %s)%n", gs.get(j).key, w.label,
                                out.get(j).value(), old, gs.get(j).theirs.size(), cs.get(j).sets().size(),
                                out.get(j).ours() == null ? "" : out.get(j).ours().describe(),
                                out.get(j).theirs() == null ? "" : out.get(j).theirs().describe(),
                                rp[0] == null || rp[0].trickOurs == null ? "" : rp[0].trickOurs.describe(),
                                rp[0] == null || rp[0].trickTheirs == null ? "" : rp[0].trickTheirs.describe(),
                                cs.get(j).sets().stream().map(CombatTricks.Sel::describe).toList(),
                                gs.get(j).ours.size(), gs.get(j).p.fs() != null,
                                rg[0] == null || rg[0].ours == null ? -1 : rg[0].ours.size(),
                                rg[0] == null || rg[0].theirs == null ? "-"
                                        : rg[0].theirs.stream().map(CombatTricks.Sel::describe).toList(),
                                rg[0] != null && rg[0].p != null && rg[0].p.fs() != null);
                    }
                }
            }
        }
        return out;
    }

    /**
     * -Daz.audit=worldaudit: {@code plan}'s cell played from scratch with {@code w}'s trick in their catalogue (the trick
     * game rebuilt whole, as no read plays it now), beside the search: its trick memo, games and catalogue put back.
     */
    private float replayCell(TrickWorld w, Combat combat, List<Card[]> plan, CombatOverlay[] picked, TrickGame[] game) {
        final Beside bs = besideBegin();
        final Map<Player, List<CombatTricks.Entry>> cat0 = trickCatalogue;
        final Map<String, TrickGame> games0 = games;
        try {
            trickCatalogue = new HashMap<>();
            hiddenTricks = w.entries;
            resetTrickGames();
            final List<CombatOverlay> one = new ArrayList<>(List.of(outcomeOfT(combat, plan)));
            resolvePending(one);
            pending.clear();
            picked[0] = one.get(0);
            game[0] = games.get(trickKey(combat, plan));
            return overlayValues(one)[0];
        } finally {
            hiddenTricks = null;
            trickCatalogue = cat0;
            games = games0;
            besideEnd(bs);
        }
    }

    /** -Daz.audit=worldaudit: every read world cell also played from scratch and compared ({@link #worldCells}). */
    static final boolean WORLD_AUDIT = AzFlags.on("worldaudit");
    static final java.util.concurrent.atomic.AtomicLong WORLD_AUDIT_CELLS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong WORLD_AUDIT_DIFF = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong WORLD_AUDIT_VISIBLE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong WORLD_AUDIT_VISIBLE_DIFF = new java.util.concurrent.atomic.AtomicLong();
    /** Their sets a read's worlds added to the search's games. */
    static final java.util.concurrent.atomic.AtomicLong WORLD_COLS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * World {@code k}'s value of the declared option {@code atk}: each response's search value {@code s} plus what the
     * world changes in its trick game against the trickless cell {@code ov} (never above zero), the least of them, and
     * the after-combat uses of the trick on the two worst; at most {@code m}.
     */
    private double worldValue(int k, TrickWorld w, List<Card> atk, List<CombatOverlay> resp, List<Integer> at,
                              float[] ov, float[] s, float m, Combat combat, Player opp) {
        final List<List<Card[]>> plans = new ArrayList<>(at.size());
        final List<CombatOverlay> plain = new ArrayList<>(at.size());
        final float[] plainV = new float[at.size()];
        for (int j = 0; j < at.size(); j++) {
            final CombatOverlay o = resp.get(at.get(j));
            plans.add(atk.isEmpty() ? null : o.plan == null ? List.of() : o.plan);
            plain.add(o);
            plainV[j] = ov[at.get(j)];
        }
        final List<CellPick> picks = worldCells(k, w, plans, plain, plainV, combat);
        final float[] c = new float[picks.size()];
        final List<CombatOverlay> cells = new ArrayList<>(picks.size());
        for (int j = 0; j < picks.size(); j++) {
            c[j] = picks.get(j).value();
            cells.add(picks.get(j).leaf());
        }
        double v = m;
        final double[] wv = new double[cells.size()];
        for (int j = 0; j < wv.length; j++) {
            final int r = at.get(j);
            double d = c[j] - ov[r];
            if (d > 1e-6) {
                ATTACK_READ_BOUND_BROKEN.incrementAndGet();
            }
            d = Math.min(d, 0.0);
            wv[j] = s[r] + d;
            v = Math.min(v, wv[j]);
        }
        final Integer[] ord = new Integer[wv.length];
        for (int j = 0; j < ord.length; j++) {
            ord[j] = j;
        }
        java.util.Arrays.sort(ord, (x, y) -> Double.compare(wv[x], wv[y]) != 0 ? Double.compare(wv[x], wv[y]) : x - y);
        final List<CombatOverlay> later = new ArrayList<>();
        final List<Integer> of = new ArrayList<>();
        for (int t = 0; t < Math.min(2, ord.length); t++) {
            for (CombatOverlay lb : laterUses(cells.get(ord[t]), w.entries, opp)) {
                later.add(lb);
                of.add(ord[t]);
            }
        }
        final double combatV = v;
        if (!later.isEmpty()) {
            final float[] lv = overlayValues(later);
            for (int i = 0; i < lv.length; i++) {
                final int j = of.get(i);
                v = Math.min(v, wv[j] + (lv[i] - c[j]));
            }
            ATTACK_READ_LATER.addAndGet(later.size());
        }
        if (!ATTACK_READ_CELLS.isEmpty() && ord.length > 0) {
            readCellLine(atk, w.entries.get(0).host(), picks.get(ord[0]), v, v < combatV - 1e-9);
        }
        return v;
    }

    /**
     * *** A FREE KILL IS FREE IN EVERY WORLD THE READ PLAYS. *** Does option {@code i} still kill the planeswalker with no
     * creature of ours lost in each world of the attack read, every response played again with the trick in their
     * catalogue (freeWalkerKill on each world cell)? A held kill or bounce aimed at the attacker that would take the walker
     * makes the kill no free kill; the trickless board alone cannot see it. True when the read is off or has no worlds.
     */
    private boolean walkerKillFreeInWorlds(int i, List<GameEntity> walkers, List<CombatOverlay> outs, List<int[]> span,
                                           List<List<Card>> legal, Combat combat, Player opp) {
        if (!readsAttack() || legal.size() < 2 || opp.getCardsIn(ZoneType.Hand).isEmpty()) {
            return true;
        }
        final List<TrickWorld> ws = hiddenSpec == null ? List.of() : hiddenSpec;
        if (ws.isEmpty()) {
            return true;
        }
        final List<Card> atk = legal.get(i);
        final int[] sp = span.get(i);
        resolveSpans(outs, List.of(sp));
        final List<CombatOverlay> resp = new ArrayList<>(outs.subList(sp[0], sp[0] + sp[1]));
        final float[] ov = overlayValues(resp);
        final List<List<Card[]>> plans = new ArrayList<>();
        final List<CombatOverlay> plain = new ArrayList<>();
        final List<Float> pv = new ArrayList<>();
        for (int r = 0; r < resp.size(); r++) {
            if (resp.get(r).defAct == null) {
                plans.add(resp.get(r).plan == null ? List.of() : resp.get(r).plan);
                plain.add(resp.get(r));
                pv.add(ov[r]);
            }
        }
        final float[] plainV = new float[pv.size()];
        for (int j = 0; j < plainV.length; j++) {
            plainV[j] = pv.get(j);
        }
        try {
            return declaredForRead(atk, combat, opp, () -> {
                for (int k = 0; k < ws.size(); k++) {
                    for (CellPick cp : worldCells(k, ws.get(k), plans, plain, plainV, combat)) {
                        if (!freeWalkerKill(cp.leaf(), walkers)) {
                            SolverStats.WALKER_KILL_NOT_FREE.incrementAndGet();
                            return false;
                        }
                    }
                }
                return true;
            });
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.walkerKillFreeInWorlds", e);
            return false;
        }
    }

    /**
     * The expectation over their hand: it holds world k's trick with chance {@code q[k]}, independently, and answers
     * with the one worst for us, or with none ({@code m}).
     */
    private static double handValue(double[] vk, double[] q, double m) {
        final Integer[] ord = new Integer[vk.length];
        for (int k = 0; k < ord.length; k++) {
            ord[k] = k;
        }
        java.util.Arrays.sort(ord, (x, y) -> Double.compare(vk[x], vk[y]) != 0 ? Double.compare(vk[x], vk[y]) : x - y);
        double none = 1;
        double val = 0;
        for (int k : ord) {
            val += none * q[k] * Math.min(vk[k], m);
            none *= 1 - q[k];
        }
        return val + none * m;
    }

    /**
     * {@link #exactOption}'s value of option {@code oi} stopped at {@code bar}, read against their hidden tricks
     * (attackReadValue). {value, 1 when exact, 0 when stopped at the bar (an upper bound)}.
     */
    private float[] readExact(int oi, List<CombatOverlay> outs, List<int[]> span, List<List<Card>> legal, Combat combat,
                              Player opp, float bar) {
        final float[] e = exactOption(outs, span.get(oi), bar);
        if (e[2] == 0) {
            return new float[]{e[0], 0};                    // already below the bar: their tricks only lower it
        }
        return new float[]{attackReadValue(oi, e[0], Float.NEGATIVE_INFINITY, outs, span, legal, combat, opp), 1};
    }

    /** Whether {@code c} is a creature of ours that attacking would tap (no vigilance). */
    private boolean tappedByAttacking(Card c) {
        return me.equals(c.getController()) && !c.hasKeyword(Keyword.VIGILANCE);
    }

    /**
     * {@link CombatTricks#canTouch} with each creature of {@code fight} tapped as {@code tapped} says (on our attack, ours
     * as attacking would leave them: a tapped target unless vigilant): a targeting link that can aim at some creature of
     * {@code fight}; an untargeted entry always.
     */
    private boolean touchesInCombat(CombatTricks.Entry e, Player opp, List<Card> fight,
                                    java.util.function.Predicate<Card> tapped) {
        boolean targets = false;
        for (forge.game.spellability.SpellAbility link = e.sa(); link != null; link = link.getSubAbility()) {
            if (!link.usesTargeting()) {
                continue;
            }
            targets = true;
            for (Card c : fight) {
                if (CombatTricks.canTargetInCombat(link, c, opp, tapped.test(c))) {
                    return true;
                }
            }
        }
        return !targets;
    }

    private static AppendLog attackReadCells() {
        AppendLog l = attackReadCells;
        if (l == null) {
            synchronized (CombatSolver.class) {
                if (attackReadCells == null) {
                    try {
                        attackReadCells = AppendLog.at(java.nio.file.Paths.get(ATTACK_READ_CELLS))
                                .header("game\tturn\tseat\tattack\ttrick\tvalue\tlater_worse\tblocks\ttheirs\tours"
                                        + "\tdied\tlife\n")
                                .headerIntoEmpty(false).createParent()
                                .onFail(e -> Failures.fail("CombatSolver.attackReadCells", e)).open();
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                }
                l = attackReadCells;
            }
        }
        return l;
    }

    /** One attackreadcells line: the response {@code cp} worst for us to {@code atk} in trick {@code host}'s world. */
    private void readCellLine(List<Card> atk, Card host, CellPick cp, double value, boolean laterWorse) {
        final CombatOverlay o = cp.leaf();
        final Map<Integer, String> names = new HashMap<>();
        for (Player pl : me.getGame().getPlayers()) {
            for (Card c : pl.getCardsIn(ZoneType.Battlefield)) {
                names.put(c.getId(), c.getName());
            }
        }
        final StringBuilder died = new StringBuilder();
        for (int id : o.gone) {
            died.append(died.length() == 0 ? "" : "+").append(names.getOrDefault(id, "#" + id));
        }
        final StringBuilder life = new StringBuilder();
        for (Player pl : me.getGame().getPlayers()) {
            life.append(life.length() == 0 ? "" : ",").append(o.life.getOrDefault(pl, pl.getLife()));
        }
        attackReadCells().line(String.format(java.util.Locale.ROOT, "%d\t%d\t%d\t%s\t%s\t%.4f\t%d\t%s\t%s\t%s\t%s\t%s",
                agent.gameId(), me.getGame().getPhaseHandler().getTurn(), seatOf(me), attackText(atk), host.getName(),
                value, laterWorse ? 1 : 0, o.plan == null ? "" : plansText(o.plan),
                cp.theirs() == null ? "" : cp.theirs().describe(), cp.ours() == null ? "" : cp.ours().describe(),
                died, life));
    }

    /**
     * The boards {@code cell} leaves if their hidden trick {@code es}, still held there, is cast after combat at one of
     * our creatures still in play instead ({@link #laterBoard}: what lasts -- a kill, an exile, a bounce, lethal damage),
     * each with their hand one card short as a cast hidden trick's leaf is, and the trick's template spent (the search's
     * values read their hand as a count). None when the cell already cast it.
     */
    private List<CombatOverlay> laterUses(CombatOverlay cell, List<CombatTricks.Entry> es, Player opp) {
        for (Card c : cell.graveExtra.getOrDefault(opp, List.of())) {
            if (CardTemplates.isReadable(c)) {
                return List.of();
            }
        }
        final List<Card> ours = new ArrayList<>();
        for (Card c : me.getCreaturesInPlay()) {
            final int id = c.getId();
            if (!cell.gone.contains(id) && !cell.bounced.contains(id) && !cell.exiledFromPlay.contains(id)) {
                ours.add(c);
            }
        }
        final List<CombatOverlay> out = new ArrayList<>();
        // a creature the cell leaves tapped (an attacker) stays a tapped target through their turn
        for (CombatTricks.Tpl t : CombatTricks.aim(es, opp, ours, (sa, c) -> CombatTricks.canTargetInCombat(sa, c, opp,
                Boolean.TRUE.equals(cell.tapped.get(c.getId()))))) {
            if (t.target == null || !me.equals(t.target.getController())) {
                continue;
            }
            final CombatTricks.Sel s = new CombatTricks.Sel();
            s.tpls.add(t);
            s.counts.add(1);
            final CombatOverlay lb = laterBoard(cell, s);
            if (lb == null) {
                continue;
            }
            final List<Card> h = new ArrayList<>(lb.hand.containsKey(opp) ? lb.hand.get(opp) : opp.getCardsIn(ZoneType.Hand));
            if (!h.isEmpty()) {
                h.remove(h.size() - 1);
            }
            lb.hand.put(opp, h);
            out.add(lb);
        }
        return out;
    }

    /** An attack declaration as text: each attacker's name and P/T. */
    private static String attackText(List<Card> atk) {
        if (atk.isEmpty()) {
            return "(no attack)";
        }
        final StringBuilder b = new StringBuilder();
        for (Card a : atk) {
            b.append(b.length() == 0 ? "" : "+").append(a.getName()).append(' ').append(a.getNetPower()).append('/')
                    .append(a.getNetToughness());
        }
        return b.toString();
    }

    /** One -Daz.trace=trickreaddiag line for the block {@code o} we chose against {@code opp}'s attack. */
    private void trickReadDiag(List<Card> attackers, CombatOverlay o, Player opp) {
        try {
            int thrown = 0;
            final Map<Card, List<Card>> byA = new HashMap<>();
            if (o.plan != null) {
                for (Card[] pr : o.plan) {
                    byA.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
                }
            }
            for (Map.Entry<Card, List<Card>> en : byA.entrySet()) {
                final Card a = en.getKey();
                if (!opp.equals(a.getController()) || !o.gone.contains(a.getId())) {
                    continue;
                }
                boolean killed = false;
                for (Card b : en.getValue()) {
                    killed |= o.gone.contains(b.getId());
                }
                if (!killed && !deathWorthSomething(List.of(a))) {
                    thrown++;
                }
            }
            final Game g = me.getGame();
            final int hand = opp.getCardsIn(ZoneType.Hand).size();
            final int unseenN = opp.getZone(ZoneType.Library).size() + hand;
            final Map<String, Double> unseen = OppEstimate.unseenExpected(g, opp, agent.pool(seatOf(me)));
            final Map<String, Double> chance = new java.util.TreeMap<>();
            final int[] funnel = new int[8];
            for (CombatTricks.Hidden h : CombatTricks.hiddenCandidates(opp, unseen, funnel)) {
                chance.put(h.name(), CombatTricks.heldChance(h.expected(), hand, unseenN));
            }
            double none = 1.0;
            final StringBuilder cs = new StringBuilder();
            for (Map.Entry<String, Double> e : chance.entrySet()) {
                none *= 1.0 - e.getValue();
                cs.append(cs.length() == 0 ? "" : "|").append(e.getKey()).append(':')
                        .append(String.format(java.util.Locale.ROOT, "%.3f", e.getValue()));
            }
            final java.util.Set<String> real = new java.util.TreeSet<>();
            final List<CombatTricks.Entry> re = new ArrayList<>();
            for (Card c : opp.getCardsIn(ZoneType.Hand)) {
                re.clear();
                CombatTricks.handEntriesInto(opp, c, re, true);
                for (CombatTricks.Entry e : re) {
                    if (CombatTricks.readable(e.kind()) && Boolean.TRUE.equals(ManaPlans.hasPlan(e.sa(), opp))) {
                        real.add(c.getName().toLowerCase(java.util.Locale.ROOT));
                    }
                }
            }
            int inCands = 0;
            for (String r : real) {
                inCands += chance.containsKey(r) ? 1 : 0;
            }
            final String row = String.format(java.util.Locale.ROOT, "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.4f\t%s\t%s\t%d\t%s",
                    agent.gameId(), g.getPhaseHandler().getTurn(), attackers.size(), thrown, hand, unseenN,
                    chance.size(), 1.0 - none, cs, String.join("|", real), inCands,
                    java.util.Arrays.toString(funnel).replace(" ", ""));
            DecisionRecord.Notes.add("[trickread] " + row);
            if (!TRICK_READ_DIAG.isEmpty()) {
                trickDiagLog().line(row);
            }
        } catch (RuntimeException e) {
            TRICK_DIAG_FAILED.incrementAndGet();
            Failures.fail("CombatSolver.trickReadDiag", e);
        }
    }

    // ================================================================== attacks

    /** Declare this seat's attack on the live combat. Returns false if it could not. */
    /**
     * While an attack is valued, our creature that is tapped and can
     * never untap again is off the board (CombatOverlay.SPENT_OWNER), on the overlay and on rolled copies alike, so an
     * attack with a creature that will not untap pays for the blocker it gives up for good.
     */
    boolean declareAttacks(Combat combat) {
        return agent == null ? declareAttacks0(combat) : agent.valuer().holding(() -> declareAttacks0(combat));
    }

    private boolean declareAttacks0(Combat combat) {
        final int[] owner = CombatOverlay.SPENT_OWNER.get();
        final int prev = owner[0];
        owner[0] = me.getId();
        try {
            return declareAttacksSpent(combat);
        } finally {
            owner[0] = prev;
        }
    }

    private boolean declareAttacksSpent(Combat combat) {
        return isolated(true, () -> {
            attackBoard = creatureBoard();
            final boolean ok = SolverDiagnostics.DECL_FILE.isEmpty() ? declareAttacksOn(combat)
                    : logged(true, combat, () -> declareAttacksOn(combat));
            if (ok && !dry) {
                final Set<Integer> ids = new HashSet<>();
                for (Card a : combat.getAttackers()) {
                    if (me.equals(a.getController())) {
                        ids.add(a.getId());
                    }
                }
                ctl.solverMemo.lastAttack = ids;
                ctl.solverMemo.lastAttackBoard = attackBoard;
            }
            return ok;
        });
    }

    /**
     * The attack hint: this controller's last attack -- "no attack" included -- is the first option the exact
     * pruning values whenever it is still an option (every one of its attackers can still attack), however the board
     * changed since. A creature joining a race or a ground stall rarely changes the right attack, so it usually sets
     * the bar every other option is cut against from the start. Only the ORDER changes: every cut compares against a
     * true value, so the pick is the one the unhinted order makes, up to ties and the approximate roll bounds
     * (REASON_BOUNDS), which cut against whatever bar is standing when an option comes up.
     */
    private long attackBoard;

    /**
     * Order-free signature of every creature on the battlefield: id, controller, power, toughness, tapped. Lands and
     * other permanents are left out on purpose: it names the creature board, not the position.
     */
    private long creatureBoard() {
        long board = 0L;
        for (Card c : me.getGame().getCardsIn(ZoneType.Battlefield)) {
            if (!c.isCreature()) {
                continue;
            }
            long h = c.getId() * 0x9E3779B97F4A7C15L + c.getNetPower() * 0xC2B2AE3D27D4EB4FL
                    + c.getNetToughness() * 0x165667B19E3779F9L + c.getController().getId() * 0x27D4EB2F165667C5L
                    + (c.isTapped() ? 0x94D049BB133111EBL : 0L);
            h ^= h >>> 29;
            board += h * 0xBF58476D1CE4E5B9L;
        }
        return board;
    }

    /** The index in {@code legal} of this controller's last attack, else -1. */
    private int attackHint(List<List<Card>> legal) {
        final Memo m = ctl.solverMemo;
        if (m.lastAttack == null) {
            return -1;
        }
        for (int i = 0; i < legal.size(); i++) {
            final List<Card> o = legal.get(i);
            if (o.size() == m.lastAttack.size() && plain(o)) {
                boolean same = true;
                for (Card a : o) {
                    same &= m.lastAttack.contains(a.getId());
                }
                if (same) {
                    return i;
                }
            }
        }
        return -1;
    }

    private boolean declareAttacksOn(Combat combat) {
        final long t0 = System.nanoTime();
        final long declCpu0 = SolverStats.cpuNow();
        CrackBack.canBlockMemoReset(me.getGame());
        SolverStats.ATTACK_DECISIONS.incrementAndGet();
        SolverStats.tickPrint();
        declaringAttack = true;
        attackTaxUnpaid = true;
        blockTaxUnpaid = true;
        currentTrig = Map.of();
        currentTrigState = null;
        attackPumpMemo.clear();
        currentSac = Map.of();
        UNBLOCKABLE.set(Set.of());
        // No diagnostic reads here: a diagnostic resolves what it reads on a copy, beside the search (besideBegin). The
        // control arm is no diagnostic: it rolls plain outcomes inside the search and reads every response there.
        lazyTricks = !CombatRollout.CONTROL;
        final Game game = me.getGame();
        game.azSuppressCombatView++;                       // see Game.azSuppressCombatView
        try {
            final Player opp = defendingPlayer(combat);
            if (opp == null) {
                if (SolverStats.DECLINE_DUMPS.incrementAndGet() <= 5) {
                    System.out.println("  [solver-declined] me " + me + " | defenders " + combat.getDefenders()
                            + " | attacking player " + combat.getAttackingPlayer() + " | turn player "
                            + game.getPhaseHandler().getPlayerTurn() + " " + game.getPhaseHandler().getPhase() + " turn "
                            + game.getPhaseHandler().getTurn() + " | controller's player " + ctl.getPlayer() + " | "
                            + SelfPlay.GAME_LABEL.get());
                }
                return false;
            }
            defendingPlayerCached = opp;
            spotRows.clear();
            readCand.clear();
            readTypes = bluffs() ? readTypes(opp) : null;
            defActs = !inverted && !trickMode && ctl != null ? DefenderTokens.acts(ctl, opp) : List.of();
            if (SolverDiagnostics.DEATH_PROBE) {
                deathProbe();
            }
            final List<Card> eligible = new ArrayList<>();
            for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
                if (c.isCreature() && !outOfCombat(c) && CombatUtil.canAttack(c, opp)) {
                    eligible.add(c);
                }
            }
            if (eligible.isEmpty()) {
                return true;
            }
            hiddenSpec = null;
            if (readsAttack() && !opp.getCardsIn(ZoneType.Hand).isEmpty()) {
                final java.util.LinkedHashSet<Card> fightSet = new java.util.LinkedHashSet<>(eligible);
                for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
                    if (c.isCreature()) {
                        fightSet.add(c);
                    }
                }
                final List<Card> fight = new ArrayList<>(fightSet);
                fight.sort(Comparator.comparingInt(Card::getId));
                try {
                    hiddenSpec = buildWorlds(opp, fight, this::tappedByAttacking, ATTACK_READ_TYPES);
                    hiddenTapped = this::tappedByAttacking;
                    if (!hiddenSpec.isEmpty()) {
                        ATTACK_READ_FIRED.incrementAndGet();
                    }
                } catch (RuntimeException e) {
                    Failures.fail("CombatSolver.buildWorlds", e);
                    hiddenSpec = null;
                }
            }
            final Map<Integer, Card> byId = new HashMap<>();
            for (Card c : me.getGame().getCardsIn(ZoneType.Battlefield)) {
                byId.put(c.getId(), c);
            }
            final List<List<Card>> classes = structuralClasses(eligible);
            List<List<Card>> options = attackOptions(classes);
            long combos = 1;
            final StringBuilder sizes = new StringBuilder();
            for (List<Card> cls : classes) {
                combos = Math.min(Long.MAX_VALUE / 64, combos * attackCounts(cls.size()).length);
                sizes.append(cls.size()).append(',');
            }
            dOptions = options.size();
            dCombos = combos;
            if (combos > MAX_ATTACKS) {
                SolverStats.ATTACK_CAP_BINDS.incrementAndGet();
                if (!SolverDiagnostics.DIAG.isEmpty()) {
                    SolverDiagnostics.diagRow("ACAP\t" + diagGame() + "\t" + me.getGame().getPhaseHandler().getTurn() + "\tattack\tclasses="
                            + classes.size() + " class_sizes=" + sizes + " combinations=" + combos + " kept=" + options.size());
                }
            }
            final List<GameEntity> walkers = walkerTargets(combat);
            if (!walkers.isEmpty()) {
                final int before = options.size();
                options = withWalkerTargets(options, classes, walkers);
                SolverStats.WALKER_DECLS.incrementAndGet();
                SolverStats.WALKER_OPTIONS.addAndGet(options.size() - before);
            }
            final boolean genPath = walkers.isEmpty();
            if (!genPath) {
                final List<Card> forced = forcedAttackers(combat, eligible);
                if (!forced.isEmpty()) {
                    final List<List<Card>> withForced = new ArrayList<>();
                    for (List<Card> o : options) {
                        if (o.containsAll(forced)) {
                            withForced.add(o);
                        }
                    }
                    if (!withForced.isEmpty()) {
                        options = withForced;
                    }
                }
            }
            if (!taxBoard() && !genPath) {
                boolean aloneMatters = false;
                for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
                    aloneMatters |= watchesAlone(c);
                }
                final List<Card> safe = new ArrayList<>();
                if (!aloneMatters) {
                    for (Card c : eligible) {
                        if (nothingToLose(c, opp)) {
                            safe.add(c);
                        }
                    }
                }
                if (!safe.isEmpty()) {
                    final Set<Set<Integer>> present = new HashSet<>();
                    for (List<Card> o : options) {
                        if (plain(o)) {
                            final Set<Integer> ids = new HashSet<>();
                            for (Card a : o) {
                                ids.add(a.getId());
                            }
                            present.add(ids);
                        }
                    }
                    final List<List<Card>> keptOpts = new ArrayList<>(options.size());
                    for (List<Card> o : options) {
                        boolean dominated = false;
                        if (plain(o)) {
                            for (Card sc : safe) {
                                if (!o.contains(sc)) {
                                    final Set<Integer> ids = new HashSet<>();
                                    for (Card a : o) {
                                        ids.add(a.getId());
                                    }
                                    ids.add(sc.getId());
                                    if (present.contains(ids)) {
                                        dominated = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!dominated) {
                            keptOpts.add(o);
                        }
                    }
                    SolverStats.ALWAYS_DROPPED.addAndGet(options.size() - keptOpts.size());
                    options = keptOpts;
                }
            }
            // With EVERY eligible attacker in combat, which of the defender's creatures must block nothing? Monotone,
            // so those answers hold for every option below (LureMemo.NEVER). A blocking requirement comes from the
            // attacker, not from what it attacks (a walker's attackers are its controller's to block), so the answer
            // with every attacker on the player also holds for the options that send some at a planeswalker.
            final java.util.Set<Integer> never = new HashSet<>();
            try {
                for (Card a : eligible) {
                    combat.addAttacker(a, opp);
                }
                for (Card b : opp.getCardsIn(ZoneType.Battlefield)) {
                    if (b.isCreature() && !CombatUtil.mustBlockAnAttacker(b, combat, null)) {
                        never.add(b.getId());
                    }
                }
            } finally {
                for (Card a : eligible) {
                    combat.removeFromCombat(a);
                }
            }
            LureMemo.beginDeclaration(never);
            if (genPath) {
                final List<List<Card>> gen = generateAttacks(combat, eligible, opp);
                if (gen != null) {
                    options = gen;
                    dOptions = options.size();
                }
            }

            options = withRequiredAttack(options, combat, opp);
            options = withTriggerPays(options);
            options = withTriggerTargets(options);

            // A replay's prefix: only which options are LEGAL is needed -- the same validation, in the same order,
            // as the loop below -- then the base game's pick by index, with no responses and no valuation
            // (NetAgent.combatPiano). One legal option is not a counted declaration, exactly as below.
            final int attackDecl = agent != null && !dry ? agent.nextAttackDecl() : -1;
            if (agent != null && agent.combatPianoActive()) {
                final List<List<Card>> legal0 = new ArrayList<>();
                for (List<Card> atk : options) {
                    try {
                        declareOption(combat, atk, opp);
                        combatChanged();
                        LureMemo.begin();
                        if (CombatUtil.validateAttackers(combat) && attackTaxPayable(atk, opp)) {
                            legal0.add(atk);
                        }
                    } finally {
                        LureMemo.end();
                        for (Card a : atk) {
                            combat.removeFromCombat(a);
                        }
                    }
                }
                final int pi = legal0.size() == 1 ? 0
                        : legal0.size() > 1 && !dry ? agent.combatPiano(true, legal0.size()) : -1;
                if (pi >= 0) {
                    for (Card a : legal0.get(pi)) {
                        combat.addAttacker(a, targetOf(legal0.get(pi), a, opp));
                    }
                    if (!dry) {
                        agent.restoreAttack(attackDecl, ctl);   // what the base's valuation left: see NetAgent.attackLog
                    }
                    return true;
                }
            }

            race(opp);                                     // read before any attacker of ours is declared
            final long tLoop0 = System.nanoTime();
            // Per option: its defender responses, as overlays, for ONE batched valuation.
            opts = new OptionTable();
            deferred.clear();
            crackChecked.clear();
            crackOpen.clear();
            crackLazy = false;
            crackAllOpen = false;
            crackOpp = opp;
            final List<CombatOverlay> outs = opts.outs;
            final List<int[]> span = opts.span;                  // [first, count] per option
            final List<List<Card>> legal = opts.legal;
            int azInvalid = 0;
            int azTaxRejected = 0;
            final int perOption = Math.max(2, BUDGET / Math.max(1, options.size()));
            lazyOn = !CombatRollout.CONTROL;
            lazyNOptions = options.size();
            {
                final Set<Card> all = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                for (List<Card> o : options) {
                    all.addAll(o);
                }
                lazyAttackers = new ArrayList<>(all);
            }
            lazyPerOption = perOption;
            for (List<Card> atk : options) {
                try {
                    declareOption(combat, atk, opp);
                    combatChanged();                       // a new combat state: powers, attackers, defenders
                    LureMemo.begin();                      // attackers fixed, no blocks: mustBlockAnAttacker is per blocker
                    final boolean azValid = CombatUtil.validateAttackers(combat);
                    if (!azValid || !attackTaxPayable(atk, opp)) {
                        if (azValid) {
                            azTaxRejected++;
                        } else {
                            azInvalid++;
                        }
                        continue;
                    }
                    final int first = outs.size();
                    final boolean cand = readTypes != null && !atk.isEmpty() && readCandidate(combat, atk, opp);
                    if (cand) {
                        readCand.put(atk, Boolean.TRUE);
                    }
                    final List<Card[]> lazyPlan = lazyOn && !atk.isEmpty() && !cand
                            ? lazyWitness(combat, atk, opp, byId) : null;
                    if (lazyOn && !atk.isEmpty() && cand) {
                        SolverStats.LAZY_NOT.incrementAndGet(0);
                        SolverStats.lazyKind(declKind(), 2);
                    }
                    if (atk.isEmpty()) {
                        outs.add(outcomeOf(combat, List.of()));
                    } else if (lazyPlan != null) {
                        // lazy enumeration: last turn's worst response alone, the rest only if the option must be exact
                        SolverStats.LAZY_USED.incrementAndGet();
                        SolverStats.lazyKind(declKind(), 0);
                        final List<CombatOverlay> one = new ArrayList<>(List.of(outcomeOfT(combat, lazyPlan)));
                        resolvePending(one);
                        outs.addAll(one);
                        lazyOpts.put(atk, Boolean.TRUE);
                        if (opts.stOpt != null) {
                            opts.stEaters.add(eatersOf(combat, atk, blockersOf(combat, opp)));
                            opts.stOpt.add(new int[]{1, 0, 1, 1});
                            opts.stPlans.add(List.of(lazyPlan));
                        }
                    } else {
                        final List<Card> oppBlockers = new ArrayList<>();
                        for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
                            if (c.isCreature() && !outOfCombat(c) && CombatUtil.canBlock(c, combat)) {
                                oppBlockers.add(c);
                            }
                        }
                        final int capHere = Math.min(MAX_PLANS, Math.max(40, TOTAL_PLANS / Math.max(1, options.size())));
                        final long tPlan0 = System.nanoTime();
                        final Ranked rk = oppBlockers.isEmpty()
                                ? new Ranked(List.of(List.of()), 1, false, null, null, null)
                                : rankForOption(combat, atk, oppBlockers, capHere, perOption);
                        final List<List<Card[]>> plans = rk.kept();
                        dPlanSearch += System.nanoTime() - tPlan0;
                        final int generated = rk.generated();
                        if (rk.cut()) {
                            if (!oppBlockers.isEmpty()) {
                                regrowCap.put(atk, capHere);
                                regrowBlockers.put(atk, oppBlockers);
                            }
                            dPlanCaps++;
                            if (!SolverDiagnostics.DIAG.isEmpty()) {
                                SolverDiagnostics.diagRow("PCAP	" + diagGame() + "	" + me.getGame().getPhaseHandler().getTurn()
                                        + "	opp_blocks	attackers=" + atk.size() + " blockers=" + oppBlockers.size()
                                        + " cap=" + capHere + " options=" + options.size() + " "
                                        + planMix(combat, atk, plans));
                            }
                        }
                        if (opts.stOpt != null) {
                            opts.stEaters.add(eatersOf(combat, atk, oppBlockers));
                        }
                        // Always SORTED best-for-the-defender first (and cut to the budget): the first response is the
                        // bound in the refine step below.
                        keepRest(atk, rk);
                        final long tOut0 = System.nanoTime();
                        final List<CombatOverlay> resp = new ArrayList<>(plans.size());
                        final boolean deferT = lazyTricks && !cand && plans.size() > 1;
                        final List<CombatOverlay> tailO = new ArrayList<>();
                        final List<List<Card[]>> tailP = new ArrayList<>();
                        for (int pi = 0; pi < plans.size(); pi++) {
                            final List<Card[]> p = plans.get(pi);
                            if (deferT && pi > 0) {
                                final CombatOverlay o = outcomeOf(combat, p, rk.builtOf(p));
                                tailO.add(o);
                                tailP.add(p);
                                resp.add(o);
                            } else {
                                resp.add(outcomeOfT(combat, p, rk.builtOf(p)));
                            }
                        }
                        if (!tailO.isEmpty()) {
                            final Deferred d = new Deferred(combat, opp, atk, tailO, tailP);
                            for (CombatOverlay o : tailO) {
                                deferred.put(o, d);
                            }
                            SolverStats.TRICKS_DEFERRED.addAndGet(tailO.size());
                        }
                        addDefActResponses(combat, atk, opp, oppBlockers, capHere, perOption, resp);
                        inOptionLoop = true;
                        try {
                            if (!lazyTricks) {
                                resolvePending(resp);       // lazy: left pending until a response is needed
                            }
                        } finally {
                            inOptionLoop = false;
                        }
                        dOutcomes += System.nanoTime() - tOut0;
                        outs.addAll(resp);
                        if (opts.stOpt != null) {
                            final List<List<Card[]>> kp = new ArrayList<>(plans);
                            opts.stOpt.add(new int[]{generated, capHere, plans.size(), kp.size()});
                            opts.stPlans.add(kp);
                        }
                    }
                    if (atk.isEmpty() && opts.stOpt != null) {
                        opts.stOpt.add(new int[]{1, 0, 1, 1});
                        opts.stPlans.add(List.of(List.of()));
                        opts.stEaters.add(Map.of());
                    }
                    span.add(new int[]{first, outs.size() - first});
                    legal.add(atk);
                } finally {
                    LureMemo.end();
                    for (Card a : atk) {
                        combat.removeFromCombat(a);
                    }
                }
            }
            dLoop = System.nanoTime() - tLoop0;
            if (legal.isEmpty()) {
                if (SolverStats.DECLINE_DUMPS.incrementAndGet() <= 5) {
                    final List<Card> able = new ArrayList<>();
                    for (Card c : me.getCreaturesInPlay()) {
                        if (CombatUtil.canAttack(c, opp)) {
                            able.add(c);
                        }
                    }
                    System.out.println("  [solver-no-legal-attack] " + options.size() + " options: " + azInvalid
                            + " invalid, " + azTaxRejected + " tax unpayable | first options "
                            + options.subList(0, Math.min(4, options.size())) + " | can attack " + able
                            + " | requirements " + azRequirements(combat) + " | turn "
                            + game.getPhaseHandler().getTurn() + " | " + SelfPlay.GAME_LABEL.get());
                }
                return false;
            }
            // *** PICKS ARE RECORDED AGAINST THE UNFILTERED LIST. *** A replay's prefix rebuilds the legal options
            // WITHOUT solving (combatPiano) and takes the base game's pick by (index, count); the crackback filter needs
            // the solved responses, so it cannot run there. The base game therefore records its pick in the
            // unfiltered numbering (origIdx), or every declaration the filter touched diverges the replay.
            final int nAll = legal.size();
            final List<Integer> origIdx = opts.origIdx;
            for (int i = 0; i < nAll; i++) {
                origIdx.add(i);
            }
            if (opts.stPlans != null && opts.stPlans.size() == legal.size() && opts.stEaters.size() == legal.size()
                    && legal.size() > 1) {
                final int n = legal.size();
                SolverStats.FREE_EAT_OPTIONS.addAndGet(n);
                final boolean[] dom = new boolean[n];
                final Map<Set<Integer>, Integer> bySet = new HashMap<>();
                for (int i = 0; i < n; i++) {
                    if (plain(legal.get(i))) {
                        final Set<Integer> ids = new HashSet<>();
                        for (Card a : legal.get(i)) {
                            ids.add(a.getId());
                        }
                        bySet.put(ids, i);
                    }
                }
                final Integer[] bySize = new Integer[n];
                for (int i = 0; i < n; i++) {
                    bySize[i] = i;
                }
                java.util.Arrays.sort(bySize, Comparator.comparingInt(i -> legal.get(i).size()));
                for (int i : bySize) {
                    final List<Card> atk = legal.get(i);
                    if (!plain(atk)) {
                        continue;
                    }
                    for (Card spare : opts.stEaters.get(i).keySet()) {
                        final Set<Integer> rest = new HashSet<>();
                        for (Card a : atk) {
                            if (!a.equals(spare)) {
                                rest.add(a.getId());
                            }
                        }
                        if (bySet.containsKey(rest)) {             // its dominator is an option in its own right
                            dom[i] = true;
                            break;
                        }
                    }
                }
                for (int i = n - 1; i >= 0; i--) {
                    if (dom[i]) {
                        opts.drop(i);
                        SolverStats.FREE_EAT_DROPPED.incrementAndGet();
                    }
                }
            }
            crackLazy = span.size() > 1;                   // decided per option when first compared (openNow)
            // *** PREPARED, THEN REFINED. *** Everything above is the declaration's prepare half: its options, their
            // responses and outcomes, the option drops. Everything after its bounds is the refine half. A pre-combat
            // root's branches share the first and run the second only for a branch that can still win.
            if (suspendAfterPrepare) {
                // a pre-combat root's branch: its bound now, its refine when the root's scheduler reaches it
                final float[] ub = firstBounds();
                float b = Float.NEGATIVE_INFINITY;
                for (float x : ub) {
                    b = Math.max(b, x);
                }
                if (crackLazy) {
                    // the bound is the best option not open to a crack-back, as it was once open ones were dropped
                    final Integer[] byUb = new Integer[ub.length];
                    for (int i = 0; i < ub.length; i++) {
                        byUb[i] = i;
                    }
                    java.util.Arrays.sort(byUb, (x, y) -> Float.compare(ub[y], ub[x]));
                    float live = Float.NaN;
                    for (int i : byUb) {
                        if (!openNow(i)) {
                            live = ub[i];
                            break;
                        }
                    }
                    if (Float.isNaN(live)) {
                        crackAllNowOpen();
                    } else {
                        b = live;
                    }
                }
                suspended = new Prepared(combat, opp, eligible.size(), classes.size(), options.size(), attackDecl,
                        perOption, nAll, origIdx, lazyTricks, never, ub);
                declRng = forge.util.MyRandom.getRandom();
                rootBound = b;
                return true;
            }
            return refineAttack(new Prepared(combat, opp, eligible.size(), classes.size(), options.size(), attackDecl,
                    perOption, nAll, origIdx, lazyTricks, never, null));
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("CombatSolver.declareAttacks", e);
            SolverStats.ERRORS.incrementAndGet();
            SolverStats.FAIL_KINDS.record("attack: " + e.getClass().getSimpleName() + ": " + e.getMessage(), e);
            try {
                for (Card a : new ArrayList<>(combat.getAttackers())) {
                    if (me.equals(a.getController())) {
                        combat.removeFromCombat(a);
                    }
                }
            } catch (RuntimeException ignored) {
                Failures.fail("CombatSolver.declareAttacks.clear", ignored);
            }
            return false;
        } finally {
            if (lazyTricks && !deferTail) {
                pending.clear();                           // games no answer needed: never valued, never kept
                leafOf.clear();
                deferred.clear();
            }
            lazyTricks = false;
            LureMemo.endDeclaration();
            game.azSuppressCombatView--;
            game.updateCombatForView();                    // once, on the declaration actually made
            SolverStats.NANOS.addAndGet(System.nanoTime() - t0);
            SolverStats.CPU_NANOS.addAndGet(SolverStats.cpuNow() - declCpu0);
            slowRow(true, System.nanoTime() - t0);
        }
    }

    /**
     * What a declaration's prepare half hands its refine half ({@link #refineAttack}): with it, what a suspended root
     * branch needs to re-enter its declaration ({@link #finishRoot}): its lazy-trick mode, its lure declaration's
     * never-blockers, and its options' bounds ({@code ub}: each option's first response valued, the refine loop's first
     * pass; null when refine values them itself).
     */
    private record Prepared(Combat combat, Player opp, int nEligible, int nClasses, int nOptions, int attackDecl,
                            int perOption, int nAll, List<Integer> origIdx, boolean lazy,
                            Set<Integer> never, float[] ub) {
    }

    /** Each option's first response valued, as the refine loop's first pass values it (its trick games resolved). */
    private float[] firstBounds() {
        final List<CombatOverlay> outs = opts.outs;
        final List<int[]> span = opts.span;
        if (lazyTricks) {
            final List<int[]> heads = new ArrayList<>(span.size());
            for (int[] sp : span) {
                heads.add(new int[]{sp[0], Math.min(1, sp[1])});
            }
            resolveSpans(outs, heads);
        }
        final List<CombatOverlay> firsts = new ArrayList<>(span.size());
        for (int[] sp : span) {
            firsts.add(outs.get(sp[0]));
        }
        return overlayValues(firsts);
    }

    /** A pre-combat root's other branches: the defender's worst response per attack in nothing's finished search, each
     *  option's first response where it is still legal on the branch's board (lazyWitness). */
    private Map<Set<Integer>, List<List<int[]>>> rootWitness = Map.of();

    /** Set on a pre-combat root's branch for its prepare: the declaration stops at its bounds ({@link #suspended}). */
    private boolean suspendAfterPrepare;
    /** A root branch's declaration, prepared and waiting for its refine; null when none is (or it ended early). */
    private Prepared suspended;
    /** That declaration's generator: its refine continues the stream its prepare drew from. */
    private java.util.Random declRng;
    /** The suspended declaration's bound: its best option's first-response value, at least its final value. */
    private float rootBound = Float.NaN;
    /** The pre-combat set's caster (withPre), so a parked set's thread-locals can be put back ({@link #unparkPre}). */
    private Player preCaster;
    /** The defender's token activation sets payable at this declaration (DefenderTokens; empty when off). */
    private List<DefenderTokens.Act> defActs = List.of();
    /**
     * While an activation's responses are built ({@link #addDefActResponses}): the board it leaves, which every outcome
     * starts from ({@link #newOutcome}), the ids it taps (no mana of theirs in the trick game, no tap ability of its host)
     * and its key (in the trick memo's and the roll's keys, beside the plan's). Null / empty otherwise.
     */
    private CombatOverlay actBase;
    private Set<Integer> actTapped = Set.of();
    private String actKey;

    /**
     * A pre-combat root's branch, prepare half: the set laid, the declaration's options, responses and outcomes built
     * and each option's first response valued, then suspended with the set's state kept. Its bound (an upper bound on
     * its value: a refine only lowers an option's value from its first response's), or, when the declaration ended
     * before its options were valued (no attack possible), its value.
     */
    float prepareRoot(CombatTricks.Sel set) {
        withPre(set);
        suspendAfterPrepare = true;
        suspended = null;
        try {
            dry = true;
            lastAttackValue = Float.NaN;
            declareAttacks(new Combat(me));
            if (suspended != null) {
                return rootBound;
            }
            final float v = !Float.isNaN(lastAttackValue) ? lastAttackValue
                    : isolated(true, () -> overlayValues(List.of(newOutcome()))[0]);
            clearPre();
            return v;
        } catch (RuntimeException e) {
            clearPre();
            throw e;
        } finally {
            suspendAfterPrepare = false;
            parkPre();
        }
    }

    /** Whether this root branch is prepared and waiting for its refine. */
    boolean isSuspended() {
        return suspended != null;
    }

    /**
     * The suspended branch's refine half against its siblings' bar {@code seed}: re-entered on its own generator, lure
     * declaration and set, refined as any declaration is, its tail kept for the commit. Its value.
     */
    float finishRoot(float seed) {
        final Prepared p = suspended;
        suspended = null;
        seedBar = seed;
        unparkPre();
        try {
            isolatedWith(declRng, () -> {
                final Game game = me.getGame();
                final long t0 = System.nanoTime();
                final long declCpu0 = SolverStats.cpuNow();
                game.azSuppressCombatView++;
                LureMemo.beginDeclaration(p.never());
                CrackBack.canBlockMemoReset(game);
                lazyTricks = p.lazy();
                refineHalf = true;
                try {
                    return refineAttack(p);
                } catch (RuntimeException e) {
                    Failures.rethrowRetired(e);
                    Failures.fail("CombatSolver.declareAttacks", e);
                    SolverStats.ERRORS.incrementAndGet();
                    SolverStats.FAIL_KINDS.record("attack: " + e.getClass().getSimpleName() + ": " + e.getMessage(), e);
                    return false;
                } finally {
                    if (lazyTricks && !deferTail) {
                        pending.clear();
                        leafOf.clear();
                    }
                    lazyTricks = false;
                    LureMemo.endDeclaration();
                    game.azSuppressCombatView--;
                    game.updateCombatForView();
                    SolverStats.NANOS.addAndGet(System.nanoTime() - t0);
                    SolverStats.CPU_NANOS.addAndGet(SolverStats.cpuNow() - declCpu0);
                    slowRow(true, System.nanoTime() - t0);
                    refineHalf = false;
                }
            });
            return !Float.isNaN(lastAttackValue) ? lastAttackValue
                    : isolated(true, () -> overlayValues(List.of(newOutcome()))[0]);
        } finally {
            clearPre();
        }
    }

    /** A branch never refined: its set's state dropped. */
    void dropRoot() {
        suspended = null;
        clearPre();
    }

    /** The set's thread-locals off while its branch waits (another branch is prepared or refined meanwhile). */
    private void parkPre() {
        CombatRollout.PRE.remove();
        CombatRollout.HIDE_HAND.remove();
    }

    /** The set's thread-locals back for its branch's refine, as withPre set them. */
    private void unparkPre() {
        CombatRollout.PRE.set(pre == null ? null : new Object[]{pre, preCaster});
        CombatRollout.HIDE_HAND.set(inverted ? me : null);
    }

    /**
     * A declaration's refine half, from its options' bounds to its pick: bound-then-refine, the crack-back drops,
     * deepening, the race and chump rules, the tail. Runs inside {@link #declareAttacksOn}'s scope (its generator,
     * its lure declaration, its failure handling), on the option table the prepare half filled ({@link #opts}).
     */
    private boolean refineAttack(Prepared p) {
        final Combat combat = p.combat();
        final Player opp = p.opp();
        final List<CombatOverlay> outs = opts.outs;
        final List<int[]> span = opts.span;
        final List<List<Card>> legal = opts.legal;
        final int attackDecl = p.attackDecl();
        final int perOption = p.perOption();
        final int nAll = p.nAll();
        final List<Integer> origIdx = p.origIdx();
        float[] firstUb = p.ub();
        final OptionTable.Saved saved = opts.save();
        int best;
        float bestV;
        float[] conf;
        int firstBest = -1;
        float firstBestV = 0f;
        float[] firstConf = null;
        final StringBuilder why = new StringBuilder();     // the steps that moved the pick off the value search's own
        while (true) {
            // *** BOUND, THEN REFINE -- exact minimax over the kept responses, far fewer states. ***
            // An option's minimax value is the MINIMUM over the defender's responses, so any one
            // response's value is an upper bound on it. Phase 1 values every option against its
            // heuristically strongest response; phase 2 takes options in order of that bound, values
            // their full response sets, and stops once no remaining bound can beat the best
            // confirmed value.
            final float[] ub;
            if (firstUb != null) {
                ub = firstUb;                          // the first pass: valued by the prepare half (a root's bound)
                firstUb = null;
            } else {
                if (lazyTricks) {
                    final List<int[]> heads = new ArrayList<>(span.size());
                    for (int[] sp : span) {
                        heads.add(new int[]{sp[0], Math.min(1, sp[1])});
                    }
                    resolveSpans(outs, heads);         // each option's bound is its first response, resolved
                }
                final List<CombatOverlay> firsts = new ArrayList<>(span.size());
                for (int[] sp : span) {
                    firsts.add(outs.get(sp[0]));
                }
                ub = overlayValues(firsts);
            }
            // Each option's minimax value: the refined value where one was computed, its upper bound elsewhere.
            // The bound is what the search already had, so keeping it costs nothing and gives every option a
            // comparable number -- which is what naming a RUNNER-UP for a combat deviation needs.
            conf = ub.clone();
            final int hint = attackHint(legal);
            final List<Integer> cands = new ArrayList<>();
            if (readTypes != null && !readCand.isEmpty()) {
                for (int i = 0; i < legal.size(); i++) {
                    if (readCand.containsKey(legal.get(i))) {
                        cands.add(i);
                    }
                }
            }
            best = prunedAttack(outs, span, ub, conf, hint, cands, legal, combat, opp);
            if (best < 0) {
                crackAllNowOpen();                         // every option open: none dropped, the search again
                continue;
            }
            if (hint >= 0) {
                final boolean same = ctl.solverMemo.lastAttackBoard == attackBoard;
                SolverStats.HINT_TRIED.incrementAndGet();
                if (same) {
                    SolverStats.HINT_TRIED_SAME.incrementAndGet();
                }
                if (best == hint) {
                    SolverStats.HINT_PICKED.incrementAndGet();
                    if (same) {
                        SolverStats.HINT_PICKED_SAME.incrementAndGet();
                    }
                }
            }
            bestV = conf[best];
            if (lazyOn && lazyOpts.containsKey(legal.get(best))) {
                SolverStats.LAZY_SITE.incrementAndGet(0);
                materialize(combat, opp, outs, span, legal, best);
                continue;
            }
            if (!crackAllOpen && anotherLive(best) && bestV < 1f - 1e-6f
                    && optionUnsafe(outs, span.get(best), me, opp)) {
                if (firstConf == null) {
                    firstBest = best;
                    firstBestV = bestV;
                    firstConf = conf;
                }
                SolverStats.CRACK_LOOP_EARLY.incrementAndGet();
                SolverStats.CRACKBACK_DROPPED.incrementAndGet();
                why.append("crackback-early;");
                opts.drop(best);
                continue;
            }
            if (!restPlansByOpt.isEmpty()) {
                final int before = best;
                best = deepen(combat, opp, outs, span, legal, conf, best, Math.max(4, perOption));
                bestV = conf[best];
                if (best != before) {
                    SolverStats.DEEP_CHANGED.incrementAndGet();
                    why.append("deepen;");
                }
            }
            if (lazyOn && lazyOpts.containsKey(legal.get(best))) {
                SolverStats.LAZY_SITE.incrementAndGet(1);
                materialize(combat, opp, outs, span, legal, best);
                continue;
            }
            if (firstConf == null) {
                firstBest = best;
                firstBestV = bestV;
                firstConf = conf;
            }
            // *** TERMINAL IS TERMINAL. *** An option whose minimax value is a won game wins against every kept
            // response, so no crack-back ever comes; its responses are not checked, because a response the
            // valuation settled without rolling would be judged on the overlay, which cannot see the trigger
            // that makes it lethal.
            if (crackAllOpen || bestV >= 1f - 1e-6f || !optionUnsafe(outs, span.get(best), me, opp)) {
                break;
            }
            if (!anotherLive(best)) {
                // Every option is open to a lethal crack-back: nothing left to protect, so the solver's own pick.
                SolverStats.CRACKBACK_ALL_UNSAFE.incrementAndGet();
                opts.restore(saved);
                if (lazyTricks) {
                    // the saved lists hold the outcomes as enumerated: each one resolved since is its leaf now
                    for (int i = 0; i < outs.size(); i++) {
                        final CombatOverlay lf = leafOf.get(outs.get(i));
                        if (lf != null) {
                            outs.set(i, lf);
                        }
                    }
                }
                if (lazyOn) {
                    for (int i = 0; i < legal.size(); i++) {
                        final List<CombatOverlay> full = lazyFull.get(legal.get(i));
                        if (full != null) {
                            replaceOption(outs, span, i, full);
                        }
                    }
                }
                best = firstBest;
                bestV = firstBestV;
                conf = firstConf;
                break;
            }
            SolverStats.CRACKBACK_DROPPED.incrementAndGet();
            why.append("crackback;");
            opts.drop(best);
        }
        // *** THE SEARCH'S PICK STANDS. *** No rule after the search re-picks on a board the search did not value: a
        // "throw" or a "forced chump" read on the trickless board is something else in the worlds where they hold a trick,
        // and the attack read has already priced those. The free planeswalker kill is the one rule left, and it takes
        // an option only where the kill is free in every world the read plays (walkerKillFreeInWorlds).
        // While a bloodthirst creature this declaration can cast waits for damage, the outcome values carry the
        // counters' worth, and a free walker kill would send away the damage that turns them on: the rule stands down.
        final boolean btPending = bloodthirstPending();
        if (btPending) {
            Bloodthirst.WALKER_RULE_OFF.incrementAndGet();
        }
        if (span.size() > 1 && anotherLive(best) && !btPending) {
            final List<GameEntity> walkers = walkerTargets(combat);
            boolean pickHits = false;
            for (Card a : legal.get(best)) {
                pickHits |= targetOf(legal.get(best), a, opp) != opp;
            }
            if (!walkers.isEmpty() && !pickHits && exactOption(outs, span.get(best), 1f - 1e-6f)[0] < 1f - 1e-6f) {
                // only options that send someone at a planeswalker are looked at (and enumerated)
                final Alt a = bestAlternative(combat, opp, outs, span, legal, conf, best, false,
                        i -> {
                            for (Card x : legal.get(i)) {
                                if (targetOf(legal.get(i), x, opp) != opp) {
                                    return false;
                                }
                            }
                            return true;
                        }, 5,
                        (i, o) -> killsWalkerFree(outs, span.get(i), walkers) && !optionUnsafe(outs, span.get(i), me, opp)
                                && walkerKillFreeInWorlds(i, walkers, outs, span, legal, combat, opp));
                if (a != null) {
                    SolverStats.WALKER_KILL_CHANGED.incrementAndGet();
                    why.append("walker-kill;");
                    conf[a.i()] = a.v();
                    best = a.i();
                    bestV = a.v();
                }
            }
        }
        recordWorst(outs, span, legal);
        // The diagnostics below read every response's value: beside the search, on a resolved copy (besideBegin). A
        // lazily enumerated option shows the one response it was searched with.
        if (!SolverDiagnostics.STATS_PATH.isEmpty() && opts.stOpt != null && opts.stOpt.size() == legal.size()) {
            final Beside bs = besideBegin();
            try {
                statsRows(outs, span, legal, best, p.nEligible(), p.nClasses(), p.nOptions(), opp);
            } catch (RuntimeException e) {
                besideFailed("solverstats", e);
            } finally {
                besideEnd(bs);
            }
            opts.stOpt = null;
        }
        if ((!SolverDiagnostics.DECLOG.isEmpty() || DecisionRecord.Notes.on()) && opts.stPlans != null
                && opts.stPlans.size() == legal.size() && agent != null) {
            final Beside bs = besideBegin();
            try {
                declogRows(outs, span, legal, best, conf, opp);
            } catch (RuntimeException e) {
                besideFailed("solverdeclog", e);
            } finally {
                besideEnd(bs);
            }
        }
        if (AzFlags.on("solveroptturn") && me.getGame().getPhaseHandler().getTurn() == AzFlags.traceTurn("solveroptturn")) {
            final Beside bs = besideBegin();
            try {
                optTurnRows(outs, span, legal, opp);
            } catch (RuntimeException e) {
                besideFailed("solveroptturn", e);
            } finally {
                besideEnd(bs);
            }
        }
        if (SolverDiagnostics.DECL_LOG.getAndDecrement() > 0) {
            final StringBuilder atk = new StringBuilder();
            for (Card a : legal.get(best)) {
                final GameEntity t = targetOf(legal.get(best), a, opp);
                atk.append(a.getName()).append(' ').append(a.getNetPower()).append('/')
                        .append(a.getNetToughness()).append(t != opp ? " -> " + t.getName() : "").append("; ");
            }
            System.out.printf("DECL attack turn %d: %d options, %d states, best %+.4f | %s%n",
                    me.getGame().getPhaseHandler().getTurn(), p.nOptions(), outs.size(), bestV,
                    atk.length() == 0 ? "(no attack)" : atk);
        }
        if (crackLazy && agent != null && !dry && legal.size() > 1) {
            liveRunnerUp(conf, best);                      // the runner-up the agent records is never an open option
        }
        final Tail tailNow = new Tail(legal, conf, best, bestV, origIdx, nAll, outs, span, opp,
                forge.util.MyRandom.getRandom(), lazyTricks, why.length() == 0 ? "value" : why.toString(), readPick);
        if (deferTail) {
            tail = tailNow;                            // the declaration is made later, from here (commitAttack)
            lastAttackValue = conf != null && best < conf.length ? conf[best] : bestV;
            return true;
        }
        return finishAttack(combat, tailNow, attackDecl);
    }

    /** -Daz.trace=solverstats: one row per attack option (beside the search: see besideBegin). */
    private void statsRows(List<CombatOverlay> outs0, List<int[]> span, List<List<Card>> legal, int best, int nEligible,
                           int nClasses, int nOptions, Player opp) {
        final List<CombatOverlay> outs = resolvedCopy(outs0);
        final long decl = SolverDiagnostics.STATS_DECL.incrementAndGet();
        final boolean sample = decl % 25 == 0;
        final int n = legal.size();
        final float[] worstV = new float[n];
        final int[] argmin = new int[n];
        for (int i = 0; i < n; i++) {
            final int[] sp = span.get(i);
            final float[] vv = value(outs.subList(sp[0], sp[0] + sp[1]));
            worstV[i] = Float.POSITIVE_INFINITY;
            for (int k = 0; k < vv.length; k++) {
                if (vv[k] < worstV[i]) {
                    worstV[i] = vv[k];
                    argmin[i] = k;
                }
            }
        }
        final Map<Set<Integer>, Integer> bySet = new HashMap<>();
        for (int i = 0; i < n; i++) {
            if (plain(legal.get(i))) {
                final Set<Integer> ids = new HashSet<>();
                for (Card a : legal.get(i)) {
                    ids.add(a.getId());
                }
                bySet.put(ids, i);
            }
        }
        for (int i = 0; i < n; i++) {
            final List<Card> atk = legal.get(i);
            int dominated = 0;
            final StringBuilder eaten = new StringBuilder();
            for (Map.Entry<Card, Set<Integer>> e : opts.stEaters.get(i).entrySet()) {
                eaten.append(e.getKey().getName()).append(';');
                if (dominated == 1 || !plain(atk)) {
                    continue;
                }
                final Set<Integer> rest = new HashSet<>();
                for (Card a : atk) {
                    if (!a.equals(e.getKey())) {
                        rest.add(a.getId());
                    }
                }
                final Integer j = bySet.get(rest);
                if (j == null || opts.stPlans.get(j).isEmpty()) {
                    continue;
                }
                final List<Card[]> rstar = opts.stPlans.get(j).get(Math.min(argmin[j], opts.stPlans.get(j).size() - 1));
                final Set<Integer> used = new HashSet<>();
                for (Card[] pr : rstar) {
                    used.add(pr[1].getId());
                }
                for (int b : e.getValue()) {
                    if (!used.contains(b)) {
                        dominated = 1;
                        break;
                    }
                }
            }
            final StringBuilder names = new StringBuilder();
            for (Card a : atk) {
                names.append(a.getName()).append('+');
            }
            final StringBuilder respText = new StringBuilder();
            if (sample) {
                final int[] sp = span.get(i);
                final float[] vv = value(outs.subList(sp[0], sp[0] + sp[1]));
                for (int k = 0; k < opts.stPlans.get(i).size() && k < vv.length; k++) {
                    respText.append(String.format("[%+.3f] ", vv[k])).append(plansText(opts.stPlans.get(i).get(k)))
                            .append(" | ");
                }
            }
            final int[] st = opts.stOpt.get(i);
            SolverDiagnostics.statsRow("A\t" + decl + "\t" + me.getGame().getPhaseHandler().getTurn() + "\t" + me.getLife() + "\t"
                    + opp.getLife() + "\t" + nEligible + "\t" + nClasses + "\t" + nOptions + "\t"
                    + n + "\t" + i + "\t" + (names.length() == 0 ? "(none)" : names) + "\t" + st[0] + "\t" + st[1]
                    + "\t" + (st[1] > 0 && st[0] >= st[1] ? 1 : 0) + "\t" + st[2] + "\t" + st[3] + "\t"
                    + String.format("%.4f", worstV[i]) + "\t" + (i == best ? 1 : 0) + "\t" + eaten + "\t" + dominated
                    + "\t" + respText);
        }
    }

    /**
     * -Daz.trace=solverdeclog: one row per attack option, each response with its value and where it came from (beside the
     * search: see besideBegin). Values are the overlay's, or the rollout the search made; a response the search left
     * unrolled says so.
     */
    private void declogRows(List<CombatOverlay> outs0, List<int[]> span, List<List<Card>> legal, int best, float[] conf,
                            Player opp) {
        final List<CombatOverlay> outs = resolvedCopy(outs0);
        final int turnNow = me.getGame().getPhaseHandler().getTurn();
        for (int i = 0; i < legal.size(); i++) {
            final int[] sp = span.get(i);
            final List<CombatOverlay> ro = outs.subList(sp[0], sp[0] + sp[1]);
            final float[] ovv = overlayValues(ro);          // no roll: overlay values of what was enumerated
            final StringBuilder rs = new StringBuilder();
            for (int k = 0; k < ro.size(); k++) {
                final CombatOverlay o = ro.get(k);
                String src;
                float v = ovv[k];
                if (gated(o)) {
                    final Float r = rollMemo.get(o.rollKey);
                    if (r == null) {
                        src = "unrolled:" + o.rollReason;
                    } else {
                        v = r;
                        src = (probeSettled.contains(o.rollKey) ? "probe" : "rolled") + ":" + o.rollReason;
                    }
                } else {
                    src = "overlay";
                }
                final String plan = k < opts.stPlans.get(i).size() ? plansText(opts.stPlans.get(i).get(k)) : "?";
                rs.append(Float.isInfinite(v) ? "[ruled out" : String.format("[%+.3f", v)).append(' ').append(src)
                        .append("] ").append(plan).append(" | ");
            }
            final StringBuilder names = new StringBuilder();
            for (Card a : legal.get(i)) {
                names.append(a.getName()).append('+');
            }
            SolverDiagnostics.declogRow(agent.gameId() + "\t" + ctl.seatIndex() + "\t" + turnNow + "\t" + me.getLife() + "\t"
                    + opp.getLife() + "\t" + i + "\t" + (names.length() == 0 ? "(none)" : names) + "\t"
                    + String.format("%.4f", conf[i]) + "\t" + (i == best ? 1 : 0) + "\t" + ro.size() + "\t" + rs);
        }
    }

    /**
     * -Daz.trace=solveroptturn: every attack option of turn N with its minimax value, to compare two solvers on the SAME
     * position: did the other one's pick get a worse value here, or was it never enumerated? Beside the search (see
     * besideBegin): every response is resolved and valued, rollouts included, and none of it reaches the search.
     */
    private void optTurnRows(List<CombatOverlay> outs0, List<int[]> span, List<List<Card>> legal, Player opp) {
        final List<CombatOverlay> outs = resolvedCopy(outs0);
        for (int i = 0; i < legal.size(); i++) {
            final int[] sp = span.get(i);
            float worst = Float.POSITIVE_INFINITY;
            final float[] vv = value(outs.subList(sp[0], sp[0] + sp[1]));
            for (float x2 : vv) {
                worst = Math.min(worst, x2);
            }
            final StringBuilder nm = new StringBuilder();
            for (Card a2 : legal.get(i)) {
                final GameEntity t2 = targetOf(legal.get(i), a2, opp);
                nm.append(a2.getName()).append(t2 != opp ? "->" + t2.getName() : "").append('+');
            }
            System.out.printf("OPT turn %d: %+.4f over %d responses | %s%n",
                    me.getGame().getPhaseHandler().getTurn(), worst, sp[1],
                    nm.length() == 0 ? "(none)" : nm);
            // -Daz.solveroptresp=1 with it: each response's value, the defender's life in its overlay, whether
            // the value came from the engine (and why it was sent there), and whether our pumps made it lethal
            if (AzFlags.on("solveroptresp")) {
                for (int k = 0; k < sp[1]; k++) {
                    final CombatOverlay ro = outs.get(sp[0] + k);
                    final Float rolled = ro.rollKey == null ? null : rollMemo.get(ro.rollKey);
                    // the response's blocks and who dies in it, by name and id
                    final StringBuilder dead = new StringBuilder();
                    for (int id : ro.gone) {
                        final Card gc = me.getGame().findById(id);
                        dead.append(gc == null ? "#" + id : gc.getName() + "#" + id).append(' ');
                    }
                    System.out.printf("   RESP %d: %+.4f  opp life %s  my life %s  %s%s%s | blocks %s | dead %s| tricks %s / %s%n", k,
                            vv[k], ro.life.getOrDefault(opp, opp.getLife()), ro.life.getOrDefault(me, me.getLife()),
                            ro.rollKey == null ? "overlay" : "gated(" + ro.rollReason + ", " + ro.rollCause + ")",
                            rolled == null ? "" : String.format(" rolled %+.4f", rolled),
                            ro.pumpLethal ? " PUMP-LETHAL" : "", ro.plan == null ? "-" : plansText(ro.plan), dead,
                            ro.trickOurs == null ? "-" : ro.trickOurs.describe(),
                            ro.trickTheirs == null ? "-" : ro.trickTheirs.describe());
                }
            }
        }
    }


    /** Where a declaration's search ends and its side effects begin: everything the rest of the declaration reads. */
    private record Tail(List<List<Card>> legal, float[] conf, int best, float bestV, List<Integer> origIdx, int nAll,
                        List<CombatOverlay> outs, List<int[]> span, Player opp, java.util.Random rng, boolean lazy,
                        String why, ReadPick read) {
    }

    /** A deferred search's tail (searchRoot's branches): kept until commitAttack, or dropped with the branch. */
    private boolean deferTail;
    private Tail tail;
    /** The defender's strongest responses this search found, per attack set: a root's nothing branch hands them to its
     *  siblings as theirs to try first (rootWitness). */
    private final Map<Set<Integer>, List<List<int[]>>> deferredWorst = new HashMap<>();

    /**
     * The declaration from where its search ended: the replay's choice between the best option and the runner-up, the
     * crack-back plan, the attackers on the live combat, the attack triggers' answers, the record for training.
     */
    private boolean finishAttack(Combat combat, Tail tl, int attackDecl) {
        final List<List<Card>> legal = tl.legal();
        final float[] conf = tl.conf();
        final List<Integer> origIdx = tl.origIdx();
        final int nAll = tl.nAll();
        final List<CombatOverlay> outs = tl.outs();
        final List<int[]> span = tl.span();
        final Player opp = tl.opp();
        final float bestV = tl.bestV();
        int best = tl.best();
        {
            if (origIdx.size() == legal.size() && legal.size() != nAll) {
                final float[] confAll = new float[nAll];
                java.util.Arrays.fill(confAll, Float.NEGATIVE_INFINITY);   // a dropped option is never the runner-up
                for (int i = 0; i < origIdx.size(); i++) {
                    confAll[origIdx.get(i)] = conf[i];
                }
                final int pickAll = chooseWithAgent(true, origIdx.get(best), bestV, confAll, nAll);
                final int at = origIdx.indexOf(pickAll);
                best = at >= 0 ? at : best;
            } else {
                best = chooseWithAgent(true, best, bestV, conf, legal.size());
            }
            if (tl.read() != null && !dry && best == tl.best()) {
                best = drawRead(tl.read(), legal, best, opp);
            }
            lastAttackValue = conf != null && best < conf.length ? conf[best] : bestV;
            lastChosenOuts = outs;
            lastChosenSpan = span.get(best);
            if (!SolverDiagnostics.UNTAP_PROBE.isEmpty() && !dry && agent != null) {
                final Beside bs = besideBegin();
                try {
                    untapProbe(resolvedCopy(outs), span.get(best), legal.get(best), opp);
                } catch (RuntimeException e) {
                    besideFailed("untapprobe", e);
                } finally {
                    besideEnd(bs);
                }
            }
            if (TapEngineProbe.on() && !dry && agent != null && !inverted) {
                final Beside bs = besideBegin();
                try {
                    TapEngineProbe.probe(ctl, agent, me.getGame(), me, opp, legal, conf, best,
                            best == tl.best() ? tl.why() : tl.why() + "replay;");
                } catch (RuntimeException e) {
                    besideFailed("tapprobe", e);
                } finally {
                    besideEnd(bs);
                }
            }
            final boolean cracked = !dry && !Ablation.off(Ablation.Part.CRACKBACK, ctl.seatIndex());
            if (cracked) {
                ctl.solverMemo.crackPlan = crackPlanFor(outs, span.get(best), opp);
            }
            boolean atWalker = false;
            for (Card a : legal.get(best)) {
                final GameEntity t = targetOf(legal.get(best), a, opp);
                atWalker |= t != opp;
                combat.addAttacker(a, t);
            }
            if (!dry) {
                final Map<Integer, Boolean> answers = triggerAnswers(legal.get(best));
                ctl.stageAttackTriggers(answers, optionTrigX.getOrDefault(legal.get(best), Map.of()));
                ctl.stageAttackSacrifices(sacrifices(legal.get(best)));
                final Map<Integer, Integer> aims = triggerTargets(legal.get(best));
                ctl.stageAttackTriggerTargets(aims);
                if (agent != null) {
                    agent.logAttack(attackDecl, cracked, ctl.solverMemo.crackPlan, answers, sacrifices(legal.get(best)),
                            optionTrigX.getOrDefault(legal.get(best), Map.of()), aims);
                }
                if (optionPays.get(legal.get(best)) != null) {
                    SolverStats.TRIGGER_PAY_PICKS.incrementAndGet();
                }
            }
            if (atWalker) {
                SolverStats.WALKER_PICKS.incrementAndGet();
            }
            return true;
        }
    }

    /**
     * *** THE DECLARATION A PRE-COMBAT ROOT ALREADY SEARCHED. *** Declares, on the live combat, the attack this deferred
     * search found ({@link #searchRoot}'s winning branch), continuing from where the search stopped: on its own generator,
     * with its own lazy trick games and outcomes, so the declaration is the one a search made now would make. The line
     * (PreCombat.Line) checks first that the board is the one searched. False if it could not be made: the caller then
     * searches afresh.
     */
    boolean commitAttack(Combat combat) {
        final Tail t = tail;
        if (t == null) {
            return false;
        }
        tail = null;
        final Game game = me.getGame();
        dry = false;
        deferTail = false;
        lazyTricks = t.lazy();
        game.azSuppressCombatView++;
        try {
            return isolatedWith(t.rng(), () -> {
                try {
                    final int attackDecl = agent != null ? agent.nextAttackDecl() : -1;
                    final boolean ok = finishAttack(combat, t, attackDecl);
                    if (ok) {
                        final Set<Integer> ids = new HashSet<>();
                        for (Card a : combat.getAttackers()) {
                            if (me.equals(a.getController())) {
                                ids.add(a.getId());
                            }
                        }
                        ctl.solverMemo.lastAttack = ids;
                        ctl.solverMemo.lastAttackBoard = attackBoard;
                    }
                    SolverStats.COMMITTED.incrementAndGet();
                    return ok;
                } catch (RuntimeException e) {
                    Failures.rethrowRetired(e);
                    Failures.fail("CombatSolver.commitAttack", e);
                    SolverStats.ERRORS.incrementAndGet();
                    SolverStats.FAIL_KINDS.record("commit: " + e.getClass().getSimpleName() + ": " + e.getMessage(), e);
                    for (Card a : new ArrayList<>(combat.getAttackers())) {
                        if (me.equals(a.getController())) {
                            combat.removeFromCombat(a);
                        }
                    }
                    return false;
                }
            });
        } finally {
            pending.clear();
            leafOf.clear();
            lazyTricks = false;
            game.azSuppressCombatView--;
            game.updateCombatForView();
        }
    }

    /** The value of the attack the last declaration picked (commitAttack's audit). */
    float lastAttackValue() {
        return lastAttackValue;
    }

    // ================================================================== enumeration

    /** Attack options: every count vector over the structural classes (capped). */
    /**
     * The attack counts tried for a class of {@code n} identical creatures. *** COARSE FOR BIG CLASSES: 0, 1, 2,
     * half, all but one, all. *** Every count 0..n made a 20-token class 21 options on its own, the product over
     * classes hit MAX_ATTACKS, and the break below then gave every LATER class only "none" -- while each option
     * paid a full defender-response search. Token stalls spent most of their time here.
     */
    static int[] attackCounts(int n) {
        if (n <= 3) {
            final int[] all = new int[n + 1];
            for (int k = 0; k <= n; k++) {
                all[k] = k;
            }
            return all;
        }
        return java.util.stream.IntStream.of(0, 1, 2, n / 2, n - 1, n).distinct().sorted().toArray();
    }

    /**
     * The solver's pick, offered to the agent so a ROLLOUT REPLAY can take the runner-up instead.
     *
     * <p>Combat is declared by the solver, not the policy, so it never reached the corpus and the rollouts could
     * never test one of these choices -- which left the value head that RANKS them trained only on the outcomes of
     * spell rows (memory combat-is-absent-from-the-deviations). A base game records (chosen, runner-up) with both
     * values; a replay forces the runner-up at one declaration, and the pair measures that one ranking decision
     * with the deal luck cancelled by the pairing.
     *
     * <p>The option INDEX names a plan across the pair: a replay is the same game from the same seed up to the
     * deviation, so enumeration reaches the identical option list in the identical order.
     */
    private int chooseWithAgent(boolean attack, int best, float bestV, float[] conf, int nOptions) {
        if (agent == null || nOptions <= 1 || dry) {
            return best;                                   // a dry search declares nothing: nothing to record
        }
        int second = -1;
        float secondV = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < conf.length; i++) {
            if (i != best && conf[i] > secondV) {
                secondV = conf[i];
                second = i;
            }
        }
        // The DECLARING SEAT, without which the pair has no sign: the solver declares for both seats, so
        // "the runner-up won" is only meaningful relative to whoever made the choice.
        // The TURN of the declaration, without which a graded label cannot be aligned: the advantage at horizon
        // H is the declaring seat's value H turns after THIS point, in the base game and in the replay.
        return agent.combatChoice(attack, ctl.seatIndex(), best, second, bestV, secondV, nOptions,
                me.getGame().getPhaseHandler().getTurn());
    }

    private static List<List<Card>> attackOptions(List<List<Card>> classes) {
        List<List<Card>> out = new ArrayList<>();
        out.add(new ArrayList<>());
        for (List<Card> cls : classes) {
            final List<List<Card>> next = new ArrayList<>();
            for (List<Card> base : out) {
                for (int k : attackCounts(cls.size())) {
                    final List<Card> o = new ArrayList<>(base);
                    o.addAll(cls.subList(0, k));
                    next.add(o);
                    if (next.size() >= MAX_ATTACKS) {
                        break;
                    }
                }
                if (next.size() >= MAX_ATTACKS) {
                    break;
                }
            }
            out = next;
        }
        return out;
    }

    /**
     * The attack options that send some attackers at a planeswalker or battle, by option list (identity). An option
     * absent here, like every attacker absent from its map, attacks the defending player.
     */
    private final Map<List<Card>, Map<Card, GameEntity>> optionTargets = new java.util.IdentityHashMap<>();

    /**
     * *** AN OPTIONAL ATTACK TRIGGER WITH A COST IS PART OF THE ATTACK. *** Frenzied Goblin's "you may pay {R}: target
     * creature can't block" was answered by Forge's AI on the copies the attack was valued on and by the net live, while
     * the after-block pumps were planned on the same red mana: a copy whose Goblin paid found the last pump unpayable.
     * Each attack whose creatures have such triggers is offered once declining them all (the option itself) and once per
     * set of them paid (a new list object: this map is by identity, as optionTargets), the payment reserved before the
     * tricks are planned, and the answer staged for the copies and for the live trigger. The trigger's target is still its
     * decider's (Forge's AI on a copy, the net live).
     */
    private final Map<List<Card>, Set<Card>> optionPays = new java.util.IdentityHashMap<>();
    /** Per option: the X each X attack trigger it pays is paid at, by card id (triggerUses). */
    private final Map<List<Card>, Map<Integer, Integer>> optionTrigX = new java.util.IdentityHashMap<>();
    private Map<Integer, Integer> currentX = Map.of();
    /** The pays of the option now in the combat (set by {@link #declareOption}); empty for none or a block. */
    private Set<Card> currentPays = Set.of();
    static final int TRIGGER_PAY_MAX = 3;
    static final int TRIGGER_PAY_OPTS = 64;

    /**
     * Per option: the creature each attacker's sacrifice attack trigger is paid with ({@link #attackTriggerSac}), by card
     * id, attacker to fodder; an option paying none has no entry. A variant of its base option, as a mana payment is
     * (optionPays holds the payer too).
     */
    private final Map<List<Card>, Map<Integer, Integer>> optionSac = new java.util.IdentityHashMap<>();
    /** The option now in the combat's sacrifices, attacker to fodder; empty for none or a block. */
    private Map<Integer, Integer> currentSac = Map.of();
    /** Fodder tried per sacrifice attack trigger at most (weakest first). */
    static final int SAC_FODDER_MAX = 2;

    /**
     * *** THE ATTACKERS THIS OPTION MAKES UNBLOCKABLE. *** (Vampire Gourmand: "you may sacrifice another creature; if you
     * do, draw a card and this creature can't be blocked this turn".) A "can't be blocked" its own attack trigger grants
     * is real only once the trigger resolves, so the board the search reads does not carry it; every question of the
     * search about who may block whom asks {@link #canBlockNow}, which refuses any blocker of these. Set per option by
     * {@link #declareOption} while declaring our attack, empty otherwise. One thread's search at a time.
     */
    private static final ThreadLocal<Set<Integer>> UNBLOCKABLE = ThreadLocal.withInitial(Set::of);

    /** canBlockNow(attacker, blocker, combat), refusing every blocker of an attacker this option makes
     *  unblockable ({@link #UNBLOCKABLE}). */
    static boolean canBlockNow(Card attacker, Card blocker, Combat combat) {
        final Set<Integer> u = UNBLOCKABLE.get();
        return (u.isEmpty() || !u.contains(attacker.getId())) && CombatUtil.canBlock(attacker, blocker, combat);
    }

    /** CombatUtil.canBlock(attacker, blocker), as {@link #canBlockNow}. */
    static boolean canBlockNow(Card attacker, Card blocker) {
        final Set<Integer> u = UNBLOCKABLE.get();
        return (u.isEmpty() || !u.contains(attacker.getId())) && CombatUtil.canBlock(attacker, blocker);
    }

    /** Can {@code a} be blocked at all here, as CombatUtil.canBeBlocked, refusing it while this option makes it
     *  unblockable ({@link #UNBLOCKABLE}). */
    static boolean canBeBlockedNow(Card a, List<Card> blockers, Combat combat) {
        final Set<Integer> u = UNBLOCKABLE.get();
        return (u.isEmpty() || !u.contains(a.getId())) && CombatUtil.canBeBlocked(a, blockers, combat);
    }

    /** {sa, its sacrifice part, whether it makes its host unblockable}: {@link #attackTriggerSac}. */
    record SacTrigger(forge.game.spellability.SpellAbility sa, forge.game.cost.CostSacrifice part, boolean unblockable) {
    }

    /**
     * {@code a}'s optional "whenever this attacks, you may sacrifice another creature" trigger (Vampire Gourmand), or null:
     * an Attacks trigger of its own whose ability is an AB$ whose whole cost is the sacrifice of ONE other permanent
     * (never itself, never mana: a mana cost is {@link #attackTriggerCost}'s). {@code unblockable}: the ability's chain
     * makes its own host unblockable this turn (an Effect remembering it with a static "can't be blocked by" naming no
     * blocker), which the search lays as {@link #UNBLOCKABLE}.
     */
    static SacTrigger attackTriggerSac(Card a) {
        try {
            for (forge.game.trigger.Trigger t : a.getTriggers()) {
                if (t.getMode() != forge.game.trigger.TriggerType.Attacks || !"Card.Self".equals(t.getParam("ValidCard"))) {
                    continue;
                }
                final String exec = t.getParam("Execute");
                final String script = exec == null ? null : a.getSVar(exec);
                if (script == null || !script.startsWith("AB$") || !script.contains("Cost$")) {
                    continue;
                }
                final forge.game.spellability.SpellAbility sa = t.ensureAbility();
                if (sa == null || sa.getPayCosts() == null || sa.getPayCosts().getCostParts().size() != 1
                        || !(sa.getPayCosts().getCostParts().get(0) instanceof forge.game.cost.CostSacrifice cs)
                        || cs.payCostFromSource() || !"1".equals(cs.getAmount())) {
                    continue;
                }
                boolean unblockable = false;
                for (forge.game.spellability.SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                    if (x.getApi() != forge.game.ability.ApiType.Effect || !"Self".equals(x.getParam("RememberObjects"))
                            || !x.hasParam("StaticAbilities")) {
                        continue;
                    }
                    for (String n : x.getParam("StaticAbilities").split(",")) {
                        final String st = String.valueOf(a.getSVar(n.trim()));
                        if (st.contains("Mode$ CantBlockBy") && st.contains("ValidAttacker$ Card.IsRemembered")
                                && !st.contains("ValidBlocker")) {
                            unblockable = true;
                        }
                    }
                }
                return new SacTrigger(sa, cs, unblockable);
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.attackTriggerSac", e);
        }
        return null;
    }

    /** Does {@code a} have an optional attack trigger whose answer an option stages: paid in mana or by a sacrifice? */
    static boolean optionalAttackTrigger(Card a) {
        return attackTriggerCost(a) != null || attackTriggerSac(a) != null;
    }

    /** Diagnostics: each attacker's attack requirements, and the declaration Forge's own constraint solver accepts. */
    private static String azRequirements(Combat combat) {
        try {
            final forge.game.combat.AttackConstraints ac = new forge.game.combat.AttackConstraints(combat);
            final StringBuilder sb = new StringBuilder();
            for (Map.Entry<Card, forge.game.combat.AttackRequirement> e : ac.getRequirements().entrySet()) {
                if (e.getValue().hasRequirement()) {
                    sb.append(e.getKey()).append(" causes ").append(e.getValue().getCausesToAttack().keySet())
                            .append(" by defender ").append(e.getValue().getSortedRequirements()).append("; ");
                }
            }
            sb.append("Forge's legal declaration ").append(ac.getLegalAttackers());
            return sb.toString();
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.azRequirements", e);
            return "unreadable: " + e;
        }
    }

    /**
     * *** WHEN A REQUIREMENT BINDS, THE DECLARATION FORGE'S RULES DEMAND IS AN OPTION. *** Gideon Jura's "creatures that
     * player controls attack Gideon Jura if able" (or a creature that attacks each combat if able) makes every declaration
     * that breaks a requirement it could keep illegal. The generated options are capped and need not contain the one
     * that keeps them all (eight creatures all at Gideon), and then none was legal and the attack fell to Forge's AI.
     * Forge's own constraint solver (AttackConstraints.getLegalAttackers, what validateAttackers measures against) gives
     * that declaration: it is added, with its planeswalker targets, whenever any attacker has a requirement.
     */
    private List<List<Card>> withRequiredAttack(List<List<Card>> options, Combat combat, Player opp) {
        try {
            final forge.game.combat.AttackConstraints ac = new forge.game.combat.AttackConstraints(combat);
            boolean binds = false;
            for (forge.game.combat.AttackRequirement r : ac.getRequirements().values()) {
                binds |= r.hasRequirement();
            }
            if (!binds) {
                return options;
            }
            final Map<Card, GameEntity> decl = ac.getLegalAttackers().getLeft();
            if (decl == null || decl.isEmpty()) {
                return options;
            }
            final List<Card> opt = new ArrayList<>(decl.keySet());
            final Map<Card, GameEntity> targets = new HashMap<>();
            for (Map.Entry<Card, GameEntity> e : decl.entrySet()) {
                if (e.getValue() != opp) {
                    targets.put(e.getKey(), e.getValue());
                }
            }
            if (targets.isEmpty()) {
                final Set<Card> want = new HashSet<>(opt);
                for (List<Card> o : options) {
                    if (plain(o) && o.size() == want.size() && want.containsAll(o)) {
                        return options;                     // already offered as it is
                    }
                }
            } else {
                optionTargets.put(opt, targets);
            }
            final List<List<Card>> out = new ArrayList<>(options);
            out.add(opt);
            SolverStats.REQUIRED_ATTACK_OPTIONS.incrementAndGet();
            return out;
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("CombatSolver.withRequiredAttack", e);
            SolverStats.FAIL_KINDS.record("required attack: " + e.getClass().getSimpleName() + ": " + e.getMessage(), e);
            return options;
        }
    }

    /** An option keyed by its attacker set alone: no planeswalker targets, no trigger payments, no trigger targets. */
    private boolean plain(List<Card> o) {
        return optionTargets.get(o) == null && optionPays.get(o) == null && optionTrig.get(o) == null;
    }

    private void declareOption(Combat combat, List<Card> atk, Player opp) {
        for (Card a : atk) {
            combat.addAttacker(a, targetOf(atk, a, opp));
        }
        currentPays = optionPays.getOrDefault(atk, Set.of());
        currentSac = optionSac.getOrDefault(atk, Map.of());
        if (currentSac.isEmpty()) {
            UNBLOCKABLE.set(Set.of());
        } else {
            final Set<Integer> u = new HashSet<>();
            for (Card a : atk) {
                final SacTrigger st = currentSac.containsKey(a.getId()) ? attackTriggerSac(a) : null;
                if (st != null && st.unblockable()) {
                    u.add(a.getId());
                }
            }
            UNBLOCKABLE.set(u);
        }
        currentX = optionTrigX.getOrDefault(atk, Map.of());
        currentTrig = optionTrig.getOrDefault(atk, Map.of());
        attackPumpMemo.clear();                            // a targeted pump follows the option's targets
        // *** AN OPTION'S TRIGGER BOARD STARTS FROM THE PRE-COMBAT BOARD, NEVER FROM THE LAST OPTION'S. *** trigState lays
        // the targets through the leaf, whose outcome starts from currentTrigState when one is set: left as the previous
        // option's, each option's board carried every earlier option's trigger effects (life lost, creatures tapped).
        currentTrigState = null;
        final TrigState st = currentTrig.isEmpty() ? null
                : trigStates.computeIfAbsent(atk, k -> trigState(currentTrig, currentX));
        currentTrigState = st;
    }

    // ================================================================== attack triggers' targets
    //
    // *** WHAT AN ATTACK TRIGGER AIMS AT IS PART OF THE ATTACK. *** A creature's "whenever this attacks, tap target
    // permanent" (Frost Titan) resolves after attackers are declared and before blocks, so its target decides which
    // blocks there are. Each target the filter keeps (ExternalController's target rules, a land only when nothing else)
    // makes its own option. A target the trick model reads (a tap, a kill, a bounce, a blink, a pin:
    // CombatTricks.preCombat) is laid in the option's overlay as a pre-combat set is laid under the whole search --
    // the creature out of the defender's blockers, every outcome starting from the board it leaves -- and its attacker
    // sends nothing to the engine for it. Any other target is played by the copies, which take the option's target
    // (RolloutController.TRIGGER_TARGETS) instead of Forge's AI's. Live, the declared option's targets are staged and
    // the trigger takes them (ExternalController.stageAttackTriggerTargets), so the target played is the one valued.

    /** Per option: the target of each of its attackers' targeted attack trigger. */
    private final Map<List<Card>, Map<Card, GameEntity>> optionTrig = new java.util.IdentityHashMap<>();
    /** The option now in the combat: its attackers' trigger targets, and what the overlay makes of them. */
    private Map<Card, GameEntity> currentTrig = Map.of();
    private TrigState currentTrigState;
    private final Map<List<Card>, TrigState> trigStates = new java.util.IdentityHashMap<>();

    /**
     * An option's modelled trigger targets: the board every outcome of it starts from (the pre-combat set's, if any,
     * with the triggers' effects laid on it), the creatures they take out of the block, and the attackers whose trigger
     * that covers.
     */
    private record TrigState(CombatOverlay base, Set<Integer> out, Set<Integer> modelled) {
    }

    /** The option now in the combat's trigger targets, by attacker id (an outcome's, for its copies). */
    private Map<Integer, Integer> triggerTargetsNow() {
        final Map<Integer, Integer> m = new HashMap<>();
        for (Map.Entry<Card, GameEntity> e : currentTrig.entrySet()) {
            m.put(e.getKey().getId(), entityKey(e.getValue()));
        }
        return m;
    }

    static final int TRIGGER_TARGET_OPTS = 64;

    /** The attack trigger of {@code a} whose single target an option can carry, or null (see withTriggerTargets). */
    static forge.game.spellability.SpellAbility targetedAttackTrigger(Card a) {
        try {
            forge.game.trigger.Trigger found = null;
            for (forge.game.trigger.Trigger t : a.getTriggers()) {
                if (t.getMode() != forge.game.trigger.TriggerType.Attacks || !"Card.Self".equals(t.getParam("ValidCard"))) {
                    continue;
                }
                if (found != null) {
                    return null;                       // two attack triggers: neither is the option's alone
                }
                found = t;
            }
            if (found == null || found.hasParam("OptionalDecider")) {
                return null;                           // a "may" is answered when it triggers, its target with it
            }
            final forge.game.spellability.SpellAbility sa = found.ensureAbility();
            if (sa == null || !sa.usesTargeting() || sa.getMinTargets() != 1 || sa.getMaxTargets() != 1) {
                return null;
            }
            for (forge.game.spellability.SpellAbility x = sa.getSubAbility(); x != null; x = x.getSubAbility()) {
                if (x.usesTargeting()) {
                    return null;                       // a second targeted link: chosen after this one
                }
            }
            return sa;
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.targetedAttackTrigger", e);
            return null;
        }
    }

    /** A permanent's one "whenever you attack, target creature you control ..." pump trigger (TriggerClass.TargetedPump). */
    private record HostPump(forge.game.trigger.Trigger t, TriggerClass.TargetedPump tp) {
    }

    private final Map<Integer, java.util.Optional<HostPump>> hostPumps = new HashMap<>();

    /** {@code c}'s targeted attack pump, or null: none, or two (neither is the option's alone). Per card. */
    private HostPump hostPump(Card c) {
        return hostPumps.computeIfAbsent(c.getId(), k -> {
            HostPump found = null;
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                final TriggerClass.TargetedPump tp = TriggerClass.targetedAttackPump(c, t);
                if (tp != null) {
                    if (found != null) {
                        return java.util.Optional.empty();
                    }
                    found = new HostPump(t, tp);
                }
            }
            return java.util.Optional.ofNullable(found);
        }).orElse(null);
    }

    /** Does this attack set off {@code hp} (its count of attackers of its kind)? */
    private static boolean hostPumpFires(HostPump hp, List<Card> atk) {
        int n = 0;
        for (Card a : atk) {
            n += hp.tp().validAttackers() == null || hp.t().matchesValidParam("ValidAttackers", a) ? 1 : 0;
        }
        final String[] at = amountTest(hp.tp().amount());
        return n > 0 && (hp.tp().amount() == null
                || (at != null && forge.util.Expressions.compare(n, at[0], Integer.parseInt(at[1]))));
    }

    /** {@code options}, each with a targeted attack trigger among its attackers replaced by one variant per target. */
    private List<List<Card>> withTriggerTargets(List<List<Card>> options) {
        List<List<Card>> out = null;
        int extra = 0;
        for (int oi = 0; oi < options.size(); oi++) {
            final List<Card> o = options.get(oi);
            final Set<Card> pays = optionPays.getOrDefault(o, Set.of());
            final List<Card> aimers = new ArrayList<>();
            final List<List<GameEntity>> cands = new ArrayList<>();
            for (Card a : o) {
                final forge.game.spellability.SpellAbility sa = targetedAttackTrigger(a);
                if (sa == null || (attackTriggerCost(a) != null && !pays.contains(a))) {
                    continue;                          // no target, or an optional payment declined: nothing aimed
                }
                sa.setActivatingPlayer(me);
                final List<GameEntity> c = ExternalController.targetRules(ctl, sa,
                        ExternalDecisionSupport.filterTargetCandidates(sa, sa.getTargetRestrictions()), true);
                if (!c.isEmpty()) {
                    aimers.add(a);
                    cands.add(c);
                }
            }
            // a permanent's "whenever you attack, target creature you control ..." pump: aimed at one of the attackers
            for (Card c : me.getGame().getCardsIn(ZoneType.Battlefield)) {
                final HostPump hp = me.equals(c.getController()) ? hostPump(c) : null;
                if (hp == null || aimers.contains(c) || !hostPumpFires(hp, o)) {
                    continue;
                }
                final forge.game.spellability.SpellAbility sa = hp.t().ensureAbility();
                if (sa == null || sa.getTargetRestrictions() == null) {
                    continue;
                }
                sa.setActivatingPlayer(me);
                final List<GameEntity> cand = new ArrayList<>();
                for (GameEntity e : ExternalController.targetRules(ctl, sa,
                        ExternalDecisionSupport.filterTargetCandidates(sa, sa.getTargetRestrictions()), true)) {
                    if (e instanceof Card x && o.contains(x)) {
                        cand.add(e);
                    }
                }
                if (!cand.isEmpty()) {
                    aimers.add(c);
                    cands.add(cand);
                }
            }
            if (aimers.isEmpty()) {
                continue;
            }
            if (out == null) {
                out = new ArrayList<>(options.subList(0, oi));
            }
            // every combination of the aimers' targets, while the cap allows; the option without targets is gone
            final List<Map<Card, GameEntity>> combos = new ArrayList<>();
            combos.add(new java.util.LinkedHashMap<>());
            for (int j = 0; j < aimers.size(); j++) {
                final List<Map<Card, GameEntity>> next = new ArrayList<>();
                for (Map<Card, GameEntity> m : combos) {
                    for (GameEntity t : cands.get(j)) {
                        final Map<Card, GameEntity> m2 = new java.util.LinkedHashMap<>(m);
                        m2.put(aimers.get(j), t);
                        next.add(m2);
                    }
                }
                combos.clear();
                combos.addAll(next);
            }
            int made = 0;
            final Map<Integer, Integer> baseX = optionTrigX.get(o);
            for (Map<Card, GameEntity> m : combos) {
                for (Map<Integer, Integer> xm : trigXChoices(baseX, m)) {
                    if (made > 0 && extra >= TRIGGER_TARGET_OPTS) {
                        break;
                    }
                    final List<Card> v = made == 0 ? o : new ArrayList<>(o);
                    if (v != o) {
                        final Map<Card, GameEntity> t = optionTargets.get(o);
                        if (t != null) {
                            optionTargets.put(v, t);
                        }
                        if (optionPays.get(o) != null) {
                            optionPays.put(v, optionPays.get(o));
                        }
                        if (optionSac.get(o) != null) {
                            optionSac.put(v, optionSac.get(o));
                        }
                        extra++;
                    }
                    if (xm != null) {
                        optionTrigX.put(v, xm);
                    }
                    optionTrig.put(v, m);
                    out.add(v);
                    made++;
                }
            }
        }
        if (out == null) {
            return options;
        }
        SolverStats.TRIGGER_TARGET_OPTIONS.addAndGet(extra);
        return out;
    }

    /**
     * *** AN X ATTACK TRIGGER'S X IS THE SEARCH'S, PER TARGET. *** (Flameblast Dragon: "you may pay {X}{R}; X damage to any
     * target".) The option's paid X is the most its sources pay ({@link #triggerUses}); per target: at a creature, the
     * least X that kills it (never extra for a creature, CombatTricks.leastKillingX); at a player, one option per X from 1
     * to the most -- more face damage against more mana left, the search's choice; at anything else, the most. The X
     * maps to stage, one per variant; {@code [baseX]} when the option has no X trigger aimed.
     */
    private List<Map<Integer, Integer>> trigXChoices(Map<Integer, Integer> baseX, Map<Card, GameEntity> targets) {
        final List<Map<Integer, Integer>> out = new ArrayList<>();
        if (baseX == null || baseX.isEmpty()) {
            out.add(baseX);
            return out;
        }
        for (Map.Entry<Card, GameEntity> e : targets.entrySet()) {
            final Integer most = baseX.get(e.getKey().getId());
            if (most == null || most < 1) {
                continue;
            }
            final forge.game.spellability.SpellAbility sa = targetedAttackTrigger(e.getKey());
            if (sa == null) {
                break;
            }
            if (e.getValue() instanceof Card c && c.isCreature()) {
                final Map<Integer, Integer> m = new HashMap<>(baseX);
                m.put(e.getKey().getId(), CombatTricks.leastKillingX(sa, List.of(c), 1, most));
                out.add(m);
                return out;
            }
            if (e.getValue() instanceof Player) {
                for (int x = 1; x <= most; x++) {
                    final Map<Integer, Integer> m = new HashMap<>(baseX);
                    m.put(e.getKey().getId(), x);
                    out.add(m);
                }
                return out;
            }
            break;
        }
        out.add(baseX);
        return out;
    }

    /** What the overlay makes of an option's trigger targets (see TrigState); null fields when none is modelled. */
    private TrigState trigState(Map<Card, GameEntity> targets) {
        return trigState(targets, Map.of());
    }

    /** {@link #trigState} with each X trigger read at the X its option pays ({@code xs}, by attacker id). */
    private TrigState trigState(Map<Card, GameEntity> targets, Map<Integer, Integer> xs) {
        final CombatTricks.Sel set = new CombatTricks.Sel();
        final Set<Integer> modelled = new HashSet<>();
        for (Map.Entry<Card, GameEntity> e : targets.entrySet()) {
            if (hostPump(e.getKey()) != null) {
                continue;                                  // a pump on an attacker: in its predictions (attackPump)
            }
            final forge.game.spellability.SpellAbility sa = targetedAttackTrigger(e.getKey());
            final Integer x = xs.get(e.getKey().getId());
            // a creature as the trick model reads it; a player of the other side as its share of damage (CombatTricks.FACE)
            final CombatTricks.Tpl tp = sa == null ? null
                    : e.getValue() instanceof Card c
                    ? CombatTricks.preCombat(sa, c, e.getKey().getController(), x == null ? -2 : x, 1)
                    : e.getValue() instanceof Player pl && !pl.equals(e.getKey().getController())
                    ? CombatTricks.faceAt(sa, e.getKey(), pl, x == null ? -1 : x) : null;
            if (tp == null) {
                continue;
            }
            set.tpls.add(tp);
            set.counts.add(1);
            modelled.add(e.getKey().getId());
        }
        if (modelled.isEmpty()) {
            return new TrigState(null, Set.of(), Set.of());
        }
        SolverStats.TRIGGER_TARGETS_MODELLED.incrementAndGet();
        // the pre-combat set, if any, laid with them on its caster's side (on an inverted root, the other player's)
        final CombatTricks.Sel theirs = new CombatTricks.Sel();
        if (pre != null && !pre.tpls.isEmpty()) {
            final CombatTricks.Sel to = me.equals(pre.tpls.get(0).host.getController()) ? set : theirs;
            for (int i = 0; i < pre.tpls.size(); i++) {
                to.tpls.add(pre.tpls.get(i));
                to.counts.add(pre.counts.get(i));
            }
            to.paidBy = pre.paidBy;
            to.plans = pre.plans;
        }
        final CombatOverlay b;
        combatChanged();
        try {
            b = leaf(new Combat(me), List.of(), set, theirs);
        } finally {
            combatChanged();
        }
        if (inverted) {
            b.hand.put(me, new ArrayList<>());
        }
        final Set<Integer> out = new HashSet<>(preOut);
        out.addAll(b.gone);
        out.addAll(b.bounced);
        out.addAll(b.exiledFromPlay);
        out.addAll(b.pinned);
        for (CombatTricks.Tpl t : set.tpls) {
            if (t.kind == CombatTricks.BLINK && t.target != null) {
                out.add(t.target.getId());
            }
        }
        for (Map.Entry<Integer, Boolean> e : b.tapped.entrySet()) {
            if (e.getValue()) {
                out.add(e.getKey());
            }
        }
        return new TrigState(b, out, modelled);
    }

    /** By attacker id: what the chosen option's attack triggers aim at, a player as -(seat + 1). */
    private Map<Integer, Integer> triggerTargets(List<Card> atk) {
        final Map<Integer, Integer> m = new HashMap<>();
        for (Map.Entry<Card, GameEntity> e : optionTrig.getOrDefault(atk, Map.of()).entrySet()) {
            m.put(e.getKey().getId(), entityKey(e.getValue()));
        }
        return m;
    }

    /** A target as one int that a copy can resolve: a card by id, a player as -(seat + 1). */
    static int entityKey(GameEntity t) {
        return t instanceof Player p ? -(p.getGame().getRegisteredPlayers().indexOf(p) + 1) : t.getId();
    }

    /** {@code a}'s optional, paid "whenever this attacks" trigger's ability (what its payment is ranked for), or null. */
    static forge.game.spellability.SpellAbility attackTriggerAbility(Card a) {
        try {
            for (forge.game.trigger.Trigger t : a.getTriggers()) {
                if (t.getMode() == forge.game.trigger.TriggerType.Attacks && "Card.Self".equals(t.getParam("ValidCard"))
                        && attackTriggerCost(a) != null) {
                    return t.ensureAbility();
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatSolver.attackTriggerAbility", ignored);
            // a trigger this cannot read is left to its decider
        }
        return null;
    }

    /** The mana cost ([generic, W, U, B, R, G]) of {@code a}'s optional, paid "whenever this attacks" trigger, or null. */
    static List<int[]> attackTriggerCost(Card a) {
        try {
            for (forge.game.trigger.Trigger t : a.getTriggers()) {
                // *** THE COST MUST BE THE SCRIPT'S. *** A triggered ability with no Cost$ reports its host's mana cost
                // as its own: Goblin Guide's reveal read as "you may pay {R}", Sidisi's mill as {1}{B}{G}{U}, and their
                // attacks were offered paying them. A trigger whose ability is an AB$ with a Cost$ is optional however
                // it is written (Forge asks confirmTrigger for it): OptionalDecider, or "you may pay" as the cost (Alesha).
                if (t.getMode() != forge.game.trigger.TriggerType.Attacks
                        || !"Card.Self".equals(t.getParam("ValidCard"))) {
                    continue;
                }
                final String exec = t.getParam("Execute");
                final String script = exec == null ? null : a.getSVar(exec);
                if (script == null || !script.startsWith("AB$") || !script.contains("Cost$")) {
                    continue;
                }
                final forge.game.spellability.SpellAbility sa = t.ensureAbility();
                if (sa == null || sa.getPayCosts() == null || sa.getPayCosts().hasNoManaCost()
                        || !sa.getPayCosts().isOnlyManaCost()) {
                    continue;
                }
                final forge.card.mana.ManaCost mc = sa.getPayCosts().getTotalMana();
                if (mc.countX() > 0) {
                    // an X cost (Flameblast Dragon's {X}{R}): its choices at X 0; the X it is paid at is the search's
                    // (triggerUses), never Forge's
                    sa.setActivatingPlayer(a.getController());
                    return CombatTricks.costChoices(CombatTricks.dueAtX(sa, 0));
                }
                return CombatTricks.costChoices(mc);
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatSolver.attackTriggerCost", ignored);
            // a trigger this cannot read is left to its decider
        }
        return null;
    }

    /**
     * *** THE PAYMENTS OF A SET OF PAID ATTACK TRIGGERS, AN X ONE AT ITS X. *** Plain triggers at their own cost; an X
     * trigger (at most one per set) at {@code known}'s X for it when given, else at the most X the sources the plain
     * ones leave can pay (ManaPlans.maxPayableXFrom: closed form on those sources). Its X goes into {@code xOut}. Null
     * when the set cannot be paid, or an X trigger would be paid at X below 1 (paying {R} for nothing).
     */
    static List<CombatTricks.Use> triggerUses(java.util.Collection<Card> pays, List<CombatTricks.Source> src, Player me,
                                              Map<Integer, Integer> known, Map<Integer, Integer> xOut) {
        final List<CombatTricks.Use> plain = new ArrayList<>();
        Card xCard = null;
        for (Card a : pays) {
            final forge.game.spellability.SpellAbility tsa = attackTriggerAbility(a);
            if (tsa == null) {
                continue;
            }
            if (tsa.getPayCosts().getTotalMana().countX() > 0) {
                if (xCard != null) {
                    return null;                       // two X triggers: not modelled together
                }
                xCard = a;
            } else {
                plain.add(new CombatTricks.Use(tsa, null, 1));
            }
        }
        if (xCard == null) {
            return plain;
        }
        final forge.game.spellability.SpellAbility xsa = attackTriggerAbility(xCard);
        xsa.setActivatingPlayer(me);
        Integer x = known == null ? null : known.get(xCard.getId());
        if (x == null) {
            final List<Card> paid = CombatTricks.paySet(plain, src, null);
            if (paid == null) {
                return null;
            }
            final Set<Integer> left = new HashSet<>();
            for (CombatTricks.Source s : src) {
                if (!s.tapOnly() && !paid.contains(s.card())) {
                    left.add(s.card().getId());
                }
            }
            final List<ManaPlans.Source> free = new ArrayList<>();
            for (ManaPlans.Source s : ManaPlans.payableSources(me)) {
                if (s.card != null && left.contains(s.card.getId())) {
                    free.add(s);
                }
            }
            x = ManaPlans.maxPayableXFrom(xsa, me, free);
        }
        if (x == null || x < 1) {
            return null;
        }
        final List<CombatTricks.Use> out = new ArrayList<>(plain);
        out.add(new CombatTricks.Use(xsa, CombatTricks.dueAtX(xsa, x), 1));
        if (xOut != null) {
            xOut.put(xCard.getId(), x);
        }
        return out;
    }

    /** {@code options}, then each one's variants paying some of its creatures' optional attack triggers. */
    private List<List<Card>> withTriggerPays(List<List<Card>> options) {
        List<List<Card>> out = null;
        int extra = 0;
        for (List<Card> o : options) {
            final List<Card> payers = new ArrayList<>();
            final List<List<int[]>> costs = new ArrayList<>();
            for (Card a : o) {
                final List<int[]> c = attackTriggerCost(a);
                if (c != null && payers.size() < TRIGGER_PAY_MAX) {
                    payers.add(a);
                    costs.add(c);
                }
            }
            if (payers.isEmpty()) {
                continue;
            }
            final Set<Integer> tapped = new HashSet<>();
            for (Card a : o) {
                if (!a.hasKeyword(Keyword.VIGILANCE)) {
                    tapped.add(a.getId());
                }
            }
            final List<CombatTricks.Source> src = sourcesOf(me, tapped);
            for (int mask = 1; mask < (1 << payers.size()) && extra < TRIGGER_PAY_OPTS; mask++) {
                final Set<Card> pays = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                for (int j = 0; j < payers.size(); j++) {
                    if ((mask & (1 << j)) != 0) {
                        pays.add(payers.get(j));
                    }
                }
                final Map<Integer, Integer> xs = new HashMap<>();
                // paid as the attack's triggers resolve, in the declare-attackers step
                final boolean payable = paidIn(CombatSolver::attackStep, () -> {
                    final List<CombatTricks.Use> parts = triggerUses(pays, src, me, null, xs);
                    return parts != null && CombatTricks.paySet(parts, src, null) != null;
                });
                if (!payable) {
                    continue;                              // the board cannot pay these together
                }
                final List<Card> v = new ArrayList<>(o);
                final Map<Card, GameEntity> t = optionTargets.get(o);
                if (t != null) {
                    optionTargets.put(v, t);
                }
                optionPays.put(v, pays);
                if (!xs.isEmpty()) {
                    optionTrigX.put(v, xs);
                }
                if (out == null) {
                    out = new ArrayList<>(options);
                }
                out.add(v);
                extra++;
            }
        }
        // *** A SACRIFICE ATTACK TRIGGER IS PAID BY ONE CREATURE OR NOT AT ALL. *** Each option holding one is offered
        // declining it (the option itself) and paying it with each of up to SAC_FODDER_MAX creatures of ours that are
        // not attacking, weakest first (a creature in the attack dies as the attack begins and deals nothing: not
        // offered). One sacrifice per option.
        final int before = out == null ? options.size() : out.size();
        for (List<Card> o : new ArrayList<>(out == null ? options : out)) {
            if (extra >= TRIGGER_PAY_OPTS || optionSac.get(o) != null) {
                continue;
            }
            for (Card a : o) {
                final SacTrigger st = attackTriggerSac(a);
                if (st == null) {
                    continue;
                }
                st.sa().setActivatingPlayer(me);
                final List<Card> fodder = new ArrayList<>();
                for (Card f : forge.game.card.CardLists.getValidCards(me.getCardsIn(ZoneType.Battlefield),
                        st.part().getType().split(";"), me, a, st.sa())) {
                    if (f != a && !o.contains(f)) {
                        fodder.add(f);
                    }
                }
                fodder.sort(Comparator.comparingInt((Card f) -> f.isCreature()
                        ? forge.ai.ComputerUtilCard.evaluateCreature(f) : 0).thenComparingInt(Card::getId));
                for (int i = 0; i < Math.min(SAC_FODDER_MAX, fodder.size()) && extra < TRIGGER_PAY_OPTS; i++) {
                    final List<Card> v = new ArrayList<>(o);
                    final Map<Card, GameEntity> t = optionTargets.get(o);
                    if (t != null) {
                        optionTargets.put(v, t);
                    }
                    final Set<Card> pays = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                    pays.addAll(optionPays.getOrDefault(o, Set.of()));
                    pays.add(a);
                    optionPays.put(v, pays);
                    if (optionTrigX.get(o) != null) {
                        optionTrigX.put(v, optionTrigX.get(o));
                    }
                    optionSac.put(v, Map.of(a.getId(), fodder.get(i).getId()));
                    if (out == null) {
                        out = new ArrayList<>(options);
                    }
                    out.add(v);
                    extra++;
                }
                break;                                     // one sacrifice trigger per option
            }
        }
        SolverStats.TRIGGER_SAC_OPTIONS.addAndGet((out == null ? options.size() : out.size()) - before);
        SolverStats.TRIGGER_PAY_OPTIONS.addAndGet(extra);
        return out == null ? options : out;
    }

    /** What the chosen option sacrifices to its attack triggers, attacker to fodder (by card id). */
    Map<Integer, Integer> sacrifices(List<Card> atk) {
        return optionSac.getOrDefault(atk, Map.of());
    }

    /** What the chosen option answers each of its creatures' optional attack triggers, by card id. */
    private Map<Integer, Boolean> triggerAnswers(List<Card> atk) {
        final Map<Integer, Boolean> m = new HashMap<>();
        final Set<Card> pays = optionPays.getOrDefault(atk, Set.of());
        for (Card a : atk) {
            if (optionalAttackTrigger(a)) {
                m.put(a.getId(), pays.contains(a));
            }
        }
        return m;
    }

    /** What attacker {@code a} of option {@code atk} attacks: a planeswalker/battle it was sent at, or {@code opp}. */
    private GameEntity targetOf(List<Card> atk, Card a, Player opp) {
        final Map<Card, GameEntity> m = optionTargets.get(atk);
        return m == null ? opp : m.getOrDefault(a, opp);
    }

    /** The planeswalkers and battles this combat may attack, in id order (a replay must enumerate the same list). */
    private static List<GameEntity> walkerTargets(Combat combat) {
        final List<GameEntity> out = new ArrayList<>();
        for (GameEntity d : combat.getDefenders()) {
            if (d instanceof Card) {
                out.add(d);
            }
        }
        out.sort(Comparator.comparingInt(GameEntity::getId));
        return out;
    }

    /**
     * {@code base} (the player-only options, unchanged and first, so their indices do not move), then the same attacks
     * with some of their creatures sent at a planeswalker or battle instead: every split of each option's attackers
     * between the player and the targets, fewest redirected first, then by base option, capped at
     * {@link #WALKER_OPTS}. Identical creatures are split by count, like the base options (a coarse count for a big
     * class, {@link #attackCounts}); a creature that cannot attack a target is never sent there. Fewest-first because
     * the cap must keep the plain alternatives -- this creature at the planeswalker, the rest as they were -- before
     * the exotic ones.
     */
    private List<List<Card>> withWalkerTargets(List<List<Card>> base, List<List<Card>> classes, List<GameEntity> walkers) {
        final Map<Card, Integer> classOf = new HashMap<>();
        for (int c = 0; c < classes.size(); c++) {
            for (Card x : classes.get(c)) {
                classOf.put(x, c);
            }
        }
        final Map<Long, Boolean> canHit = new HashMap<>();
        final List<List<Card>> out = new ArrayList<>(base);
        int maxR = 0;
        for (List<Card> atk : base) {
            maxR = Math.max(maxR, atk.size());
        }
        for (int r = 1; r <= maxR && out.size() - base.size() < WALKER_OPTS; r++) {
            for (List<Card> atk : base) {
                if (atk.size() < r || out.size() - base.size() >= WALKER_OPTS) {
                    continue;
                }
                // this option's attackers by class, in the option's own order (cheapest first within a class)
                final List<List<Card>> byClass = new ArrayList<>();
                final List<Integer> cls = new ArrayList<>();
                for (Card x : atk) {
                    final int c = classOf.get(x);
                    if (cls.isEmpty() || cls.get(cls.size() - 1) != c) {
                        cls.add(c);
                        byClass.add(new ArrayList<>());
                    }
                    byClass.get(byClass.size() - 1).add(x);
                }
                splitToWalkers(atk, byClass, 0, 0, 0, r, walkers, new HashMap<>(), canHit, out, base.size());
            }
        }
        return out;
    }

    /**
     * Every assignment of exactly {@code left} more of {@code atk}'s attackers to targets, from class {@code ci},
     * target {@code wi}, {@code used} members of that class already sent; each completed one appended to {@code out}.
     */
    private void splitToWalkers(List<Card> atk, List<List<Card>> byClass, int ci, int wi, int used, int left,
                                List<GameEntity> walkers, Map<Card, GameEntity> cur, Map<Long, Boolean> canHit,
                                List<List<Card>> out, int nBase) {
        if (out.size() - nBase >= WALKER_OPTS) {
            return;
        }
        if (left == 0) {
            final List<Card> opt = new ArrayList<>(atk);        // a new list object: the target map is by identity
            optionTargets.put(opt, new HashMap<>(cur));
            out.add(opt);
            return;
        }
        if (ci == byClass.size()) {
            return;
        }
        if (wi == walkers.size()) {
            splitToWalkers(atk, byClass, ci + 1, 0, 0, left, walkers, cur, canHit, out, nBase);
            return;
        }
        final List<Card> cl = byClass.get(ci);
        final GameEntity w = walkers.get(wi);
        final int room = Math.min(left, cl.size() - used);
        // j = 0 first: this target takes none of this class
        splitToWalkers(atk, byClass, ci, wi + 1, used, left, walkers, cur, canHit, out, nBase);
        for (int j : attackCounts(cl.size())) {
            if (j <= 0 || j > room) {
                continue;
            }
            boolean ok = true;
            for (int t = used; t < used + j && ok; t++) {
                final Card x = cl.get(t);
                ok = canHit.computeIfAbsent(((long) x.getId() << 32) | (w.getId() & 0xffffffffL),
                        k -> CombatUtil.canAttack(x, w));
            }
            if (!ok) {
                continue;
            }
            for (int t = used; t < used + j; t++) {
                cur.put(cl.get(t), w);
            }
            splitToWalkers(atk, byClass, ci, wi + 1, used + j, left - j, walkers, cur, canHit, out, nBase);
            for (int t = used; t < used + j; t++) {
                cur.remove(cl.get(t));
            }
        }
    }

    /**
     * One per-attacker blocking option: the class(es) of blockers it uses. A double block is one option per outcome;
     * {@code alts} holds the other class pairs with that outcome, next cheapest first, only in a pre-combat root's shared
     * walk ({@link #rawWalk}), where a branch that empties the cheapest pair's class takes the next.
     */
    private record Option(List<List<Card>> slots, List<List<List<Card>>> alts, boolean dbl) {
        Option(List<List<Card>> slots) {
            this(slots, List.of(), false);
        }
    }

    // ================================================================== ranked responses: best first

    /**
     * What a block-plan search walks: its attacker order, each attacker's options, the walk's symmetry rule for
     * identical attackers, the lethal collapse's life bound and the eat-first plan (null when there is none).
     */
    private record BlockSpace(List<Card> order, Map<Card, List<Option>> opts, boolean[] sameAsPrev, Player defender,
                              int life, List<Card[]> eat) {}

    /** One option's ranked responses as its caller keeps them. */
    private record Ranked(List<List<Card[]>> kept, int generated, boolean cut, List<List<Card[]>> restP,
                          List<CombatOverlay> restO, Map<List<Card[]>, CombatOverlay> built) {
        /** The ranking's outcome of a kept plan, or null where it composed none (a gang plan, a lone plan). */
        CombatOverlay builtOf(List<Card[]> p) {
            return built == null ? null : built.get(p);
        }
    }

    /**
     * The defender's responses to our attack option {@code atk}: the best {@code k} (with the eat plan and the trick
     * extras), how many plans the walk produced, and the rest for deepening.
     */
    private Ranked rankForOption(Combat combat, List<Card> atk, List<Card> blockers, int cap, int k) {
        List<List<Card[]>> plans;
        nodeCall = true;
        try {
            plans = blockPlansCapped(combat, atk, blockers, cap);
        } finally {
            nodeCall = false;
        }
        final int generated = plans.size();
        final List<List<Card[]>> restP = new ArrayList<>();
        final List<CombatOverlay> restO = new ArrayList<>();
        final Map<List<Card[]>, CombatOverlay> built = new java.util.IdentityHashMap<>();
        if (plans.size() > 1) {
            final List<Card[]> eatPlan = lastEatPlan;
            plans = pruneForDefender(combat, plans, Math.min(k, plans.size()), true, restP, restO, built);
            if (!restP.isEmpty()) {
                final int ei = eatPlan == null ? -1 : restP.indexOf(eatPlan);
                if (ei >= 0) {                     // the eat plan is kept below in any case
                    restP.remove(ei);
                    restO.remove(ei);
                }
            }
            if (eatPlan != null && !plans.contains(eatPlan)) {
                plans = new ArrayList<>(plans);
                plans.add(eatPlan);
            }
        }
        // appended: the first response, the option's bound, is unchanged
        final List<List<Card[]>> g = gangPlans(combat, atk, blockers, plans);
        if (!g.isEmpty()) {
            plans = new ArrayList<>(plans);
            plans.addAll(g);
        }
        return new Ranked(plans, generated, generated >= cap, restP, restO, built);
    }

    /** The most blockers a gang holds. */
    private static final int GANG_MAX = 8;
    /** How many of the defender's plans each gang is laid over. */
    private static final int GANG_BASES = 3;
    static final AtomicLong GANG_ATTACKERS = new AtomicLong();
    static final AtomicLong GANG_PLANS = new AtomicLong();

    static String gangReadout() {
        return String.format("  GANG BLOCKS: %,d attackers only a gang kills, %,d gang plans offered%n",
                GANG_ATTACKERS.get(), GANG_PLANS.get());
    }

    /**
     * *** A GANG BLOCK, WHERE NOTHING SMALLER KILLS. *** The walk gives an attacker at most two blockers, and a gang of
     * three or more is mostly dominated: where one or two blockers kill the attacker, a third saves none of them (the
     * attacker still assigns its damage) and only puts another body in reach. It is not dominated where no single or
     * double block kills (a big attacker among small creatures, a token swarm). So per such attacker -- none of its
     * possible blockers kills it alone, no deathtouch among them, and the two that deal the most do not kill it together
     * -- two gangs: the fewest bodies (most damage first until it dies) and the cheapest bodies (least valuable first
     * until it dies, then each member it does not need dropped), Forge's prediction deciding each. Each gang is laid over
     * the empty plan and the first {@link #GANG_BASES} of {@code bases} (for the opponent's responses their best first):
     * the gang's creatures leave whatever they blocked there, and the attacker's own blockers there are replaced.
     */
    private List<List<Card[]>> gangPlans(Combat combat, List<Card> attackers, List<Card> blockers,
                                         List<List<Card[]>> bases) {
        final List<List<Card[]>> out = new ArrayList<>();
        if (blockers.size() < 3) {
            return out;
        }
        final List<List<Card[]>> over = new ArrayList<>();
        over.add(List.of());
        for (List<Card[]> b : bases) {
            if (over.size() > GANG_BASES) {
                break;
            }
            if (!b.isEmpty()) {
                over.add(b);
            }
        }
        final Set<String> seen = new HashSet<>();
        for (Card a : attackers) {
            final List<Card> can = new ArrayList<>();
            boolean small = true;
            for (Card b : blockers) {
                if (canBlockNow(a, b, combat)) {
                    can.add(b);
                    small &= !b.hasKeyword(Keyword.DEATHTOUCH) && !band(combat, a, List.of(b)).aDies();
                }
            }
            if (!small || can.size() < 3 || !blockableWith(a, 3, combat)) {
                continue;
            }
            final List<Card> strong = new ArrayList<>(can);
            strong.sort(Comparator.<Card>comparingInt(x -> -CardStats.damage(x)).thenComparing(CHEAPEST));
            if (band(combat, a, strong.subList(0, 2)).aDies()) {
                continue;                                  // a double block kills it: the walk's own
            }
            final List<List<Card>> gangs = new ArrayList<>();
            final List<Card> fewest = killingPrefix(combat, a, strong);
            if (fewest != null) {
                gangs.add(fewest);
            }
            final List<Card> byValue = new ArrayList<>(can);
            byValue.sort(CHEAPEST);
            final List<Card> cheapest = killingPrefix(combat, a, byValue);
            if (cheapest != null) {
                final List<Card> byCostDesc = new ArrayList<>(cheapest);
                byCostDesc.sort(CHEAPEST.reversed());
                for (Card x : byCostDesc) {
                    if (cheapest.size() <= 3) {
                        break;
                    }
                    final List<Card> less = new ArrayList<>(cheapest);
                    less.remove(x);
                    if (band(combat, a, less).aDies()) {
                        cheapest.remove(x);                // a member it does not need
                    }
                }
                if (fewest == null || !new HashSet<>(fewest).equals(new HashSet<>(cheapest))) {
                    gangs.add(cheapest);
                }
            }
            if (gangs.isEmpty()) {
                continue;
            }
            GANG_ATTACKERS.incrementAndGet();
            for (List<Card> g : gangs) {
                if (!blockableWith(a, g.size(), combat)) {
                    continue;
                }
                for (List<Card[]> base : over) {
                    final List<Card[]> p = new ArrayList<>();
                    for (Card[] pr : base) {
                        if (pr[0] != a && !g.contains(pr[1])) {
                            p.add(pr);
                        }
                    }
                    for (Card x : g) {
                        p.add(new Card[]{a, x});
                    }
                    final StringBuilder k = new StringBuilder();
                    p.stream().map(pr -> pr[0].getId() + ">" + pr[1].getId()).sorted().forEach(x -> k.append(x).append(','));
                    if (seen.add(k.toString())) {
                        out.add(p);
                        GANG_PLANS.incrementAndGet();
                    }
                }
            }
        }
        return out;
    }

    /** The shortest prefix of {@code order}, three to {@link #GANG_MAX} long, that kills {@code a}; null if none does. */
    private List<Card> killingPrefix(Combat combat, Card a, List<Card> order) {
        for (int n = 3; n <= Math.min(GANG_MAX, order.size()); n++) {
            if (band(combat, a, order.subList(0, n)).aDies()) {
                return new ArrayList<>(order.subList(0, n));
            }
        }
        return null;
    }

    /**
     * Our own block plans, as declareBlocks keeps them: every plan the walk finds when they fit the valuation budget
     * (the walk's own order), else the best {@link #BUDGET} for us with the eat plan and the trick extras.
     */
    private List<List<Card[]>> rankOurBlocks(Combat combat, List<Card> attackers, List<Card> blockers) {
        final List<List<Card[]>> r = rankOurBlocks0(combat, attackers, blockers);
        final List<List<Card[]>> g = gangPlans(combat, attackers, blockers, r);
        if (g.isEmpty()) {
            return r;
        }
        final List<List<Card[]>> out = new ArrayList<>(r);
        out.addAll(g);
        return out;
    }

    private List<List<Card[]>> rankOurBlocks0(Combat combat, List<Card> attackers, List<Card> blockers) {
        final List<List<Card[]>> plans = blockPlans(combat, attackers, blockers);
        if (plans.size() >= MAX_PLANS) {
            dPlanCaps++;
        }
        if (plans.size() <= BUDGET) {
            return plans;
        }
        final List<Card[]> eatPlan = lastEatPlan;
        List<List<Card[]>> kept = pruneForDefender(combat, plans, BUDGET, false);
        if (eatPlan != null && !kept.contains(eatPlan)) {
            kept = new ArrayList<>(kept);
            kept.add(eatPlan);
        }
        return kept;
    }

    /**
     * Every block plan for {@code attackers} from {@code blockers} (the defender's creatures), as
     * lists of (attacker, blocker) pairs. Single blocks by outcome class, double blocks by
     * structural class; concrete creatures chosen cheapest-first. Includes the empty plan.
     */
    private List<List<Card[]>> blockPlansCapped(Combat combat, List<Card> attackers, List<Card> blockers, int cap) {
        planCap = cap;
        try {
            return blockPlans(combat, attackers, blockers);
        } finally {
            planCap = MAX_PLANS;
        }
    }

    /**
     * Block plans that Forge's declare-blockers step would let STAND. It removes a blocker that "can't block alone",
     * "can't block unless at least two other creatures block" or "can't block unless a creature with greater power
     * also blocks" when the rest of the block does not satisfy it -- so a plan breaking one of those is not the
     * combat that would happen, and valuing it ranked a block that cannot be made (Jackal Familiar blocking alone).
     * The plan without the offending blocker is enumerated in its own right.
     */
    private List<List<Card[]>> blockPlans(Combat combat, List<Card> attackers, List<Card> blockers) {
        final List<List<Card[]>> all = blockPlansRaw(combat, attackers, blockers);
        final List<List<Card[]>> out = new ArrayList<>(all.size());
        final Set<Integer> must = mustBlockIds(combat, attackers, blockers);
        // *** A PLAN MISSING A CREATURE THAT MUST BLOCK IS COMPLETED, NOT DROPPED. *** Six Spirit tokens all required to
        // block three attackers need gang blocks the per-attacker options never build (one or two blockers each), so every
        // enumerated plan missed some of them, all were dropped, the empty block was declared, Forge rejected it and the
        // block fell to Forge's AI. Each missing creature is added on an attacker it can block -- every choice while the
        // completions stay few, the first legal one beyond -- and the completed plan is judged like any other.
        final List<List<Card[]>> completed = new ArrayList<>();
        final Set<Object> seenPlans = new HashSet<>();
        for (List<Card[]> p : all) {
            if (must == null) {
                completed.add(p);
                continue;
            }
            final Set<Integer> used = new HashSet<>();
            for (Card[] pr : p) {
                used.add(pr[1].getId());
            }
            if (used.containsAll(must)) {
                completed.add(p);
                continue;
            }
            SolverStats.MUST_BLOCK_COMPLETED.incrementAndGet();
            if (p == lastEatPlan) {
                lastEatPlan = null;
            }
            final List<Card> missing = new ArrayList<>();
            for (Card b : blockers) {
                if (must.contains(b.getId()) && !used.contains(b.getId())) {
                    missing.add(b);
                }
            }
            List<List<Card[]>> partial = List.of(p);
            for (Card b : missing) {
                final List<Card> can = new ArrayList<>();
                for (Card a : attackers) {
                    if (canBlockNow(a, b, combat)) {
                        can.add(a);
                    }
                }
                if (can.isEmpty()) {
                    continue;                              // it cannot block any of them: no requirement to meet
                }
                final List<List<Card[]>> next = new ArrayList<>();
                for (List<Card[]> q : partial) {
                    for (Card a : can) {
                        if (next.size() >= MUST_BLOCK_COMPLETIONS && a != can.get(0)) {
                            continue;
                        }
                        final List<Card[]> r = new ArrayList<>(q);
                        r.add(new Card[]{a, b});
                        next.add(r);
                    }
                }
                partial = next;
            }
            for (List<Card[]> q : partial) {
                final StringBuilder key = new StringBuilder();
                q.stream().map(pr -> pr[0].getId() + ">" + pr[1].getId()).sorted().forEach(x -> key.append(x).append(','));
                if (seenPlans.add(key.toString())) {
                    completed.add(q);
                }
            }
        }
        for (List<Card[]> p : completed) {
            if (groupLegal(p) && blockTaxPayable(p)) {
                out.add(p);
            } else {
                SolverStats.ILLEGAL_PLANS.incrementAndGet();
                if (p == lastEatPlan) {
                    lastEatPlan = null;
                }
            }
        }
        return out.isEmpty() ? List.of(List.of()) : out;
    }

    /** The blockers that must block in this combat (a lure, "blocks each combat if able"), or null when none must. */
    private Set<Integer> mustBlockIds(Combat combat, List<Card> attackers, List<Card> blockers) {
        Set<Integer> must = null;
        for (Card b : blockers) {
            if (LureMemo.mustBlock(b, combat, () -> CombatUtil.mustBlockAnAttacker(b, combat, null))
                    || blocksEachCombat(b, combat, attackers)) {
                must = must == null ? new HashSet<>() : must;
                must.add(b.getId());
            }
        }
        return must;
    }

    /**
     * "CARDNAME blocks each combat if able", as CombatUtil.validateBlocks enforces it apart from lures: the creature must
     * block when some attacker could be blocked by it with no block cost (and, for an attacker needing several blockers,
     * could be blocked at all). Elvish Mystic under it was left out of the plans, and Forge rejected the declaration.
     */
    private static boolean blocksEachCombat(Card b, Combat combat, List<Card> attackers) {
        try {
            if (!forge.game.staticability.StaticAbilityMustBlock.blocksEachCombatIfAble(b)) {
                return false;
            }
            for (Card a : attackers) {
                if (CombatUtil.getBlockCost(b.getGame(), b, a) != null || !canBlockNow(a, b, combat)) {
                    continue;
                }
                if (CombatUtil.getMinNumBlockersForAttacker(a, b.getController()) > 1) {
                    final List<Card> possible = new ArrayList<>(b.getController().getCreaturesInPlay());
                    if (!canBeBlockedNow(a, possible, combat)) {
                        continue;
                    }
                }
                return true;
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatSolver.blocksEachCombat", ignored);
            // a requirement this cannot read is left to the validation
        }
        return false;
    }

    /**
     * Their pumps in the throw test: *** THE PUMP IS APPLIED BEFORE A THROW IS CALLED POINTLESS. *** "Nothing
     * changes in the race" was read on the combat as declared, so a Nantuko Husk's chump was dropped before it was ever
     * valued -- unblocked it dealt 2 into 5 life -- and only "no blocks" was left. Here, on {@code b}, the board without
     * the throw, the attacker left unblocked pumps as far as it can: when that reaches the defender's life, the throw is
     * what keeps the defender alive and is not pointless. The pump is an upper bound (every other creature of its
     * controller fodder, nothing excluded as dying), so it can only keep a plan for valuation, never drop one. Our
     * attacker's pump too, which the defender's plans face as our pumps.
     */
    private boolean pumpFinishes(Card a, Player defender, long[] b) {
        if (lifeGuarded(defender)
                || !pumper.computeIfAbsent(a, Lethal::canPump)) {
            return false;
        }
        final int life = (int) (defender.equals(me) ? b[3] : b[4]);
        return life > 0 && pumpUpper.computeIfAbsent(a.getId(), id -> afterBlocks(() -> Lethal.pumpTotal(a,
                a.getController(), Set.of(), Set.of(),
                Lethal.plannerRepeats(a.getController(), me.equals(a.getController()) ? ourReps : theirReps))))
                >= life;
    }

    /** Per declaration: {@link #pumpFinishes}'s bound on each attacker's pump, which no outcome changes. */
    private final Map<Integer, Integer> pumpUpper = new HashMap<>();

    /**
     * Does this plan throw material away for nothing (the throw prune)? For each attacker the band says survives a
     * block that kills a blocker, confirmed on the plan's own outcome, the plan is compared on the race with the same
     * plan minus that attacker's blockers. True when some such throw changes nothing in the race.
     */
    private boolean pointlessThrow(Combat combat, List<Card[]> plan, Player defender) {
        SolverStats.THROW_TESTED.incrementAndGet();
        final long t0 = System.nanoTime();
        try {
            return pointlessThrow0(combat, plan, defender);
        } finally {
            SolverStats.THROW_NS.addAndGet(System.nanoTime() - t0);
            dThrow += System.nanoTime() - t0;
            dThrowTests++;
        }
    }

    /**
     * The board a plan leaves, as the race reads it, composed from the memoised bands (no overlay): {goneMine,
     * tappedMine, goneTheirs, lifeMe, lifeOpp}. A creature a band kills stays if it is indestructible or regenerates
     * as the overlay would let it (ours only under autoregen; a regenerated creature of ours ends tapped). Attackers
     * of ours without vigilance end tapped. Damage through reaches the player it attacks; lifelink gains.
     */
    private long[] raceBoardOf(Combat combat, List<Card[]> plan, RaceBoard r) {
        final long t0 = System.nanoTime();
        try {
            if (!trickMode) {
                final long[] b = raceBoardInc(combat, plan, r);
                if (b != null) {
                    return b;
                }
                SolverStats.RACE_INC_FALLBACK.incrementAndGet();
            }
            return raceBoardOf0(combat, plan, r);
        } finally {
            SolverStats.THROW_COMPOSE_NS.addAndGet(System.nanoTime() - t0);
        }
    }

    private long[] raceBoardOf0(Combat combat, List<Card[]> plan, RaceBoard r) {
        final Map<Card, List<Card>> byA = new HashMap<>();
        for (Card[] pr : plan) {
            byA.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
        }
        final long[] b = new long[5];
        b[3] = me.getLife();
        b[4] = r.opp.getLife();
        for (int i = 0; i < r.mine.length; i++) {
            if (r.mine[i].isTapped()) {
                b[1] |= 1L << i;
            }
        }
        for (Card a : attackersNow(combat)) {
            final boolean ours = me.equals(a.getController());
            if (ours && !a.hasKeyword(Keyword.VIGILANCE)) {
                final int ia = r.indexMine(a);
                if (ia >= 0) {
                    b[1] |= 1L << ia;
                }
            }
            final GameEntity def = defenderOf(combat, a);
            final List<Card> bl = byA.get(a);
            int through;
            if (bl == null || bl.isEmpty()) {
                through = Math.max(0, unblocked(combat, a));
            } else {
                final Band bd = band(combat, a, bl);
                through = bd.through();
                for (Map.Entry<Player, Integer> ll : bd.blockerLifelink().entrySet()) {
                    b[me.equals(ll.getKey()) ? 3 : 4] += ll.getValue();
                }
                if (bd.aDies()) {
                    raceKill(b, a, r);
                }
                for (Card d : bd.deadBlockers()) {
                    raceKill(b, d, r);
                }
            }
            if (def instanceof Player && through > 0) {
                b[me.equals(def) ? 3 : 4] -= through;
                if (a.hasKeyword(Keyword.LIFELINK)) {
                    b[ours ? 3 : 4] += through;
                }
            }
        }
        return b;
    }


    /**
     * One blocked band's contribution {goneMine, tappedMine, goneTheirs, lifeMe, lifeOpp}, its lives as the difference
     * from the attacker unblocked; and whether the band can be a pointless throw ({@link #pointlessThrow0}'s tests on
     * the band: the attacker lives, a blocker dies, and no blocker's death is worth something).
     */
    private record IncGroup(long[] d, boolean throwCand) {}

    /** Per attacker index: {@link #pointlessThrow0}'s tests on the attacker alone, or null before first asked. */
    private Boolean[] incPre;

    private RaceBoard incR;
    private List<Card> incAtk;
    private long[] incBase;
    private long[][] incUnb;
    private Map<Long, IncGroup>[] incGroups;
    private long[] incMine;                               // per attacker index: the plan's blockers of ours
    private long[] incTheirs;                             // and of the opponent's, as race board masks

    private void incDrop() {
        incR = null;
        incAtk = null;
    }

    @SuppressWarnings("unchecked")
    private void incBuild(Combat combat, RaceBoard r, List<Card> atk) {
        final int n = atk.size();
        final long[] base = new long[5];
        base[3] = me.getLife();
        base[4] = r.opp.getLife();
        for (int i = 0; i < r.mine.length; i++) {
            if (r.mine[i].isTapped()) {
                base[1] |= 1L << i;
            }
        }
        final long[][] unb = new long[n][2];
        for (int k = 0; k < n; k++) {
            final Card a = atk.get(k);
            final boolean ours = me.equals(a.getController());
            if (ours && !a.hasKeyword(Keyword.VIGILANCE)) {
                final int ia = r.indexMine(a);
                if (ia >= 0) {
                    base[1] |= 1L << ia;
                }
            }
            final GameEntity def = defenderOf(combat, a);
            final int through = Math.max(0, unblocked(combat, a));
            if (def instanceof Player && through > 0) {
                unb[k][me.equals(def) ? 0 : 1] -= through;
                if (a.hasKeyword(Keyword.LIFELINK)) {
                    unb[k][ours ? 0 : 1] += through;
                }
            }
            base[3] += unb[k][0];
            base[4] += unb[k][1];
        }
        incBase = base;
        incUnb = unb;
        incGroups = new Map[n];
        incPre = new Boolean[n];
        incMine = new long[n];
        incTheirs = new long[n];
        incR = r;
        incAtk = atk;
    }

    private static int incIndex(List<Card> atk, Card a) {
        for (int k = 0; k < atk.size(); k++) {
            if (atk.get(k).getId() == a.getId()) {
                return k;
            }
        }
        return -1;
    }

    /** The plan's board composed from its groups; null when it cannot be composed that way. */
    private long[] raceBoardInc(Combat combat, List<Card[]> plan, RaceBoard r) {
        final List<Card> atk = attackersNow(combat);
        if (incR != r || incAtk != atk) {
            incBuild(combat, r, atk);
        }
        if (!incGroupMasks(atk, plan, r)) {
            return null;
        }
        final IncGroup[] gs = new IncGroup[atk.size()];
        for (int k = 0; k < gs.length; k++) {
            if ((incMine[k] | incTheirs[k]) != 0) {
                gs[k] = incGroup(combat, atk, plan, r, k);
            }
        }
        return incSum(gs, -1);
    }

    /** Fills {@link #incMine} / {@link #incTheirs} with the plan's blocker masks per attacker; false if not composable. */
    private boolean incGroupMasks(List<Card> atk, List<Card[]> plan, RaceBoard r) {
        java.util.Arrays.fill(incMine, 0L);
        java.util.Arrays.fill(incTheirs, 0L);
        for (Card[] pr : plan) {
            final int k = incIndex(atk, pr[0]);
            if (k < 0) {
                return false;
            }
            final boolean ours = me.equals(pr[1].getController());
            final int i = ours ? r.indexMine(pr[1]) : r.indexTheirs(pr[1]);
            if (i < 0) {
                return false;
            }
            if (ours) {
                incMine[k] |= 1L << i;
            } else {
                incTheirs[k] |= 1L << i;
            }
            if (incMine[k] != 0 && incTheirs[k] != 0) {
                return false;
            }
        }
        return true;
    }

    /** Attacker {@code k}'s group in the plan in hand ({@link #incGroupMasks}), composed on first sight. */
    private IncGroup incGroup(Combat combat, List<Card> atk, List<Card[]> plan, RaceBoard r, int k) {
        final boolean mineSide = incMine[k] != 0;
        final long key = mineSide ? ~incMine[k] : incTheirs[k];
        Map<Long, IncGroup> m = incGroups[k];
        if (m == null) {
            m = new HashMap<>();
            incGroups[k] = m;
        }
        final IncGroup hit = m.get(key);
        if (hit != null) {
            return hit;
        }
        SolverStats.RACE_INC_GROUPS.incrementAndGet();
        final Card a = atk.get(k);
        final List<Card> bl = new ArrayList<>();
        for (Card[] pr : plan) {
            if (pr[0].getId() == a.getId()) {
                bl.add(pr[1]);
            }
        }
        final boolean ours = me.equals(a.getController());
        final long[] d = new long[5];
        final Band bd = band(combat, a, bl);
        for (Map.Entry<Player, Integer> ll : bd.blockerLifelink().entrySet()) {
            d[me.equals(ll.getKey()) ? 3 : 4] += ll.getValue();
        }
        if (bd.aDies()) {
            raceKill(d, a, r);
        }
        for (Card dead : bd.deadBlockers()) {
            raceKill(d, dead, r);
        }
        final GameEntity def = defenderOf(combat, a);
        final int through = bd.through();
        if (def instanceof Player && through > 0) {
            d[me.equals(def) ? 3 : 4] -= through;
            if (a.hasKeyword(Keyword.LIFELINK)) {
                d[ours ? 3 : 4] += through;
            }
        }
        d[3] -= incUnb[k][0];
        d[4] -= incUnb[k][1];
        final boolean cand = !bd.aDies() && !bd.deadBlockers().isEmpty() && !deathWorthSomething(bd.deadBlockers());
        final IncGroup g = new IncGroup(d, cand);
        m.put(key, g);
        return g;
    }

    /** The base plus every group but {@code skip} (-1: none). */
    private long[] incSum(IncGroup[] gs, int skip) {
        final long[] b = incBase.clone();
        for (int k = 0; k < gs.length; k++) {
            if (k == skip || gs[k] == null) {
                continue;
            }
            final long[] d = gs[k].d();
            b[0] |= d[0];
            b[1] |= d[1];
            b[2] |= d[2];
            b[3] += d[3];
            b[4] += d[4];
        }
        return b;
    }

    /**
     * {@link #pointlessThrow0} on the composed groups: the same groups in the same order (first
     * appearance in the plan), the same tests, each "without" board the plan's groups but one. Null when the plan
     * cannot be composed.
     */
    private Boolean pointlessThrowInc(Combat combat, List<Card[]> plan, Player defender, RaceBoard r) {
        final List<Card> atk = attackersNow(combat);
        if (incR != r || incAtk != atk) {
            incBuild(combat, r, atk);
        }
        if (!incGroupMasks(atk, plan, r)) {
            return null;
        }
        // A band is predicted with the blocker order of the first call that asks it, so the groups' bands are asked
        // where pointlessThrow0 asks them and nowhere else: a group's after its attacker's and blockers' cheap tests
        // pass, every group's once the plan's board is needed (raceBoardOf0 asks them all).
        final int n = atk.size();
        final IncGroup[] gs = new IncGroup[n];
        final boolean[] in = new boolean[n];
        final int[] order = new int[n];
        int no = 0;
        for (Card[] pr : plan) {
            final int k = incIndex(atk, pr[0]);
            if (!in[k]) {
                in[k] = true;
                order[no++] = k;
            }
        }
        long composeNs = 0;
        long[] bp = null;
        int[] c = null;
        boolean seen = false;
        try {
            for (int oi = 0; oi < no; oi++) {
                final int k = order[oi];
                final Card a = atk.get(k);
                if (incPre[k] == null) {
                    incPre[k] = defenderOf(combat, a) instanceof Player && !blockStopsTrigger(a)
                            && !a.hasKeyword(Keyword.LIFELINK) && !a.hasKeyword(Keyword.INFECT)
                            && !a.hasKeyword(Keyword.WITHER) && !mayTrick(a);
                }
                if (!incPre[k]) {
                    continue;
                }
                boolean trick = false;
                for (Card[] pr : plan) {
                    if (pr[0].getId() == a.getId() && mayTrick(pr[1])) {
                        trick = true;                      // a trick may turn this throw into something else
                        break;
                    }
                }
                if (trick) {
                    continue;
                }
                if (gs[k] == null) {
                    gs[k] = incGroup(combat, atk, plan, r, k);
                }
                if (!gs[k].throwCand()) {
                    continue;
                }
                if (bp == null) {
                    final long t1 = System.nanoTime();
                    for (int j = 0; j < n; j++) {
                        if (in[j] && gs[j] == null) {
                            gs[j] = incGroup(combat, atk, plan, r, j);
                        }
                    }
                    bp = incSum(gs, -1);
                    composeNs += System.nanoTime() - t1;
                }
                final boolean mineSide = incMine[k] != 0;
                if ((bp[mineSide ? 0 : 2] & (mineSide ? incMine[k] : incTheirs[k])) == 0) {
                    continue;                              // it regenerates, or is indestructible
                }
                if (!seen) {
                    seen = true;
                    SolverStats.THROWS_SEEN.incrementAndGet();
                }
                if (c == null) {
                    c = r.clocks(bp[0], bp[1], bp[2], (int) bp[3], (int) bp[4], !defender.equals(me));
                }
                final long t2 = System.nanoTime();
                final long[] bw = incSum(gs, k);
                composeNs += System.nanoTime() - t2;
                final int[] cw = r.clocks(bw[0], bw[1], bw[2], (int) bw[3], (int) bw[4], !defender.equals(me));
                if (!throwChangesRace(c, cw, defender.equals(me)) && !pumpFinishes(a, defender, bw)) {
                    return true;
                }
            }
            return false;
        } finally {
            SolverStats.THROW_COMPOSE_NS.addAndGet(composeNs);
        }
    }

    /** Per declaration: does a creature a band kills stay, by indestructibility or regeneration ({@link #raceKill}). */
    private final Map<Integer, Boolean> raceStays = new HashMap<>();

    private void raceKill(long[] b, Card c, RaceBoard r) {
        final boolean ours = me.equals(c.getController());
        final boolean stays = raceStays.computeIfAbsent(c.getId(), k -> c.hasKeyword(Keyword.INDESTRUCTIBLE)
                || mayRegenerate(List.of(c)));
        final int i = ours ? r.indexMine(c) : r.indexTheirs(c);
        if (i < 0) {
            return;
        }
        if (!stays) {
            b[ours ? 0 : 2] |= 1L << i;
        } else if (ours) {
            b[1] |= 1L << i;                               // a regenerated creature is tapped
        }
    }

    private boolean pointlessThrow0(Combat combat, List<Card[]> plan, Player defender) {
        final Player other = defender.equals(me) ? combat.getAttackingPlayer() : defender;
        final RaceBoard r = race(other);
        if (r == null) {
            return false;                                  // a board too big for the race's masks is not judged
        }
        if (!trickMode) {
            final Boolean inc = pointlessThrowInc(combat, plan, defender, r);
            if (inc != null) {
                return inc;
            }
            SolverStats.RACE_INC_FALLBACK.incrementAndGet();
        }
        return pointlessThrowFull(combat, plan, defender, r);
    }



    /** The throw test card by card, for a plan the race boards by group cannot compose (and the audit's reference). */
    private boolean pointlessThrowFull(Combat combat, List<Card[]> plan, Player defender, RaceBoard r) {
        final Map<Card, List<Card>> byA = new LinkedHashMap<>();
        for (Card[] pr : plan) {
            byA.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
        }
        long[] bp = null;
        int[] c = null;
        boolean seen = false;
        for (Map.Entry<Card, List<Card>> en : byA.entrySet()) {
            final Card a = en.getKey();
            if (!(defenderOf(combat, a) instanceof Player) || blockStopsTrigger(a) || a.hasKeyword(Keyword.LIFELINK)
                    || a.hasKeyword(Keyword.INFECT) || a.hasKeyword(Keyword.WITHER)) {
                continue;
            }
            if (mayTrick(a) || en.getValue().stream().anyMatch(this::mayTrick)) {
                continue;                                      // a trick may turn this throw into something else
            }
            final Band bd = band(combat, a, en.getValue());
            if (bd.aDies() || bd.deadBlockers().isEmpty() || deathWorthSomething(bd.deadBlockers())) {
                continue;
            }
            if (bp == null) {
                bp = raceBoardOf(combat, plan, r);
            }
            boolean lost = false;
            for (Card bl : en.getValue()) {
                final boolean ours = me.equals(bl.getController());
                final int i = ours ? r.indexMine(bl) : r.indexTheirs(bl);
                lost |= i >= 0 && (bp[ours ? 0 : 2] & (1L << i)) != 0;
            }
            if (!lost) {
                continue;                                  // it regenerates, or is indestructible
            }
            if (!seen) {
                seen = true;
                SolverStats.THROWS_SEEN.incrementAndGet();
            }
            final List<Card[]> without = new ArrayList<>(plan.size());
            for (Card[] pr : plan) {
                if (!pr[0].equals(a)) {
                    without.add(pr);
                }
            }
            if (c == null) {
                c = r.clocks(bp[0], bp[1], bp[2], (int) bp[3], (int) bp[4], !defender.equals(me));
            }
            final long[] bw = raceBoardOf(combat, without, r);
            final int[] cw = r.clocks(bw[0], bw[1], bw[2], (int) bw[3], (int) bw[4], !defender.equals(me));
            if (!throwChangesRace(c, cw, defender.equals(me)) && !pumpFinishes(a, defender, bw)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Does the throwing plan (clocks {@code c}) change the race against the plan without the throw ({@code cw}), for
     * the side that blocks? Clocks are {turns until they kill us, turns until we kill them}. The attacking side
     * strikes next after a block, so the blocking side needs a strictly faster clock.
     */
    private static boolean throwChangesRace(int[] c, int[] cw, boolean weBlock) {
        // per plan: the blocking side's clock on the attacker, and the attacker's on the blocking side
        final int bk = weBlock ? c[1] : c[0];
        final int ak = weBlock ? c[0] : c[1];
        final int bkw = weBlock ? cw[1] : cw[0];
        final int akw = weBlock ? cw[0] : cw[1];
        final boolean win = bk < RaceBoard.NO_CLOCK && bk < ak;
        final boolean winW = bkw < RaceBoard.NO_CLOCK && bkw < akw;
        if (win && !winW) {
            return true;
        }
        if (!winW && akw <= 1 && ak > akw) {
            return true;                                   // alive through the attacker's next attack only this way
        }
        if (win && winW && bk < bkw) {
            return true;
        }
        // the same short clock, with more to spare: the blocking side's overkill up, or the attacker's on it down
        final int bo = weBlock ? c[3] : c[2];
        final int ao = weBlock ? c[2] : c[3];
        final int bow = weBlock ? cw[3] : cw[2];
        final int aow = weBlock ? cw[2] : cw[3];
        return (win && winW && bk == bkw && bk <= MARGIN_TURNS && bo > bow)
                || (!win && !winW && ak == akw && ak <= MARGIN_TURNS && ao < aow);
    }


    // *** COMBAT TAXES (Oppressive Rays, Ghostly Prison, Sphere of Safety). *** A taxed creature is declared, then
    // Forge asks its controller to pay and, unpaid, silently drops it from combat. So a declaration whose taxes its
    // controller cannot pay TOGETHER is not the combat that would happen: it is dropped here, exactly like an illegal
    // block. One it can pay spends mana the overlay does not model, so it is resolved on the engine (needsEngine),
    // where the copy pays (RolloutController.payCombatCost). Taxes depend on the board (Propaganda only while
    // untapped), so they are read from the live statics every time, gated by one per-declaration scan.
    private Boolean taxBoard;

    private boolean taxBoard() {
        if (taxBoard == null) {
            boolean any = false;
            for (Card c : me.getGame().getCardsIn(ZoneType.STATIC_ABILITIES_SOURCE_ZONES)) {
                for (forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
                    final String m = st.getParam("Mode");
                    any |= m != null && (m.contains("CantAttackUnless") || m.contains("CantBlockUnless"));
                }
            }
            taxBoard = any;
        }
        return taxBoard;
    }

    private static boolean payable(Card host, forge.game.cost.Cost total) {
        final Player payer = host.getController();
        final forge.game.spellability.SpellAbility fake = new forge.game.spellability.SpellAbility.EmptySa(host, payer);
        fake.setCardState(host.getCurrentState());
        fake.setPayCosts(total);
        fake.setSVar("X", "0");                             // as CombatUtil does: X is never recalculated here
        return forge.ai.ComputerUtilCost.canPayCost(fake, payer, false);
    }

    private boolean attackTaxPayable(List<Card> atk, Player defender) {
        if (atk.isEmpty() || !taxBoard()) {
            return true;
        }
        forge.game.cost.Cost total = null;
        Card host = null;
        for (Card a : atk) {
            final forge.game.cost.Cost c = attackCost(a, targetOf(atk, a, defender));
            if (c != null) {
                // a COPY: Cost.add changes the cost it is called on, and c is the per-declaration cached cost, so
                // summing into it grew the cache on every call -- keys never repeated and the payment search ran on
                // ever larger costs without end
                total = total == null ? c.copy() : total.add(c);
                host = host == null ? a : host;
            }
        }
        if (total == null) {
            return true;
        }
        final Card h = host;
        final forge.game.cost.Cost t = total;
        final Set<Integer> tapped = new java.util.TreeSet<>();
        for (Card a : atk) {
            if (!a.hasKeyword(Keyword.VIGILANCE)) {
                tapped.add(a.getId());                     // an attacker taps: it pays no tax
            }
        }
        if (taxPayable.computeIfAbsent(h.getController().getId() + ":" + t + ":" + tapped + ":"
                + System.identityHashCode(preBase), k -> paidIn(CombatSolver::attackStep, () -> payableFrom(h, t, tapped)))) {
            return true;
        }
        SolverStats.UNPAYABLE_TAX.incrementAndGet();
        return false;
    }

    /**
     * *** A TAX IS PAYABLE WHEN THE PLANNER PAYS IT FROM WHAT THIS DECLARATION LEAVES FREE. *** The judge's plan for the
     * tax's mana over {@link #sourcesOf}: the pre-combat branch's spent sources and the attackers this combat taps
     * excluded. Read from the live board as it stood, the tax counted mana the branch had spent (Borderland Marauder's
     * {3} with one land left on the copy) and attackers that cannot tap to pay. A tax with more than mana in it keeps
     * Forge's check.
     */
    private boolean payableFrom(Card host, forge.game.cost.Cost total, Set<Integer> tapped) {
        if (!total.isOnlyManaCost() || total.getTotalMana() == null) {
            return payable(host, total);
        }
        final Player payer = host.getController();
        final forge.game.spellability.SpellAbility fake = new forge.game.spellability.SpellAbility.EmptySa(host, payer);
        fake.setActivatingPlayer(payer);
        return CombatTricks.paySet(List.of(new CombatTricks.Use(fake, total.getTotalMana(), 1)),
                sourcesOf(payer, tapped), null) != null;
    }

    /**
     * Per declaration: whether a player can pay a combat tax of this total, by payer and printed cost. Mana is fixed
     * within a declaration, so the answer depends on those alone; Forge's payment search is run once per distinct
     * total, not once per attack option or block plan.
     */
    private final Map<String, Boolean> taxPayable = new HashMap<>();

    private boolean blockTaxPayable(List<Card[]> plan) {
        if (plan.isEmpty() || !taxBoard()) {
            return true;
        }
        forge.game.cost.Cost total = null;
        Card host = null;
        for (Card[] pr : plan) {
            final forge.game.cost.Cost c = blockCost(pr[1], pr[0]);
            if (c != null) {
                total = total == null ? c.copy() : total.add(c);       // a copy: see attackTaxPayable
                host = host == null ? pr[1] : host;
            }
        }
        if (total == null) {
            return true;
        }
        final Card h = host;
        final forge.game.cost.Cost t = total;
        if (taxPayable.computeIfAbsent(h.getController().getId() + ":" + t + ":block:" + System.identityHashCode(preBase),
                k -> paidIn(CombatSolver::blockStep, () -> payableFrom(h, t, Set.of())))) {
            return true;
        }
        SolverStats.UNPAYABLE_TAX.incrementAndGet();
        return false;
    }

    /*
     * Declarations whose combat taxes cannot be paid are dropped (attackTaxPayable / blockTaxPayable): Forge would
     * silently remove the unpaid creature, so it is not the combat being valued.
     *
     * <p>*** A TAXED COMBAT IS NOT FREE ON THE OVERLAY. *** A taxed outcome goes to the engine, whose copy pays the tax
     * and leaves those lands tapped for the value net to see; but once a declaration's rolls run out, the outcome keeps
     * the overlay's value, so the overlay pays too: for each
     * player, as many of their untapped lands as the mana value of the taxes they pay (attack taxes for the attacking
     * player, block taxes for the blockers' controller), the lands of their most plentiful basic type first so the
     * scarce colours stay open, ties by card id. Forge's payment chooses its own lands, so this is the stand-in for
     * an outcome no roll reached, never a replacement for one.
     *
     * <p>*** WHAT MUST ATTACK, ATTACKS. *** A creature with an attack requirement (attacks each combat if able, an
     * Alluring Siren's target) is in every attack option and never fixed home: an option without it is one Forge
     * rejects, so enumerating it would spend a slot and a plan search on nothing.
     *
     * <p>*** WHAT MUST BLOCK, BLOCKS. *** A creature required to block (a lure's "all creatures able to block it do
     * so") is blocking in every plan enumerated. A plan leaving it home is one Forge rejects, and as the defender's
     * response it would be a minimum no defender could choose.
     */
    static final int MUST_BLOCK_COMPLETIONS = 16;

    private void payTaxOnOverlay(Combat combat, CombatOverlay o, List<Card[]> plan) {
        final Map<Player, Integer> owed = new HashMap<>();
        for (Card a : attackersNow(combat)) {
            final GameEntity def = defenderOf(combat, a);
            final forge.game.cost.Cost c = def == null ? null : attackCost(a, def);
            if (c != null && c.getTotalMana() != null) {
                owed.merge(a.getController(), c.getTotalMana().getCMC(), Integer::sum);
            }
        }
        for (Card[] pr : plan) {
            final forge.game.cost.Cost c = blockCost(pr[1], pr[0]);
            if (c != null && c.getTotalMana() != null) {
                owed.merge(pr[1].getController(), c.getTotalMana().getCMC(), Integer::sum);
            }
        }
        boolean any = false;
        for (Map.Entry<Player, Integer> e : owed.entrySet()) {
            int left = e.getValue();
            if (left <= 0) {
                continue;
            }
            final List<Card> lands = new ArrayList<>();
            final Map<String, Integer> byType = new HashMap<>();
            for (Card l : e.getKey().getCardsIn(ZoneType.Battlefield)) {
                if (l.isLand() && !l.isTapped() && !o.tapped.getOrDefault(l.getId(), false)) {
                    lands.add(l);
                    byType.merge(basicType(l), 1, Integer::sum);
                }
            }
            lands.sort(Comparator.<Card>comparingInt(l -> -byType.get(basicType(l))).thenComparingInt(Card::getId));
            for (Card l : lands) {
                if (left <= 0) {
                    break;
                }
                o.tapped.put(l.getId(), true);
                left--;
                any = true;
            }
        }
        if (any) {
            SolverStats.OVERLAY_TAX_PAID.incrementAndGet();
        }
    }

    private static String basicType(Card l) {
        for (String t : new String[]{"Plains", "Island", "Swamp", "Mountain", "Forest"}) {
            if (l.getType().hasSubtype(t)) {
                return t;
            }
        }
        return "";
    }

    /**
     * Per declaration (a solver serves one): each creature's attack tax against each defender, and each blocker's
     * block tax against each attacker. Forge computes a tax by scanning every static ability in play, and the gate,
     * the overlay's payment and the payability checks ask it of every outcome; a tax does not change within a
     * declaration. Held by this solver only, so it is gone with the declaration.
     */
    private final Map<Long, java.util.Optional<forge.game.cost.Cost>> attackTax;  // from the Live group (searchRoot)
    private final Map<Long, java.util.Optional<forge.game.cost.Cost>> blockTax;  // from the Live group (searchRoot)

    /**
     * *** A TAX IS PAID BEFORE THE TRICKS, FROM THE SAME SOURCES. *** {@code src} less the sources the judge's plan pays
     * {@code payer}'s combat taxes with: its attackers' attack taxes and its blockers' block taxes in this combat. A
     * trick set planned on the full list held lands the tax needed (Inferno Fist's Mountain under Borderland Marauder's
     * {3}), and the copy could pay one or the other. A tax the free sources cannot pay is counted.
     */
    private List<CombatTricks.Source> withoutTax(Player payer, List<CombatTricks.Source> src, Combat combat,
                                                 List<Card[]> plan) {
        if (payer == null || !taxBoard()) {
            return src;
        }
        forge.game.cost.Cost total = null;
        Card host = null;
        for (Card a : attackTaxUnpaid ? combat.getAttackers() : List.<Card>of()) {
            if (payer.equals(a.getController())) {
                final forge.game.cost.Cost c = attackCost(a, combat.getDefenderByAttacker(a));
                if (c != null) {
                    total = total == null ? c.copy() : total.add(c);
                    host = host == null ? a : host;
                }
            }
        }
        for (Card[] pr : blockTaxUnpaid ? plan : List.<Card[]>of()) {
            if (payer.equals(pr[1].getController())) {
                final forge.game.cost.Cost c = blockCost(pr[1], pr[0]);
                if (c != null) {
                    total = total == null ? c.copy() : total.add(c);
                    host = host == null ? pr[1] : host;
                }
            }
        }
        if (total == null || !total.isOnlyManaCost() || total.getTotalMana() == null) {
            return src;
        }
        final forge.game.spellability.SpellAbility fake = new forge.game.spellability.SpellAbility.EmptySa(host, payer);
        fake.setActivatingPlayer(payer);
        final List<Card> paid = CombatTricks.paySet(List.of(new CombatTricks.Use(fake, total.getTotalMana(), 1)), src,
                null);
        if (paid == null) {
            Failures.fail("CombatSolver.taxReserveUnpaid", "a combat tax the free sources cannot pay before tricks");
            return src;
        }
        final Set<Card> gone = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        gone.addAll(paid);
        final List<CombatTricks.Source> left = new ArrayList<>();
        for (CombatTricks.Source x : src) {
            if (!gone.contains(x.card())) {
                left.add(x);
            }
        }
        return left;
    }

    private forge.game.cost.Cost attackCost(Card a, GameEntity def) {
        if (def == null) {
            return null;
        }
        final long k = ((long) a.getId() << 32) | (def.getId() & 0xffffffffL);
        return attackTax.computeIfAbsent(k,
                x -> java.util.Optional.ofNullable(CombatUtil.getAttackCost(a.getGame(), a, def))).orElse(null);
    }

    private forge.game.cost.Cost blockCost(Card blocker, Card attacker) {
        final long k = ((long) blocker.getId() << 32) | (attacker.getId() & 0xffffffffL);
        return blockTax.computeIfAbsent(k,
                x -> java.util.Optional.ofNullable(CombatUtil.getBlockCost(blocker.getGame(), blocker, attacker)))
                .orElse(null);
    }

    private boolean taxed(Combat combat, List<Card> attackers, List<Card[]> plan) {
        if (!taxBoard()) {
            return false;
        }
        for (Card a : attackers) {
            // the tax of what each attacker attacks: the player's, or a planeswalker's (Ghostly Prison taxes both)
            final GameEntity def = defendingPlayerCached == null ? null
                    : defenderOf(combat, a) instanceof Card ? defenderOf(combat, a) : defendingPlayerCached;
            if (def != null && me.equals(a.getController()) && attackCost(a, def) != null) {
                return true;
            }
        }
        for (Card[] pr : plan) {
            if (blockCost(pr[1], pr[0]) != null) {
                return true;
            }
        }
        return false;
    }

    private static boolean groupLegal(List<Card[]> plan) {
        final List<Card> bs = new ArrayList<>();
        for (Card[] pr : plan) {
            if (!bs.contains(pr[1])) {
                bs.add(pr[1]);
            }
        }
        for (Card c : bs) {
            if ((c.hasKeyword("CARDNAME can't attack or block alone.") || c.hasKeyword("CARDNAME can't block alone."))
                    && bs.size() < 2) {
                return false;
            }
            if (c.hasKeyword("CARDNAME can't block unless at least two other creatures block.") && bs.size() < 3) {
                return false;
            }
            if (c.hasKeyword("CARDNAME can't block unless a creature with greater power also blocks.")) {
                boolean ok = false;
                for (Card o : bs) {
                    ok |= o.getNetPower() > c.getNetPower();
                }
                if (!ok) {
                    return false;
                }
            }
        }
        return true;
    }

    /**
     * The space a block-plan search walks (see {@link BlockSpace}); also sets the walk's context (dfsCombat, dfsLife)
     * and lastEatPlan, as the search always has.
     */
    private BlockSpace blockSpace(Combat combat, List<Card> attackers, List<Card> blockers) {
        final Player defender = blockers.get(0).getController();
        final Map<Card, List<Option>> opts = new LinkedHashMap<>();
        for (Card a : attackers) {
            final List<Option> list = new ArrayList<>();
            final List<Card> legal = new ArrayList<>();
            for (Card b : blockers) {
                if (canBlockNow(a, b, combat)) {
                    legal.add(b);
                }
            }
            final boolean single = blockableWith(a, 1, combat);
            final boolean dbl = legal.size() >= 2
                    && blockableWith(a, 2, combat);
            if (single) {
                final Map<String, List<Card>> byOutcome = new LinkedHashMap<>();
                for (Card b : legal) {
                    byOutcome.computeIfAbsent(singleSignature(combat, a, b), k -> new ArrayList<>())
                            .add(b);
                }
                for (Map.Entry<String, List<Card>> en : byOutcome.entrySet()) {
                    final List<Card> cls = en.getValue();
                    cls.sort(CHEAPEST);
                    list.add(new Option(List.of(cls)));
                }
            }
            if (dbl) {
                // *** A MULTI-BLOCK IS AN OUTCOME, NOT A PAIR OF CLASSES: the outcomes are trade, chump, eat,
                // and a multiblock that results in (n) deaths, unless there's trample. *** Every
                // pair of blocker classes was an option -- n(n+1)/2 per attacker, most of them dominated -- and they
                // filled every attack option's plan cap on token boards. A double block is considered only when no
                // single legal blocker kills the attacker (or it tramples: a second body soaks damage), it must then
                // kill the attacker (trample aside), and one option is kept per outcome (blocker deaths, attacker
                // dies, damage through, lifelink): the cheapest pair realising it.
                // Only a single block that kills the attacker AND KEEPS ITS BLOCKER dominates a gang block. When
                // every single "kill" is a trade, two cheap creatures killing the attacker and losing one of them
                // can be much better than trading a good one -- pruning those measurably cost a better
                // attack-side answer on a reproducer.
                boolean singleKillsFree = false;
                boolean killerRemovable = false;                   // a set of the root takes a free killer out
                if (single) {
                    for (Card b : legal) {
                        final Band bd1 = band(combat, a, List.of(b));
                        if (bd1.aDies() && bd1.deadBlockers().isEmpty()) {
                            singleKillsFree = true;
                            killerRemovable |= rawWalk && rawRemovable.contains(b.getId());
                            if (!rawWalk) {
                                break;
                            }
                        }
                    }
                }
                final boolean trample = a.hasKeyword(Keyword.TRAMPLE);
                // the shared walk also generates them where a branch's set removes a free single killer
                if (!singleKillsFree || trample || killerRemovable) {
                    final List<List<Card>> sc = structuralClasses(legal);
                    final Map<String, Option> bestBySig = new LinkedHashMap<>();
                    final Map<String, Integer> costBySig = new HashMap<>();
                    final Map<String, List<Object[]>> allBySig = rawWalk ? new LinkedHashMap<>() : null;
                    for (int i = 0; i < sc.size(); i++) {
                        for (int j = i; j < sc.size(); j++) {
                            if (i == j && sc.get(i).size() < 2) {
                                continue;
                            }
                            final Card b1 = sc.get(i).get(0);
                            final Card b2 = i == j ? sc.get(i).get(1) : sc.get(j).get(0);
                            final Band bd = band(combat, a, List.of(b1, b2));
                            if (!bd.aDies() && !trample) {
                                continue;                  // two chumps: nothing a single block does not do
                            }
                            int ll = 0;
                            for (int v : bd.blockerLifelink().values()) {
                                ll += v;
                            }
                            final String sig = bd.deadBlockers().size() + (bd.aDies() ? "K" : "k") + bd.through()
                                    + "/" + ll + (isDynamic(b1) ? "#" + dynId(b1) : "")
                                    + (isDynamic(b2) ? "#" + dynId(b2) : "");
                            final int cost = cheap(b1) + cheap(b2);
                            if (allBySig != null) {
                                allBySig.computeIfAbsent(sig, k -> new ArrayList<>())
                                        .add(new Object[]{cost, List.of(sc.get(i), sc.get(j))});
                            }
                            if (!costBySig.containsKey(sig) || cost < costBySig.get(sig)) {
                                costBySig.put(sig, cost);
                                bestBySig.put(sig, new Option(List.of(sc.get(i), sc.get(j)), List.of(), true));
                            }
                        }
                    }
                    if (allBySig != null) {
                        // each outcome's pairs, cheapest first (a stable sort: the first cheapest is the one kept above)
                        for (Map.Entry<String, Option> e : bestBySig.entrySet()) {
                            final List<Object[]> all = allBySig.get(e.getKey());
                            all.sort(Comparator.comparingInt(x -> (Integer) x[0]));
                            final List<List<List<Card>>> alts = new ArrayList<>();
                            for (Object[] x : all) {
                                @SuppressWarnings("unchecked") final List<List<Card>> sl = (List<List<Card>>) x[1];
                                if (!sl.equals(e.getValue().slots())) {
                                    alts.add(sl);
                                }
                            }
                            e.setValue(new Option(e.getValue().slots(), alts, true));
                        }
                    }
                    list.addAll(bestBySig.values());
                }
            }
            opts.put(a, list);
        }
        // *** IDENTICAL ATTACKERS ARE INTERCHANGEABLE: ENUMERATE ASSIGNMENTS, NOT PERMUTATIONS. *** The walk goes
        // attacker by attacker, so "the soldier blocks insect 3" and "the soldier blocks insect 7" were different
        // plans -- (k+1)^n of them for n identical attackers with k options, nearly all symmetric duplicates that
        // filled MAX_PLANS and the valuation budget on token boards. Attackers with the same
        // structural key AND the same option list form a class, sit next to each other in the order, and their
        // choices must be NON-DECREASING (-1 = unblocked, then option index): each multiset of assignments is
        // generated once, C(n+k, k) plans instead of (k+1)^n.
        final Map<Card, String> cls = new HashMap<>();
        for (Card a : attackers) {
            final StringBuilder k = new StringBuilder(structuralKey(a)).append('|');
            // Twins on different targets are not interchangeable: blocking the one on a planeswalker saves it.
            final GameEntity tgt = defenderOf(combat, a);
            if (tgt instanceof Card) {
                k.append('@').append(tgt.getId()).append('|');
            }
            for (Option o : opts.get(a)) {
                for (List<Card> slot : o.slots) {
                    for (Card b : slot) {
                        k.append(b.getId()).append(',');
                    }
                    k.append(';');
                }
                k.append('/');
            }
            cls.put(a, k.toString());
        }
        // Most constrained attacker first, so the cheapest-member choice is made where it binds; ties by class.
        final List<Card> order = new ArrayList<>(attackers);
        order.sort(Comparator.<Card>comparingInt(a -> opts.get(a).size()).thenComparing(cls::get));
        final boolean[] sameAsPrev = new boolean[order.size()];
        for (int i = 1; i < order.size(); i++) {
            sameAsPrev[i] = cls.get(order.get(i)).equals(cls.get(order.get(i - 1)));
        }
        // The lethal collapse's bound: the defender's life, unless something makes plans that let lethal through
        // differ from one another (a lifelinking blocker gains life in the same damage step; a player who cannot lose).
        int life = Integer.MAX_VALUE;
        if (!defender.cantLose()) {
            boolean lifelink = false;
            for (Card b : blockers) {
                lifelink |= b.hasKeyword(Keyword.LIFELINK);
            }
            if (!lifelink) {
                life = defender.getLife();
            }
        }
        dfsCombat = combat;
        dfsLife = life;
        lastEatPlan = null;
        {
            final List<Card[]> eat = new ArrayList<>();
            final Set<Integer> taken = new HashSet<>();
            final List<Card> byThreat = new ArrayList<>(attackers);
            byThreat.sort((x, y) -> Integer.compare(CardStats.damage(y) * 4 + y.getCMC(),
                    CardStats.damage(x) * 4 + x.getCMC()));
            for (Card a : byThreat) {
                for (Option o : opts.get(a)) {
                    if (o.slots.size() != 1 || o.slots.get(0).isEmpty()) {
                        continue;
                    }
                    final Band bd = band(combat, a, List.of(o.slots.get(0).get(0)));   // one outcome per class
                    if (!bd.aDies || !bd.deadBlockers.isEmpty() || bd.through != 0) {
                        continue;
                    }
                    Card pick = null;
                    for (Card b : o.slots.get(0)) {                // cheapest first
                        if (!taken.contains(b.getId())) {
                            pick = b;
                            break;
                        }
                    }
                    if (pick != null) {
                        taken.add(pick.getId());
                        eat.add(new Card[]{a, pick});
                        break;
                    }
                }
            }
            if (!eat.isEmpty()) {
                lastEatPlan = eat;
                SolverStats.EAT_PLANS.incrementAndGet();
            }
        }
        return new BlockSpace(order, opts, sameAsPrev, defender, life, lastEatPlan);
    }

    /**
     * The walk: every block plan of the space, in its order -- the empty plan, the eat plan, then the search's. A branch
     * of a pre-combat root asking for the defender's responses ({@link #nodeCall}) takes them from the root's shared walk,
     * filtered for its board ({@link #derived}); -Daz.treeaudit walks its own too and counts any plan the filter missed.
     */
    private List<List<Card[]>> blockPlansRaw(Combat combat, List<Card> attackers, List<Card> blockers) {
        if (nodeCall && nodes != null && !blockers.isEmpty()) {
            final List<List<Card[]>> d = derived(combat, attackers, blockers);
            if (d != null) {
                if (TREE_AUDIT) {
                    auditDerived(combat, attackers, blockers, d);
                }
                return d;
            }
        }
        return ownWalk(combat, attackers, blockers);
    }

    /** The block-plan walk over {@code blockers} itself (see {@link #blockPlansRaw}). */
    private List<List<Card[]>> ownWalk(Combat combat, List<Card> attackers, List<Card> blockers) {
        final BlockSpace sp = blockSpace(combat, attackers, blockers);
        final List<List<Card[]>> out = new ArrayList<>();
        out.add(new ArrayList<>());                          // no blocks: always a response, however deep the cap cuts
        if (sp.eat() != null) {
            out.add(sp.eat());
        }
        bandSigSeen = SolverDiagnostics.BAND_DUP_COUNT ? new HashSet<>() : null;
        dfsNodes = 0;
        dfs(sp.order(), 0, sp.opts(), new HashSet<>(), new ArrayList<>(), out, sp.defender(), sp.sameAsPrev(),
                new int[sp.order().size()], 0);
        SolverStats.recordDfsNodes(dfsNodes);
        if (out.size() >= planCap) {
            SolverStats.PLAN_CAP_HITS.incrementAndGet();
        }
        SolverStats.PLAN_CALLS.incrementAndGet();
        return out;
    }

    // ================================================================== a pre-combat root's shared block walk
    //
    // *** ENUMERATED ONCE, FILTERED PER BRANCH. *** Every branch of a pre-combat root that shares the live board (nothing
    // done, and every trick set: a set changes no live card) asks the same attacks for the defender's responses, against
    // blockers that differ only by the creatures its set took out. The walk runs once per attack, under nothing, over
    // every creature of the defender that can block, with nothing pruned that depends on the board a branch changes:
    // double blocks whatever single killer there is, every class pair per outcome, no throw prune. Each plan keeps the
    // option it took per attacker. A branch fills each plan's classes with their cheapest members it still has (a class
    // with none left, after its outcome's other pairs for a double block, kills the plan), drops a double block where it
    // still has a free single killer, and applies its own throw prune, in the walk's order, up to its cap. A plan the
    // shared walk holds and a branch's own walk would not (the lethal collapse is skipped when a lifelinker could
    // block) is one more response valued, never one missing.

    /** The shared walk of one attack: its attacker order, each plan's option per attacker (null: unblocked). */
    private record Node(List<Card> order, List<Option[]> plans, boolean capped) {}

    /** The table's entry holding the root's removable creatures (an attack key never starts with a '#'). */
    private static final String REMOVABLE = "#removable";

    private static Set<Integer> removableOf(Map<String, Node> nodes) {
        final Set<Integer> out = new HashSet<>();
        for (Option[] po : nodes.get(REMOVABLE).plans()) {
            for (Option o : po) {
                for (Card c : o.slots().get(0)) {
                    out.add(c.getId());
                }
            }
        }
        return out;
    }

    /** The root's removable creatures, recorded in its shared table for the walks built there. */
    private static void putRemovable(Map<String, Node> nodes, Set<Card> removable) {
        final Option[] one = {new Option(List.of(new ArrayList<>(removable)))};
        nodes.put(REMOVABLE, new Node(List.of(), List.<Option[]>of(one), false));
    }

    /** This search is a branch of a pre-combat root on the shared live board: its responses come from {@link #nodes}. */
    private Map<String, Node> nodes;
    /** Set while the declaration asks for the defender's responses to an attack (rankForOption, regrow). */
    private boolean nodeCall;
    /** The shared walk is being built: nothing board-dependent is pruned, and each plan's options are recorded. */
    private boolean rawWalk;
    private List<Option[]> rawPlanOpts;
    private Option[] curOpts;
    /** The creatures some set of this root takes out of combat: the shared walk keeps what their absence opens. */
    private Set<Integer> rawRemovable = Set.of();
    /** The shared walk: how many times each class (by identity) is taken on the current path. */
    private final Map<List<Card>, Integer> rawClassUse = new java.util.IdentityHashMap<>();

    /** -Daz.treeaudit: every filtered response list is checked against the branch's own walk (no plan of it missing). */
    static final boolean TREE_AUDIT = AzFlags.on("treeaudit");
    /** The pair combinations a plan's assignment tries at most; past it the plan is dropped (counted). */
    private static final int ASSIGN_COMBOS = 512;
    static final AtomicLong ASSIGN_CAPPED = new AtomicLong();
    static final AtomicLong NODES_BUILT = new AtomicLong(), NODES_REUSED = new AtomicLong(),
            NODES_CAPPED = new AtomicLong(), DERIVED_PLANS = new AtomicLong(), AUDITED_LISTS = new AtomicLong(),
            AUDIT_MISSING = new AtomicLong(), AUDIT_MISSING_LETHAL = new AtomicLong(), AUDIT_PREFIX = new AtomicLong();
    /** The last filtered list came from a shared walk stopped at its cap (the audit does not compare a prefix). */
    private boolean lastDerivedCapped;

    /** The shared walk's key: the attackers and what each attacks. */
    private String nodeKey(Combat combat, List<Card> attackers) {
        final StringBuilder k = new StringBuilder();
        attackers.stream().sorted(Comparator.comparingInt(Card::getId)).forEach(a -> {
            final GameEntity t = defenderOf(combat, a);
            k.append(a.getId()).append('>').append(t instanceof Card c ? c.getId() : -1).append(',');
        });
        return k.toString();
    }

    /**
     * The branch's responses from the shared walk of this attack (built now if no branch has asked yet), filtered for
     * the branch's {@code blockers}. A walk stopped at its cap is a prefix, filtered as it is.
     */
    private List<List<Card[]>> derived(Combat combat, List<Card> attackers, List<Card> blockers) {
        final Player defender = blockers.get(0).getController();
        final String key = nodeKey(combat, attackers);
        Node node = nodes.get(key);
        if (node == null) {
            // nothing's blockers: every creature of the defender that can block, a set's removals included
            final List<Card> all = new ArrayList<>();
            for (Card c : defender.getCardsIn(ZoneType.Battlefield)) {
                if (c.isCreature() && CombatUtil.canBlock(c, combat)) {
                    all.add(c);
                }
            }
            for (Card b : blockers) {
                if (!all.contains(b)) {
                    all.add(b);
                }
            }
            final int capWas = planCap;
            rawWalk = true;
            rawPlanOpts = new ArrayList<>();
            rawRemovable = nodes.containsKey(REMOVABLE) ? removableOf(nodes) : Set.of();
            planCap = REGROW_MAX;
            try {
                final BlockSpace sp = blockSpace(combat, attackers, all);
                curOpts = new Option[sp.order().size()];
                final List<List<Card[]>> out = new ArrayList<>();
                out.add(new ArrayList<>());
                dfsNodes = 0;
                dfs(sp.order(), 0, sp.opts(), new HashSet<>(), new ArrayList<>(), out, sp.defender(), sp.sameAsPrev(),
                        new int[sp.order().size()], 0);
                node = new Node(sp.order(), rawPlanOpts, out.size() >= REGROW_MAX || dfsNodes > DFS_NODE_CAP);
            } finally {
                rawWalk = false;
                rawPlanOpts = null;
                curOpts = null;
                planCap = capWas;
            }
            nodes.put(key, node);
            NODES_BUILT.incrementAndGet();
        } else {
            NODES_REUSED.incrementAndGet();
        }
        lastDerivedCapped = node.capped();
        if (node.capped()) {
            NODES_CAPPED.incrementAndGet();               // a prefix of the walk, as any capped walk's list is
        }
        // the branch's own space: its eat plan, its walk state (the throw prune's combat), which attackers it double-blocks
        final BlockSpace sp = blockSpace(combat, attackers, blockers);
        final Set<Integer> have = new HashSet<>();
        for (Card b : blockers) {
            have.add(b.getId());
        }
        final Set<Card> dblOk = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        for (Map.Entry<Card, List<Option>> e : sp.opts().entrySet()) {
            for (Option o : e.getValue()) {
                if (o.dbl()) {
                    dblOk.add(e.getKey());
                    break;
                }
            }
        }
        final List<List<Card[]>> out = new ArrayList<>();
        out.add(new ArrayList<>());
        final Set<String> seen = new HashSet<>();
        seen.add("");
        if (sp.eat() != null) {
            out.add(sp.eat());
            seen.add(pairKey(sp.eat()));
        }
        for (Option[] po : node.plans()) {
            if (out.size() >= planCap) {
                break;
            }
            boolean ok = true;
            for (int i = 0; i < po.length; i++) {
                if (po[i] != null && po[i].dbl() && !dblOk.contains(node.order().get(i))) {
                    ok = false;                            // the branch still has a free single killer of it
                    break;
                }
            }
            final List<Card[]> cur = ok ? assign(node.order(), po, have) : null;
            if (cur == null || cur.isEmpty() || throwPruned(cur, sp.defender())) {
                continue;
            }
            if (seen.add(pairKey(cur))) {
                out.add(cur);
            }
        }
        if (out.size() >= planCap) {
            SolverStats.PLAN_CAP_HITS.incrementAndGet();
        }
        SolverStats.PLAN_CALLS.incrementAndGet();
        DERIVED_PLANS.addAndGet(out.size());
        return out;
    }

    /**
     * A plan's blockers: every slot of each attacker's option (a double block's next pair with its outcome when its own
     * cannot be filled) given a distinct creature of its class that the branch has, cheapest first, re-routing an earlier
     * slot when the cheapest is taken (augmenting paths): a plan stands exactly when some legal assignment exists,
     * whatever order the walk took its attackers in. Null when none does.
     */
    private static List<Card[]> assign(List<Card> order, Option[] po, Set<Integer> have) {
        // the slot lists to try per attacker: its option's own, then its outcome's other pairs
        final List<Integer> who = new ArrayList<>();
        final List<List<List<List<Card>>>> choices = new ArrayList<>();
        for (int i = 0; i < po.length; i++) {
            if (po[i] == null) {
                continue;
            }
            who.add(i);
            final List<List<List<Card>>> c = new ArrayList<>();
            c.add(po[i].slots());
            c.addAll(po[i].alts());
            choices.add(c);
        }
        final int[] pick = new int[who.size()];
        // every combination of the attackers' pair choices, own pairs first (an odometer), bounded
        for (int round = 0; round < ASSIGN_COMBOS; round++) {
            final List<Card[]> got = match(order, who, choices, pick, have);
            if (got != null) {
                return got;
            }
            int w = 0;
            while (w < who.size() && pick[w] + 1 >= choices.get(w).size()) {
                pick[w] = 0;
                w++;
            }
            if (w == who.size()) {
                return null;                               // every combination tried
            }
            pick[w]++;
        }
        ASSIGN_CAPPED.incrementAndGet();
        return null;
    }

    /** One assignment for the chosen slot lists, by augmenting paths over each slot's members in class order. */
    private static List<Card[]> match(List<Card> order, List<Integer> who, List<List<List<List<Card>>>> choices,
                                      int[] pick, Set<Integer> have) {
        final List<Card> slotAttacker = new ArrayList<>();
        final List<List<Card>> slotClass = new ArrayList<>();
        for (int w = 0; w < who.size(); w++) {
            for (List<Card> cls : choices.get(w).get(pick[w])) {
                slotAttacker.add(order.get(who.get(w)));
                final List<Card> members = new ArrayList<>();
                for (Card b : cls) {
                    if (have.contains(b.getId())) {
                        members.add(b);
                    }
                }
                if (members.isEmpty()) {
                    return null;
                }
                slotClass.add(members);
            }
        }
        // a creature fills as many slots as it may block attackers (Palace Guard: any number), never two of one attacker
        final Map<Integer, List<Integer>> holder = new HashMap<>();   // creature id -> the slots it fills
        final Card[] at = new Card[slotClass.size()];
        for (int sl = 0; sl < slotClass.size(); sl++) {
            if (!augment(sl, slotAttacker, slotClass, holder, at, new HashSet<>())) {
                return null;
            }
        }
        // the same creature may not block one attacker twice (a double block's two slots)
        final List<Card[]> out = new ArrayList<>(at.length);
        for (int sl = 0; sl < at.length; sl++) {
            out.add(new Card[]{slotAttacker.get(sl), at[sl]});
        }
        return out;
    }

    private static boolean augment(int sl, List<Card> slotAttacker, List<List<Card>> slotClass,
                                   Map<Integer, List<Integer>> holder, Card[] at, Set<Integer> seen) {
        final Card a = slotAttacker.get(sl);
        for (Card b : slotClass.get(sl)) {
            if (!seen.add(b.getId())) {
                continue;
            }
            final List<Integer> held = holder.computeIfAbsent(b.getId(), k -> new ArrayList<>());
            boolean sameAttacker = false;
            final List<Card> blocking = new ArrayList<>(held.size());
            for (int o : held) {
                sameAttacker |= slotAttacker.get(o) == a;
                blocking.add(slotAttacker.get(o));
            }
            if (sameAttacker) {
                continue;                                  // one creature blocks one attacker once
            }
            if (held.isEmpty() || CombatUtil.canBlockMoreCreatures(b, new forge.game.card.CardCollection(blocking))) {
                held.add(sl);
                at[sl] = b;
                return true;
            }
            // full: move one of its slots to another member of that slot's class
            for (int k = 0; k < held.size(); k++) {
                final int o = held.get(k);
                held.remove(k);
                if (augment(o, slotAttacker, slotClass, holder, at, seen)) {
                    held.add(sl);
                    at[sl] = b;
                    return true;
                }
                held.add(k, o);
            }
        }
        return false;
    }

    /**
     * A plan as the walk's classes see it: per attacker, its single blocker's outcome class or its double block's; the
     * attackers by their structural key and target, as a multiset (identical attackers are interchangeable to the walk,
     * which enumerates each multiset of their assignments once).
     */
    private String classKey(List<Card[]> plan) {
        final Map<Card, List<Card>> by = new java.util.TreeMap<>(Comparator.comparingInt(Card::getId));
        for (Card[] pr : plan) {
            by.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
        }
        final List<String> parts = new ArrayList<>();
        for (Map.Entry<Card, List<Card>> e : by.entrySet()) {
            final Card a = e.getKey();
            final List<Card> bl = e.getValue();
            final StringBuilder k = new StringBuilder();
            final GameEntity t = defenderOf(dfsCombat, a);
            k.append(structuralKey(a)).append('@').append(t instanceof Card c ? c.getId() : -1).append(':');
            if (bl.size() == 1) {
                k.append(singleSignature(dfsCombat, a, bl.get(0)));
            } else {
                final Band bd = band(dfsCombat, a, bl);
                int ll = 0;
                for (int v : bd.blockerLifelink().values()) {
                    ll += v;
                }
                k.append('D').append(bd.deadBlockers().size()).append(bd.aDies() ? "K" : "k").append(bd.through())
                        .append('/').append(ll);
            }
            parts.add(k.toString());
        }
        java.util.Collections.sort(parts);
        return String.join(";", parts);
    }

    private static String pairKey(List<Card[]> plan) {
        return plan.stream().map(pr -> pr[0].getId() + ">" + pr[1].getId()).sorted().reduce("", (x, y) -> x + y + ",");
    }

    /** -Daz.treeaudit: the branch's own walk, and any plan of it the filtered list lacks, printed by name (capped). */
    private void auditDerived(Combat combat, List<Card> attackers, List<Card> blockers, List<List<Card[]>> d) {
        if (lastDerivedCapped) {
            AUDIT_PREFIX.incrementAndGet();               // filtered from a capped shared walk: a prefix, by design
            return;
        }
        final List<List<Card[]>> own = ownWalk(combat, attackers, blockers);
        if (own.size() >= planCap || d.size() >= planCap) {
            return;                                        // a capped list is a prefix: not comparable
        }
        AUDITED_LISTS.incrementAndGet();
        // compared by class, as the walk enumerates: per attacker, the outcome class of what blocks it -- which member of
        // a class fills a slot follows the walk's attacker order (cheapest unused first), and the members are
        // interchangeable by the walk's own premise
        final Set<String> have = new HashSet<>();
        for (List<Card[]> p : d) {
            have.add(classKey(p));
        }
        for (List<Card[]> p : own) {
            if (have.contains(classKey(p))) {
                continue;
            }
            // a plan letting lethal through is the same plan as every other that does (the walk's lethal collapse,
            // whose representative depends on the walk's order): one of them stands for all
            final Set<Card> blocked = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
            for (Card[] pr : p) {
                blocked.add(pr[0]);
            }
            int through = 0;
            for (Card a : attackers) {
                if (!blocked.contains(a) && defenderOf(dfsCombat, a) instanceof Player) {
                    through += unblocked(dfsCombat, a);
                }
            }
            if (through >= dfsLife) {
                AUDIT_MISSING_LETHAL.incrementAndGet();
                continue;
            }
            if (AUDIT_MISSING.incrementAndGet() <= 20) {
                System.out.println("  [treeaudit] missing " + plansText(p) + " | attackers " + attackers.stream()
                        .map(c -> c.getName() + "#" + c.getId()).toList() + " | blockers " + blockers.stream()
                        .map(c -> c.getName() + "#" + c.getId()).toList() + " | " + SelfPlay.GAME_LABEL.get());
            }
        }
    }

    /*
     * *** EVERY BLOCK PLAN THAT LETS LETHAL THROUGH IS THE SAME PLAN: THE DEFENDER LOSES. *** The search carries the damage of the attackers it has left unblocked so far; once that
     * reaches the defender's life, one plan (the rest unblocked) stands for the whole subtree, since nothing chosen
     * later takes that damage back. Exact, and it frees the plan cap for the plans that keep the defender alive --
     * which a cut search, trying "unblocked" first, never reached: a defender low on life whose only answer is to
     * block everything would have no such plan among its responses, so an all-in attack it answers that way would be
     * valued as a won game.
     */


    /** This declaration's time by stage and its counts, for the SLOW row (a solver serves one declaration). */
    private long dLoop;
    private long dPlanSearch;
    private long dDefCut;
    private long dOutcomes;
    private long dThrow;
    private long dDom;
    private long dNet;
    private long dDeep;
    private long dCrack;
    private int dThrowTests;
    private int dDeepCalls;
    private int dDeepAdded;
    private int dCrackCalls;
    private int dOptions;
    private long dCombos;
    private int dPlanCaps;

    private int diagGame() {
        return agent == null ? -1 : agent.gameId();
    }

    /** This declaration's kind for the per-kind readout: live game or copy, our seat or theirs, dry or declared. */
    private int declKind() {
        final boolean live = GameSession.isLiveGame(me.getGame());
        final boolean ours = me.getGame().getRegisteredPlayers().indexOf(me) == ctl.seatIndex();
        return (live ? 0 : 4) + (ours ? 0 : 2) + (dry ? 1 : 0);
    }

    /** A suspended root's refine half is the same declaration as its prepare half: timed, not counted again. */
    private boolean refineHalf;

    private void slowRow(boolean attack, long ns) {
        SolverStats.rollBand(rollsThisDecl, ns);
        if (attack) {
            SolverStats.declKind(declKind(), ns, rollsThisDecl, !refineHalf);
        }
        if (SolverDiagnostics.DIAG.isEmpty() || ns < SolverDiagnostics.DIAG_SLOW_NS) {
            return;
        }
        SolverDiagnostics.diagRow("SLOW\t" + diagGame() + "\t" + me.getGame().getPhaseHandler().getTurn() + "\t" + (attack ? "attack" : "block")
                + "\t" + String.format("total_ms=%.0f options=%d combos=%d plan_caps=%d loop_ms=%.0f throw_ms=%.0f"
                        + " throw_tests=%d dom_ms=%.0f net_ms=%.0f states=%d rolls=%d deepen_ms=%.0f deepen_calls=%d"
                        + " deepen_added=%d crack_ms=%.0f crack_calls=%d plansearch_ms=%.0f defcut_ms=%.0f outcomes_ms=%.0f",
                ns / 1e6, dOptions, dCombos, dPlanCaps, dLoop / 1e6, dThrow / 1e6, dThrowTests, dDom / 1e6, dNet / 1e6,
                declValued, rollsThisDecl, dDeep / 1e6, dDeepCalls, dDeepAdded, dCrack / 1e6, dCrackCalls,
                dPlanSearch / 1e6, dDefCut / 1e6, dOutcomes / 1e6));
    }

    /**
     * What a capped search emitted: per plan, per attacker of {@code atk}, what it meets -- unblocked, eaten (dies,
     * kills nothing), traded, walled (neither dies), double-blocked, thrown (a blocker dies, it lives).
     */
    private String planMix(Combat combat, List<Card> atk, List<List<Card[]>> plans) {
        int unb = 0;
        int eat = 0;
        int trade = 0;
        int wall = 0;
        int dbl = 0;
        int thr = 0;
        final Set<Object> distinct = new HashSet<>();
        for (List<Card[]> p : plans) {
            final Map<Card, List<Card>> byA = new HashMap<>();
            for (Card[] pr : p) {
                byA.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
            }
            for (Card a : atk) {
                final List<Card> bl = byA.get(a);
                if (bl == null) {
                    unb++;
                    continue;
                }
                if (bl.size() > 1) {
                    dbl++;
                    continue;
                }
                final Band bd = band(combat, a, bl);
                if (bd.aDies()) {
                    if (bd.deadBlockers().isEmpty()) {
                        eat++;
                    } else {
                        trade++;
                    }
                } else if (bd.deadBlockers().isEmpty()) {
                    wall++;
                } else {
                    thr++;
                }
            }
            final CombatOverlay o = outcomeOf0(combat, p);
            distinct.add(outKey(o, true));
        }
        return String.format("distinct=%d unblocked=%d eaten=%d traded=%d walled=%d double=%d thrown=%d",
                distinct.size(), unb, eat, trade, wall, dbl, thr);
    }

    /** Roll keys the attack probe settled, so the declaration log can name their source. */
    private final Set<String> probeSettled = new HashSet<>();

    /*
     * *** A DEFENDER STARTS BY EATING WHAT IT CAN. *** Every block-plan search also
     * produces the plan in which each attacker some blocker kills and survives is eaten -- the most threatening first,
     * each by its cheapest such blocker -- and that plan is always among the responses valued, for the opponent's
     * blocks and for ours. The cheap prune ranks by material and life, and cut or ranked badly it could leave out the
     * one answer a competent defender makes first.
     *
     * <p>*** NEVER THROW MATERIAL AWAY FOR NOTHING. *** An attack option T is skipped when
     * it is an option S plus one attacker a (a plain attacker: no trigger that makes attacking itself matter) whose
     * FREE EATERS -- the defender's blockers that kill it and survive -- outnumber the other attackers of T that any
     * of them could block. Then one eater is spare whatever the defender does against the rest, so answering T with
     * its answer to S plus "the spare eats a" gives it everything S gave it and our creature besides: T is worth no
     * more than S under a value that counts material. Combat facts only -- no valuation, so nothing here spends the
     * engine rolls or leans on the value net. When the eaters could all be needed elsewhere, attacking with a may
     * overload the defender, and T is kept. Dropped options keep their original numbering (dropOption), as a replay's
     * prefix requires.
     */

    /*
     * *** AN ATTACK'S OWN TRIGGERS RESOLVE ONCE, BEFORE ANY BLOCK. *** An outcome
     * the gate sends to the engine ONLY for an attacker's own attack trigger is, when it would be rolled, first settled
     * by its attack's probe: the declaration and its triggers resolved once on a copy (CombatRollout.probeAttack,
     * seeded as every roll of that attack is), cached for the declaration. If the triggers changed nothing the overlay
     * models beyond tapping, evasion and who may block (SIMPLE), a response using a block they forbid is ruled out, as
     * its roll would rule it out, and any other takes the overlay's value -- no roll, nothing spent from the cap. LAZY:
     * an attack whose outcomes are cut before any would be rolled is never probed.
     *
     * <p>*** NO SIDE THROWS MATERIAL AWAY UNLESS IT CHANGES THE RACE. *** A block plan
     * in which some attacker survives while a blocker of it dies -- material given up for nothing, judged on the
     * overlay's own outcome, so a blocker that regenerates or survives is no throw -- is enumerated only if that block
     * changes the race against the same plan without it (those blockers stay home and take the damage): it flips who
     * wins the race, keeps the blocking side alive through the next attack, or wins the race a turn sooner. Every plan is judged on its own board, so a small attack and a
     * big one on the same board lose exactly the throws that do not move their races, and the pruned plans are never
     * valued or rolled. For the opponent's responses to our attacks and for our own blocks alike. Not judged: an
     * attacker on a planeswalker, one whose damage matters beyond the life total (a trigger a block stops:
     * {@link #blockStopsTrigger}; lifelink, infect, wither),
     * and a blocker whose death is worth something ({@link #deathWorthSomething}). Trades are never judged here.
     *
     * <p>*** THE RACE IS THE BOARD. *** Clocks read creatures and life, not hands, reach or draws: a throw that only
     * buys life against burn is pruned.
     *
     * <p>*** A RESPONSE THE DEFENDER NEVER PLAYS DOES NOT TAKE A PLACE IN ITS BUDGET. ***
     * The opponent's responses to one attack option are cut to its share of the valuation budget by a material/life
     * ranking, which can drop a real answer. First, every response DOMINATED for the defender by another one (the same
     * test as {@link #dominates}: no worse in any death, life total or damage, better in one) is dropped -- value-free,
     * so the budget is spent only on responses some value could prefer, and the ranking cuts only when those
     * outnumber the budget. Gated outcomes, whose values the engine may overturn, neither drop nor are dropped.
     *
     * <p>*** THE BUDGET GOES TO THE ATTACKS STILL IN CONTENTION (DEEPENING). *** Each attack option's responses are cut
     * to an even share of the budget before anything is valued, so an option the search cuts on its first response
     * holds as many slots as the one it picks, and the pick's value would be a minimum over a fraction of the
     * defender's real answers. The answers the cut left out are kept, ranked as the cut ranked them. After the bound
     * and refine pass, the option with the highest value is taken: valued exactly over what it has if its value is
     * only a bound, else given its next answers. Repeated until the leader is exact with nothing left out -- its value
     * then beats every other option's upper bound, so it is the pick an unbudgeted search would make -- or
     * DEEP_BUDGET more responses have been added.
     *
     * <p>*** CRACK-BACK NEEDS NO VALUATION, SO IT COMES FIRST. *** Whether the
     * opponent has lethal on board next turn after an outcome is read off the board the outcome leaves, and for an
     * outcome the overlay is trusted with (not gated) that board is exact. So before anything is valued, every attack
     * option is checked against those of its responses, and one open to lethal after any of them is dropped -- the
     * veto loop does not value, deepen and roll an attack only to throw it away, once per vetoed pick. If every
     * option is open, none is dropped and the loop is skipped: the solver's own pick stands, as the loop concluded
     * after vetoing them all. A gated outcome is judged on the board the engine resolves, which takes a roll: those
     * stay with the loop, which checks the leader before deepening it.
     *
     * <p>*** THE ATTACK CAP HOLDS ONLY ATTACKS STILL WORTH A SEARCH. *** Every combination of our attacking classes,
     * cut at {@link #MAX_ATTACKS} in the order they were built, would leave the cheapest creatures home in every option
     * kept past seven classes, and give each option, however hopeless, a slot and an equal share of the plan budget.
     * So, before any option takes a slot: a creature with nothing to lose (below) attacks in every option; a creature
     * the defender can eat for free whatever else attacks (the free-eat rule, its eating groups outnumbering every other eligible attacker they could block) is
     * home in every option; and an option open to a lethal crack-back after "no blocks" -- the response that leaves
     * the defender every creature, exact when not gated -- is skipped. The remaining combinations are visited in a
     * fixed order that favours no class (by a hash of the attackers), and the first {@link #MAX_ATTACKS} legal ones are
     * kept; if every one is open to a crack-back, the cap keeps the first ones regardless, and the solver's own pick
     * stands. A board with planeswalker targets enumerates every combination up to the cap.
     */
    static final int GEN_MAX = 4096;
    /*
     * *** A LEADING OPTION'S PLAN SEARCH IS NOT CUT AT ITS SHARE. *** Each option's block-plan search is capped at its
     * share of the plan budget. When deepening has given the leading option
     * every response that search produced and the search had stopped at its cap, the search is run again for that
     * option alone with four times the cap, and the new responses (dominated ones dropped, already valued ones
     * skipped) join its queue -- until the search ends under its cap or reaches REGROW_MAX plans.
     */
    static final int REGROW_MAX = 9600;
    static final int DEEP_BUDGET = BUDGET;
    /*
     * *** A CREATURE WITH NOTHING TO LOSE ATTACKS. *** One that stays a blocker
     * anyway (vigilance) or never is one (can't block), has no trigger (nor, without vigilance, a tap ability), and cannot be dealt lethal damage by all the
     * defender's creatures that could block it together (none with deathtouch) only ever adds damage or eats a
     * blocker by attacking; an option that leaves it home is dropped when the same option with it is enumerated. Not
     * applied on a board where an attack's size matters to a trigger of ours (an "attacks alone" card) or combat is
     * taxed.
     */
    /** Per declaration: each probed attack (by its roll key's attack part), null when its probe could not run. */
    private final Map<String, java.util.Optional<CombatRollout.AttackProbe>> probeCache = new HashMap<>();
    /** The eat-first plan of the block-plan search just run (null when there is none, or it was not legal). */
    private List<Card[]> lastEatPlan;

    /** Stats of this declaration's legal attack options (null unless -Daz.trace=solverstats): [plans, cap, kept, valued]. */
    /** The attack declaration in progress: its options' parallel lists. */
    private OptionTable opts;

    /** A recorded block decision's notes: the block plans the search kept, best valued first, the pick marked. */
    private static void blockNotes(List<List<Card[]>> kept, float[] v, int best) {
        final Integer[] ord = new Integer[kept.size()];
        for (int i = 0; i < ord.length; i++) {
            ord[i] = i;
        }
        java.util.Arrays.sort(ord, (x, y) -> Float.compare(v[y], v[x]));
        for (int k = 0; k < ord.length && k < 16; k++) {
            final int i = ord[k];
            DecisionRecord.Notes.add(String.format(java.util.Locale.ROOT, "[block] %+.4f %s%s", v[i],
                    plansText(kept.get(i)), i == best ? "  <- pick" : ""));
        }
    }

    static String plansText(List<Card[]> plan) {
        if (plan.isEmpty()) {
            return "no blocks";
        }
        final StringBuilder sb = new StringBuilder();
        for (Card[] pr : plan) {
            sb.append(pr[1].getName()).append(">").append(pr[0].getName()).append(", ");
        }
        return sb.substring(0, sb.length() - 2);
    }
    /** The block-plan search in progress: its combat (for unblocked damage) and its lethal bound. */
    private Combat dfsCombat;
    private int dfsLife = Integer.MAX_VALUE;

    /**
     * *** BLOCKS FIRST, "UNBLOCKED" LAST. *** The search is cut at the plan cap, so what it tries first is what gets
     * valued: trying each attacker unblocked first filled the cap with open plans and never reached the full blocks a
     * defender facing lethal must make. "No blocks" is added before the search, so nothing is lost at the other end.
     */
    private Set<String> bandSigSeen;

    private void countBandDup(List<Card[]> plan) {
        final Map<Integer, List<String>> byAttacker = new java.util.TreeMap<>();
        final Map<Integer, Card> att = new HashMap<>();
        for (Card[] p : plan) {
            byAttacker.computeIfAbsent(p[0].getId(), k -> new ArrayList<>()).add(structuralKey(p[1]));
            att.put(p[0].getId(), p[0]);
        }
        final List<String> bandsSig = new ArrayList<>();
        for (Map.Entry<Integer, List<String>> e : byAttacker.entrySet()) {
            final List<String> bl = e.getValue();
            java.util.Collections.sort(bl);
            final GameEntity tgt = defenderOf(dfsCombat, att.get(e.getKey()));
            bandsSig.add(structuralKey(att.get(e.getKey())) + (tgt instanceof Card ? "@" + tgt.getId() : "") + "<" + bl);
        }
        java.util.Collections.sort(bandsSig);
        SolverStats.BAND_LEAVES.incrementAndGet();
        if (!bandSigSeen.add(String.join("|", bandsSig))) {
            SolverStats.BAND_DUPS.incrementAndGet();
        }
    }

    // dfs (below) starts with GameSession.haltCheck(): the fourth choke point. The block-plan search is pure combinatorics,
    // capped by the plans it KEEPS, not the nodes it visits, so on a huge board one call runs for many minutes with no
    // net call and no Forge step -- a retired game's thread would run it to the end.
    private void dfs(List<Card> order, int i, Map<Card, List<Option>> opts, Set<Integer> used,
                     List<Card[]> cur, List<List<Card[]>> out, Player defender, boolean[] sameAsPrev, int[] choice,
                     int through) {
        GameSession.haltCheck();
        if (out.size() >= planCap || ++dfsNodes > DFS_NODE_CAP) {
            return;
        }
        if (i == order.size()) {
            if (!cur.isEmpty() && (rawWalk || !throwPruned(cur, defender))) {  // the empty plan is already in
                if (bandSigSeen != null) {
                    countBandDup(cur);
                }
                out.add(new ArrayList<>(cur));
                if (rawPlanOpts != null) {
                    rawPlanOpts.add(curOpts.clone());
                }
            }
            return;
        }
        final Card a = order.get(i);
        final int lo = sameAsPrev[i] ? choice[i - 1] : -1;       // non-decreasing within a class
        final List<Option> ol = opts.get(a);
        for (int oi = Math.max(0, lo); oi < ol.size(); oi++) {
            final Option o = ol.get(oi);
            if (curOpts != null) {
                curOpts[i] = o;
            }
            final List<List<Card>> alts = !rawWalk ? fills(o.slots, used, cur) : null;
            for (int f = 0; alts == null ? f < 1 : f < alts.size(); f++) {
                final List<Card> picked;
                if (alts != null) {
                    picked = alts.get(f);
                } else {
                    picked = new ArrayList<>();
                    boolean ok = true;
                    for (List<Card> cls : o.slots) {
                        Card pick = null;
                        if (rawWalk) {
                            // the shared walk enumerates classes, not members: a class is taken at most as often as it
                            // has members, and a branch assigns the members themselves by matching
                            int n = rawClassUse.getOrDefault(cls, 0);
                            for (Card b : picked) {
                                n += cls.contains(b) ? 1 : 0;
                            }
                            if (n < cls.size()) {
                                pick = cls.get(n);
                            }
                        } else {
                            for (Card b : cls) {
                                if (!used.contains(b.getId()) && !picked.contains(b)) {
                                    pick = b;
                                    break;
                                }
                            }
                        }
                        if (pick == null) {
                            ok = false;
                            break;
                        }
                        picked.add(pick);
                    }
                    if (!ok) {
                        continue;
                    }
                }
                // a creature already blocking stays in used for the attacker it blocked first: only a fresh one is
                // taken out again on the way back
                final List<Card> fresh = new ArrayList<>(picked.size());
                for (Card b : picked) {
                    if (used.add(b.getId())) {
                        fresh.add(b);
                    }
                    cur.add(new Card[]{a, b});
                }
                choice[i] = oi;
                if (rawWalk) {
                    for (List<Card> cls : o.slots) {
                        rawClassUse.merge(cls, 1, Integer::sum);
                    }
                }
                dfs(order, i + 1, opts, used, cur, out, defender, sameAsPrev, choice, through);
                if (rawWalk) {
                    for (List<Card> cls : o.slots) {
                        rawClassUse.merge(cls, -1, Integer::sum);
                    }
                }
                for (Card b : fresh) {
                    used.remove(b.getId());
                }
                for (int q = 0; q < picked.size(); q++) {
                    cur.remove(cur.size() - 1);
                }
            }
        }
        if (lo < 0) {
            choice[i] = -1;
            if (curOpts != null) {
                curOpts[i] = null;
            }
            final int t = through + (defenderOf(dfsCombat, a) instanceof Player ? unblocked(dfsCombat, a) : 0);
            if (t >= dfsLife) {
                // the lethal collapse: this plan, with the rest unblocked, stands for every plan below it
                SolverStats.LETHAL_COLLAPSED.incrementAndGet();
                if (!cur.isEmpty() && out.size() < planCap && (rawWalk || !throwPruned(cur, defender))) {
                    out.add(new ArrayList<>(cur));
                    if (rawPlanOpts != null) {
                        final Option[] rec = curOpts.clone();
                        java.util.Arrays.fill(rec, i, rec.length, null);
                        rawPlanOpts.add(rec);
                    }
                }
                return;
            }
            dfs(order, i + 1, opts, used, cur, out, defender, sameAsPrev, choice, t);   // leave it unblocked
        }
    }

    /**
     * The throw prune at the moment a plan is complete: a pointless throw is dropped before it is emitted, so it
     * never takes a place under the plan cap from a plan that is really played.
     */
    private boolean throwPruned(List<Card[]> cur, Player defender) {
        if (Ablation.off(Ablation.Part.THROWPRUNE, ctl.seatIndex()) || !pointlessThrow(dfsCombat, cur, defender)) {
            return false;
        }
        SolverStats.THROWS_DROPPED.incrementAndGet();
        return true;
    }

    /**
     * (blocker dies, attacker dies, damage through) for a lone block, via Forge's predictions, and on our attack what our
     * tricks can aim at the blocker ({@link #trickReach}).
     */
    private String singleSignature(Combat combat, Card a, Card b) {
        final Band bd = band(combat, a, List.of(b));
        final int life = b.hasKeyword(Keyword.LIFELINK) ? CardStats.damage(b) : 0;
        final String dyn = isDynamic(b) ? ("#" + dynId(b)) : "";
        return (bd.deadBlockers.isEmpty() ? "s" : "D") + (bd.aDies ? "K" : "k") + bd.through
                + "/" + life + dyn + trickReach(a, b);
    }

    /** The targeted link of each of our catalogued tricks that targets, for {@link #trickReach}; built on first use. */
    private List<forge.game.spellability.SpellAbility> ourAimedTricks;

    /**
     * *** BLOCKERS OUR TRICKS TREAT DIFFERENTLY ARE NOT INTERCHANGEABLE. *** A single block's outcome class is played by
     * its cheapest member, and the trick search then works on that member alone. Two blockers that end the block the
     * same way can differ in what our tricks can do to them: Harm's Way can send a Great Sable Stag's damage back onto
     * the Stag, and cannot target a Black Knight (protection from white). Merged, the class stood for the one our trick
     * punishes, and the attack was valued as if that were the only such block the defender had. So on our attack each of
     * our tricks that targets marks whether it can target the blocker, and blockers that differ in a mark are separate
     * classes. Their attacks are not split here: their hand is read, never known.
     */
    private String trickReach(Card a, Card b) {
        if (!me.equals(a.getController())) {
            return "";
        }
        if (ourAimedTricks == null) {
            ourAimedTricks = new ArrayList<>();
            for (CombatTricks.Entry e : CombatTricks.catalogue(me, true)) {
                final forge.game.spellability.SpellAbility t = CombatTricks.redirectTargeting(e.sa());
                if (t != null) {
                    ourAimedTricks.add(t);
                }
            }
        }
        if (ourAimedTricks.isEmpty()) {
            return "";
        }
        final StringBuilder k = new StringBuilder("/t");
        for (forge.game.spellability.SpellAbility t : ourAimedTricks) {
            k.append(CombatTricks.canTargetLive(t, b, me) ? '1' : '0');
        }
        return k.toString();
    }

    // ================================================================== memoised band outcomes
    //
    // *** A BAND IS PREDICTED ONCE PER DECLARATION. *** An attacker's fate and its blockers' depend
    // on that band (the attacker and who blocks it), not on how the other attackers are blocked, so
    // (attacker id, sorted blocker ids) keys Forge's predictions -- computed on the live Combat with
    // that band alone assigned, then removed. Every plan's outcome is then composed from bands
    // without touching the Combat again. The same memo feeds the class signatures and the pruning
    // heuristic.

    /** {@code aDeals}: the attacker deals combat damage at all (false when first strikers kill it first). */
    /**
     * One attacker's fight. {@code blockerDamage}: the damage marked on each SURVIVING blocker; {@code dealtTo}: the damage
     * each blocker is dealt, after prevention, the dead included (an Arcbond's arc is that amount, however lethal).
     */
    private record Band(boolean aDies, int toA, int through, List<Card> deadBlockers,
                        Map<Integer, Integer> blockerDamage, Map<Player, Integer> blockerLifelink, boolean aDeals,
                        Map<Integer, Integer> dealtTo, int[] killSets, int kill) {}

    private static final int[] NO_KILLS = new int[0];

    /**
     * *** THE ATTACKER'S KILL, FORCED. *** Attacker id to the set of its blockers it kills (a mask over its band's
     * blockers in id order, DamageSplit.killSets), while one of an outcome's other divisions is composed (outcomeOf);
     * null otherwise. Part of every band key it changes.
     */
    private Map<Integer, Integer> division;

    private final Map<String, Band> bands;  // from the Live group (searchRoot)
    /**
     * The same memo keyed by a packed long (attacker id, up to two sorted blocker ids) wherever one fits -- no String
     * built per lookup, hit or miss. A band with more blockers, an id past 21 bits or a planeswalker target keeps the
     * String key. The same bands, so the same numbers.
     */
    private final LongObjMap<Band> bandsL;  // from the Live group (searchRoot)

    /** The packed key of a band, or -1 when it does not fit (more than two blockers, or an id past 21 bits). */
    private static long bandLongKey(int a, int[] sortedIds) {
        if (sortedIds.length > 2 || a < 0 || a >= (1 << 21)) {
            return -1L;
        }
        long k = (long) a << 42;
        for (int i = 0; i < sortedIds.length; i++) {
            final int b = sortedIds[i];
            if (b < 0 || b >= (1 << 21) - 1) {
                return -1L;
            }
            k |= (long) (b + 1) << (21 * (1 - i));       // +1: a missing blocker is 0, so 0, 1 and 2 blockers differ
        }
        return k;
    }
    private final Map<Integer, Integer> unblockedDamage;  // from the Live group (searchRoot)

    private static List<Card> byId(List<Card> bl) {
        if (bl.size() < 2) {
            return bl;
        }
        for (int i = 1; i < bl.size(); i++) {
            if (bl.get(i - 1).getId() > bl.get(i).getId()) {
                final List<Card> s = new ArrayList<>(bl);
                s.sort(Comparator.comparingInt(Card::getId));
                return s;
            }
        }
        return bl;
    }

    private Band band(Combat combat, Card a, List<Card> bl0) {
        // *** A BAND IS A FUNCTION OF ITS BLOCKERS, NOT OF THE ORDER THEY WERE LISTED IN. *** The attacker's damage is
        // predicted down a blocker order, and every table here keys a band by its blocker SET: so it is predicted with
        // its blockers in id order, whichever order the caller listed them in, or the first caller's order would decide
        // which blockers die for every later caller of the same set.
        final List<Card> bl = byId(bl0);
        // *** AN ATTACK TRIGGER'S PUMP IS PART OF THE ATTACKER'S STATE IN EVERY BAND KEY. *** computeBand lays it on
        // (attackPump), so the one band table, the trick bands and the cross-turn fight table each key it with the card
        final Pump ap = attackPump(combat, a);
        final Integer forced = division == null ? null : division.get(a.getId());
        final String apk = (ap == NO_PUMP ? "" : "^" + ap.key()) + (forced == null ? "" : "/k" + forced);
        if (trickMode && (trickTouched.containsKey(a.getId()) || bl.stream().anyMatch(b -> trickTouched.containsKey(b.getId())))) {
            // the cards carry this leaf's pumps: keyed by them as well
            final StringBuilder k = new StringBuilder().append(a.getId()).append(apk).append(java.util.Arrays.toString(trickTouched.get(a.getId())))
                    .append(trickKw.getOrDefault(a.getId(), ""));
            for (Card b : bl) {
                k.append(';').append(b.getId()).append(java.util.Arrays.toString(trickTouched.get(b.getId())))
                        .append(trickKw.getOrDefault(b.getId(), ""));
            }
            final String key = k.toString();
            final Band hit = trickBands.get(key);
            if (hit != null) {
                return hit;
            }
            final Band bd = computeBand(combat, a, bl);
            trickBands.put(key, bd);
            return bd;
        }
        final int[] ids = new int[bl.size()];
        for (int i = 0; i < ids.length; i++) {
            ids[i] = bl.get(i).getId();
        }
        java.util.Arrays.sort(ids);
        // The attacker's target is an input of Forge's predictions, and within one attack declaration the same attacker
        // can be on the player in one option and on a planeswalker in the next: keyed apart. On the player it adds
        // nothing, so a declaration without planeswalker targets keeps its old keys.
        final GameEntity tgt = defenderOf(combat, a);
        final Card onWalker = tgt instanceof Card ? (Card) tgt : null;
        final long lk = onWalker == null && ap == NO_PUMP && forced == null ? bandLongKey(a.getId(), ids) : -1L;
        final String key = lk >= 0 ? null : a.getId() + apk + ":" + java.util.Arrays.toString(ids)
                + (onWalker == null ? "" : "@" + onWalker.getId());
        final Band hit = lk >= 0 ? bandsL.get(lk) : bands.get(key);
        if (hit != null) {
            if (XAUDIT == 1 && !besideRun) {
                // the audit predicts the band again beside the hit, and counts the draws that prediction makes
                final long[] drawn = {0L};
                final Object fresh = fightBeside(() -> {
                    final long d0 = forge.util.MyRandom.draws();
                    final Band f = computeBand(combat, a, bl);
                    drawn[0] = forge.util.MyRandom.draws() - d0;
                    return GBand.of(f, bl).canon();
                });
                FightTable.LIVE_AUDITED.increment();
                FightTable.LIVE_DRAWS.add(drawn[0]);
                if (fresh != null && !GBand.of(hit, bl).canon().equals(fresh)) {
                    FightTable.LIVE_MISMATCH.increment();
                    mismatch("band", (lk >= 0 ? Long.toString(lk) : key) + " " + a.getName() + " power "
                            + a.getNetPower() + "/" + a.getNetToughness() + " trick=" + trickMode + " step=" + (step != null)
                            + " division=" + division + " game=" + System.identityHashCode(me.getGame()) + " at "
                            + java.util.Arrays.stream(new Throwable().getStackTrace()).skip(1).limit(9)
                            .map(f -> f.getMethodName() + ":" + f.getLineNumber())
                            .collect(java.util.stream.Collectors.joining("<")), GBand.of(hit, bl).canon(), fresh);
                }
            }
            return hit;
        }
        final Band bd = fightTableBand(combat, a, bl, onWalker, apk);
        putBand(lk, key, bd);
        return bd;
    }

    /** A stored fight, its blockers by POSITION and the life it gains by SEAT: rebuilt on the asking game's objects. */
    /** A stored fight, with the draws its prediction made on the search's generator ({@code draws}, -1 when the
     *  generator that made it did not count): a hit replays them, so the stream is where the prediction leaves it. */
    private record GBand(boolean aDies, int toA, int through, boolean[] dead, int[] dmg, int[] llSeat, int[] llAmt,
                         boolean aDeals, long draws, int[] dealt, int[] kills, int kill) {
        static GBand of(Band b, List<Card> bl) {
            return of(b, bl, -1L);
        }

        static GBand of(Band b, List<Card> bl, long draws) {
            final boolean[] dead = new boolean[bl.size()];
            final int[] dmg = new int[bl.size()];
            final int[] dealt = new int[bl.size()];
            for (int i = 0; i < bl.size(); i++) {
                final Card c = bl.get(i);
                dead[i] = b.deadBlockers().contains(c);
                dmg[i] = b.blockerDamage().getOrDefault(c.getId(), -1);
                dealt[i] = b.dealtTo().getOrDefault(c.getId(), 0);
            }
            final int[] ls = new int[b.blockerLifelink().size()];
            final int[] la = new int[ls.length];
            int k = 0;
            for (Map.Entry<Player, Integer> e : b.blockerLifelink().entrySet()) {
                ls[k] = seatOf(e.getKey());
                la[k++] = e.getValue();
            }
            return new GBand(b.aDies(), b.toA(), b.through(), dead, dmg, ls, la, b.aDeals(), draws, dealt, b.killSets(),
                    b.kill());
        }

        Band to(List<Card> bl, Game g) {
            final List<Card> deadC = new ArrayList<>();
            final Map<Integer, Integer> dm = new HashMap<>();
            final Map<Integer, Integer> dt = new HashMap<>();
            for (int i = 0; i < bl.size(); i++) {
                if (dead[i]) {
                    deadC.add(bl.get(i));
                }
                if (dmg[i] >= 0) {
                    dm.put(bl.get(i).getId(), dmg[i]);
                }
                if (dealt[i] > 0) {
                    dt.put(bl.get(i).getId(), dealt[i]);
                }
            }
            final Map<Player, Integer> ll = new HashMap<>();
            for (int i = 0; i < llSeat.length; i++) {
                ll.put(g.getPlayers().get(llSeat[i]), llAmt[i]);
            }
            return new Band(aDies, toA, through, deadC, dm, ll, aDeals, dt, kills, kill);
        }

        String canon() {
            final StringBuilder sb = new StringBuilder().append(aDies).append(',').append(aDeals).append(',').append(toA)
                    .append(',').append(through).append(',').append(java.util.Arrays.toString(dead))
                    .append(java.util.Arrays.toString(dmg)).append(java.util.Arrays.toString(dealt))
                    .append(java.util.Arrays.toString(kills)).append('k').append(kill);
            final java.util.TreeMap<Integer, Integer> ll = new java.util.TreeMap<>();
            for (int i = 0; i < llSeat.length; i++) {
                ll.put(llSeat[i], llAmt[i]);
            }
            return sb.append(ll).toString();
        }
    }

    /** the band from the JVM's fight table, predicted and stored when it is not there. */
    private Band fightTableBand(Combat combat, Card a, List<Card> bl, Card onWalker, String apk) {
        final StringBuilder xs = new StringBuilder(fightCtx()).append('|');
        String s = sigG(a);
        boolean keyable = s != null;
        xs.append(s).append(apk).append('|');
        for (Card b : bl) {
            s = sigG(b);
            keyable &= s != null;
            xs.append(s).append(';');
        }
        if (onWalker != null) {
            s = sigG(onWalker);
            keyable &= s != null;
            xs.append("|@").append(s);
        }
        if (!keyable) {
            FightTable.UNKEYABLE.increment();
            return computeBand(combat, a, bl);
        }
        final String k = xs.toString();
        final GBand x0 = (GBand) FightTable.BANDS.get(k);
        // *** A HIT REPLAYS THE PREDICTION'S DRAWS. *** The table is shared by every game and thread of the JVM, so whether
        // a fight is a hit depends on what other games met first; a hit that skipped the prediction's draws left the
        // search's generator somewhere else, and every later draw of the search with it. An entry whose count is unknown
        // (made where the generator did not count) is predicted again where it does.
        final GBand x = x0 != null && x0.draws() < 0 && forge.util.MyRandom.draws() >= 0 ? null : x0;
        if (x != null) {
            if (tableAuditTick()) {
                // the audit recomputes beside the hit; the search plays on the hit either way
                final Object fresh = fightBeside(() -> GBand.of(computeBand(combat, a, bl), bl).canon());
                FightTable.AUDITED.increment();
                if (fresh != null && !x.canon().equals(fresh)) {
                    FightTable.MISMATCH.increment();
                    mismatch("fight", k, x.canon(), fresh);
                }
            } else {
                FightTable.HITS.increment();
            }
            forge.util.MyRandom.burn(x.draws());
            return x.to(bl, me.getGame());
        }
        final long d0 = forge.util.MyRandom.draws();
        final Band bd = computeBand(combat, a, bl);
        final long drawn = d0 < 0 ? -1L : forge.util.MyRandom.draws() - d0;
        FightTable.MISSES.increment();
        if (!besideRun) {                                  // a diagnostic's prediction never seeds the JVM's table
            FightTable.capCheck();
            FightTable.BANDS.put(k, GBand.of(bd, bl, drawn));
        }
        return bd;
    }

    /**
     * Every XAUDIT-th hit in the JVM's fight table is recomputed BESIDE the hit and compared; the
     * search plays on the hit. Not while a diagnostic runs beside the search, whose hits would move the count.
     */
    private boolean tableAuditTick() {
        return XAUDIT > 0 && !besideRun && FightTable.AUDIT_TICK.getAndIncrement() % XAUDIT == 0;
    }

    /**
     * The fight table audit's fresh prediction: on a generator of its own, with the band memos it fills put back and
     * nothing written to the JVM's table, so the search continues as it would after a plain hit. Null if it failed.
     */
    private <T> T fightBeside(java.util.function.Supplier<T> fresh) {
        final Map<String, Band> bands0 = new HashMap<>(bands);
        final Object[] bandsL0 = bandsL.snapshot();
        final Map<String, Band> trickBands0 = new HashMap<>(trickBands);
        final java.util.Random prior = forge.util.MyRandom.getRandom();
        final boolean was = besideRun;
        besideRun = true;
        forge.util.MyRandom.setRandom(new forge.util.MyRandom.CountingRandom(BESIDE_SEED));
        try {
            return fresh.get();
        } catch (RuntimeException e) {
            besideFailed("solvermemoaudit", e);
            return null;
        } finally {
            forge.util.MyRandom.setRandom(prior);
            besideRun = was;
            bands.clear();
            bands.putAll(bands0);
            bandsL.restore(bandsL0);
            trickBands.clear();
            trickBands.putAll(trickBands0);
        }
    }

    /** unblocked damage from the JVM's table; {@code target} is the seat ("p") or a walker's signature. */
    private int fightTableUnblocked(Card a, String target, java.util.function.IntSupplier fresh) {
        final String sa = sigG(a);
        if (sa == null || target == null) {
            FightTable.UNKEYABLE.increment();
            return fresh.getAsInt();
        }
        final String k = fightCtx() + "|" + sa + "|" + target;
        final long[] x0 = FightTable.UNBLOCKED.get(k);
        // a hit replays the prediction's draws, as a fight's does (fightTableBand)
        final long[] x = x0 != null && x0[1] < 0 && forge.util.MyRandom.draws() >= 0 ? null : x0;
        if (x != null) {
            if (tableAuditTick()) {
                final Integer v = fightBeside(fresh::getAsInt);
                FightTable.AUDITED.increment();
                if (v != null && x[0] != v) {
                    FightTable.MISMATCH.increment();
                    mismatch("unblocked", k, (int) x[0], v);
                }
            } else {
                FightTable.U_HITS.increment();
            }
            forge.util.MyRandom.burn(x[1]);
            return (int) x[0];
        }
        final long d0 = forge.util.MyRandom.draws();
        final int v = fresh.getAsInt();
        final long drawn = d0 < 0 ? -1L : forge.util.MyRandom.draws() - d0;
        FightTable.U_MISSES.increment();
        if (!besideRun) {
            FightTable.capCheck();
            FightTable.UNBLOCKED.put(k, new long[]{v, drawn});
        }
        return v;
    }

    private void putBand(long lk, String key, Band bd) {
        if (lk >= 0) {
            bandsL.put(lk, bd);
        } else {
            bands.put(key, bd);
        }
    }

    /**
     * the power attacker {@code a}'s own attack triggers add in this attack option (TriggerClass
     * AttackPump), 0 when it has none or this is not our attack declaration. Its attack triggers resolve before
     * blocks, so every prediction of its combat -- its bands, its unblocked damage, so the defender's block search
     * and the outcome alike -- is made with the pump on; game copies are made outside those predictions and resolve
     * the trigger themselves. A counted pump counts this option's attackers (the live combat's), less "attacking",
     * which they all are. Per combat state.
     */
    /**
     * What the attack's own "whenever ... attacks" triggers do to one attacker before blocks (TriggerClass.AttackPump):
     * power and toughness until end of turn, +1/+1 counters (kept after combat), keywords. {@link #NO_PUMP} when none.
     */
    private record Pump(int p, int t, int counters, java.util.SortedSet<String> kws) {
        boolean menace() {
            return kws.contains("Menace");
        }

        String key() {
            return p + "/" + t + "c" + counters + kws;
        }
    }

    private static final Pump NO_PUMP = new Pump(0, 0, 0, new java.util.TreeSet<>());

    /**
     * {@code a}'s pump from the attack triggers of this attack option: its own (a pump, a counter, a keyword, "while you
     * control ...") and every attacker's team pump whose filter keeps it. NO_PUMP when none, or when this is not our
     * attack declaration (blocking, the triggers have resolved on the cards already). Per combat state.
     */
    private Pump attackPump(Combat combat, Card a) {
        if (!declaringAttack) {
            return NO_PUMP;
        }
        final Pump have = attackPumpMemo.get(a.getId());
        if (have != null) {
            return have;
        }
        int p = 0;
        int t = 0;
        int counters = 0;
        final java.util.SortedSet<String> kws = new java.util.TreeSet<>();
        try {
            final List<Card> atk = attackersNow(combat);
            for (Card h : atk) {
                for (forge.game.trigger.Trigger tr : h.getTriggers()) {
                    final TriggerClass.AttackPump ap = combatMode(tr) ? TriggerClass.attackPump(h, tr) : null;
                    if (ap == null || (ap.all() == null && h.getId() != a.getId())) {
                        continue;
                    }
                    if (ap.all() != null && !a.isValid(ap.all(), h.getController(), h, null)) {
                        continue;
                    }
                    if (ap.present() != null && !tr.requirementsCheck(me.getGame())) {
                        continue;                          // its condition does not hold as the attack is declared
                    }
                    t += ap.def();
                    counters += ap.counters();
                    kws.addAll(ap.kws());
                    final String att = ap.att();
                    if (att.matches("[+-]\\d+")) {
                        p += Integer.parseInt(att.startsWith("+") ? att.substring(1) : att);
                        continue;
                    }
                    final String filter = h.getSVar(att.substring(1)).trim().substring("Count$Valid ".length()).trim();
                    final int dot = filter.indexOf('.');
                    final String type = dot < 0 ? filter : filter.substring(0, dot);
                    final List<String> keep = new ArrayList<>();
                    for (String prop : (dot < 0 ? "" : filter.substring(dot + 1)).split("\\+")) {
                        if (!prop.isEmpty() && !"attacking".equals(prop)) {
                            keep.add(prop);
                        }
                    }
                    final String f2 = keep.isEmpty() ? type : type + "." + String.join("+", keep);
                    for (Card c : atk) {
                        if (c.isValid(f2, h.getController(), h, null)) {
                            p++;
                        }
                    }
                }
            }
            // a permanent's "whenever you attack" pump this option aims at a (withTriggerTargets)
            for (Map.Entry<Card, GameEntity> e : currentTrig.entrySet()) {
                final HostPump hp = e.getValue() instanceof Card x && x.getId() == a.getId() ? hostPump(e.getKey()) : null;
                if (hp == null || !hostPumpFires(hp, atk)) {
                    continue;
                }
                final TriggerClass.AttackPump ap = hp.tp().pump();
                p += Integer.parseInt(ap.att().startsWith("+") ? ap.att().substring(1) : ap.att());
                t += ap.def();
                counters += ap.counters();
                kws.addAll(ap.kws());
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.attackPump", e);
            attackPumpUnread.add(a.getId());
            p = t = counters = 0;
            kws.clear();
        }
        final Pump out = p == 0 && t == 0 && counters == 0 && kws.isEmpty() ? NO_PUMP : new Pump(p, t, counters, kws);
        attackPumpMemo.put(a.getId(), out);
        if (out != NO_PUMP) {
            SolverStats.ATTACK_PUMPS.incrementAndGet();
        }
        return out;
    }

    /**
     * Can {@code a} be blocked by {@code n} creatures: Forge's rule, with the menace an attack trigger gives it
     * (attackPump) -- the card does not carry it until the trigger resolves.
     */
    private boolean blockableWith(Card a, int n, Combat combat) {
        if (n < 2 && attackPump(combat, a).menace()) {
            return false;
        }
        return CombatUtil.canAttackerBeBlockedWithAmount(a, n, combat);
    }

    /** Lays {@code ap} on {@code a} for one prediction: undone by {@link #unpump}. Returns the timestamp. */
    private static long pumpOn(Card a, Pump ap) {
        final long ts = TRICK_TS.incrementAndGet();
        a.addPTBoost(ap.p() + ap.counters(), ap.t() + ap.counters(), ts, 0L);
        if (!ap.kws().isEmpty()) {
            a.addChangedCardKeywords(new ArrayList<>(ap.kws()), List.of(), false, ts, null, false);
            a.updateKeywordsCache();
        }
        return ts;
    }

    private static void unpump(Card a, Pump ap, long ts) {
        a.removePTBoost(ts, 0L);
        if (!ap.kws().isEmpty()) {
            a.removeChangedCardKeywords(ts, 0L, false);
            a.updateKeywordsCache();
        }
    }

    private final Map<Integer, Pump> attackPumpMemo = new HashMap<>();
    /** Attackers whose pump could not be read: their attack trigger stays with the engine (needsEngine). */
    private final Set<Integer> attackPumpUnread = new HashSet<>();

    /**
     * Forge's predictions for one band, on the live Combat with that band alone assigned (then restored), the
     * attacker's attack-trigger pump laid on for them.
     */
    private Band computeBand(Combat combat, Card a, List<Card> bl) {
        final Pump ap = attackPump(combat, a);
        final boolean pumped = ap != NO_PUMP;
        final long ts = pumped ? pumpOn(a, ap) : 0L;      // the timestamps run negative: never a sentinel
        LureMemo.suspend();                                // this assigns blockers to the live combat, then restores
        try {
            return computeBandInner(combat, a, bl);
        } finally {
            LureMemo.resume();
            if (pumped) {
                unpump(a, ap, ts);
            }
        }
    }

    private Band computeBandInner(Combat combat, Card a, List<Card> bl) {
        final List<Card> added = new ArrayList<>();
        final CardCollection prior = new CardCollection(combat.getBlockers(a));
        for (Card b : prior) {
            combat.removeBlockAssignment(a, b);
        }
        try {
            for (Card b : bl) {
                combat.addBlocker(a, b);
                added.add(b);
            }
            final boolean aDies = ComputerUtilCombat.attackerWouldBeDestroyed(me, a, combat);
            final int power = Math.max(0, CardStats.damage(a));
            int toA = 0;
            final List<Card> dead = new ArrayList<>();
            final Map<Integer, Integer> dmg = new HashMap<>();
            final Map<Player, Integer> ll = new HashMap<>();
            // *** A MULTI-BLOCK SPLITS ONE ATTACKER'S DAMAGE. *** Forge's predictor judges each blocker as if the whole
            // attack were assigned to it, so a 1-power attacker double-blocked by two 2/1s "killed" both. A blocker in
            // a multi-block dies only if the predictor allows it (indestructible, regeneration, protection, a first
            // striker killing the attacker first all stay its call) AND our damage assignment -- exactly lethal down
            // the blocker order, the live seat's rule -- actually gives it lethal damage.
            // *** A CREATURE KILLED IN THE FIRST-STRIKE STEP DEALS NO REGULAR DAMAGE. *** No damage to its opponents,
            // no lifelink, no trample. The attacker is killed first when the blockers' first-strike damage alone is
            // lethal to it (any damage, with deathtouch). It is then out of combat for the regular step: an attacker
            // without first strike deals nothing, a double-striking attacker does not strike again, a double-striking
            // blocker has no second target, and a blocker without first strike has none at all.
            final boolean aFirst = a.hasKeyword(Keyword.FIRST_STRIKE) || a.hasKeyword(Keyword.DOUBLE_STRIKE);
            boolean aGoneAfterFirst = false;
            if (aDies) {
                int fs = 0;
                boolean fsDt = false;
                for (Card b : bl) {
                    if (b.hasKeyword(Keyword.FIRST_STRIKE) || b.hasKeyword(Keyword.DOUBLE_STRIKE)) {
                        final int bp = Math.max(0, CardStats.damage(b));
                        final int lands = bp > 0 ? ComputerUtilCombat.predictDamageTo(a, bp, b, true) : 0;
                        fs += lands;
                        fsDt |= lands > 0 && b.hasKeyword(Keyword.DEATHTOUCH);
                    }
                }
                aGoneAfterFirst = fsDt || fs >= Math.max(1, a.getLethalDamage());
            }
            final boolean aDeals = !(aGoneAfterFirst && !aFirst);
            // *** THE ATTACKER'S DAMAGE, STEP BY STEP. *** Each damage step assigns exactly lethal down the blocker
            // order against what is STILL needed, skipping blockers already dead; the rest tramples through or goes
            // to the last live blocker (the live seat's rule, ExternalController.assignLethalDownOrder). A double
            // striker does this twice -- the second step finishes what the first started -- so its deaths, trample
            // and lifelink come from the sum. Used for every multi-block and every double striker.
            final boolean dt = a.hasKeyword(Keyword.DEATHTOUCH);
            final boolean ds = a.hasKeyword(Keyword.DOUBLE_STRIKE);
            Map<Card, Integer> assigned = null;
            int stepThrough = 0;
            int stepDealt = 0;
            int[] kills = NO_KILLS;
            int kill = 0;
            if (bl.size() > 1 || ds) {
                assigned = new LinkedHashMap<>();
                if (aDeals && power > 0) {
                    // *** NO DAMAGE TO A BLOCKER IT CANNOT HURT. *** The attacker divides its damage freely (no damage
                    // assignment order under the rules our games run), so it gives none to a blocker whose damage from it
                    // is all prevented (protection from its colour, Fog Bank): that damage goes to the blockers it can
                    // kill. Assigned down the order regardless, a protection trick on one of two blockers would "save"
                    // both, and the attacker would never play it that way.
                    final int[] need = DamageSplit.need(a, bl);
                    final boolean[] immune = DamageSplit.immune(a, bl, need);
                    final boolean trample = a.hasKeyword(Keyword.TRAMPLE);
                    // which blockers it kills: the division forced while an outcome's alternatives are composed, else
                    // the default (DamageSplit.chooseKill); the candidates are the band's for the search to choose from
                    final int steps = ds && !aGoneAfterFirst ? 2 : 1;
                    if (bl.size() > 1) {
                        kills = DamageSplit.killSets(bl, need, immune, power * steps);
                    }
                    final Integer forced = division == null ? null : division.get(a.getId());
                    kill = forced != null ? forced : DamageSplit.chooseKill(bl, need, immune, power * steps);
                    final int[] ord = DamageSplit.orderFor(kill, bl, need, immune);
                    for (int step = 0; step < steps; step++) {
                        int left = power;
                        int last = -1;
                        for (int j = 0; j < need.length && left > 0; j++) {
                            final int i = ord == null ? j : ord[j];
                            if (immune[i]) {
                                continue;                    // takes nothing from this attacker
                            }
                            if (need[i] <= 0 && step > 0) {
                                continue;                    // died in the first step: no longer in combat
                            }
                            last = i;
                            final int give = Math.min(need[i], left);
                            if (give > 0) {
                                assigned.merge(bl.get(i), give, Integer::sum);
                                stepDealt += ComputerUtilCombat.predictDamageTo(bl.get(i), give, a, true);
                                need[i] -= give;
                                left -= give;
                            }
                            if (need[i] > 0) {
                                break;                       // not finished: nothing may be assigned past it
                            }
                        }
                        if (left > 0) {
                            if (trample) {
                                stepThrough += left;
                                stepDealt += left;
                            } else if (last >= 0) {
                                assigned.merge(bl.get(last), left, Integer::sum);
                                stepDealt += ComputerUtilCombat.predictDamageTo(bl.get(last), left, a, true);
                            }
                        }
                    }
                }
            }
            for (Card b : bl) {
                final int bp = Math.max(0, CardStats.damage(b));
                boolean dies = aDeals && ComputerUtilCombat.blockerWouldBeDestroyed(me, b, combat);
                if (dies && assigned != null) {
                    final int got = assigned.getOrDefault(b, 0);
                    final int lethal = Math.max(0, b.getLethalDamage());
                    dies = got > 0 && (dt || got >= lethal);
                }
                // A blocker a first-striking attacker kills in the first-strike step deals nothing back, and one without
                // first strike deals nothing to an attacker already dead in that step.
                final boolean bFirst = b.hasKeyword(Keyword.FIRST_STRIKE) || b.hasKeyword(Keyword.DOUBLE_STRIKE);
                final boolean bDeals = !(!bFirst && ((dies && aFirst) || aGoneAfterFirst));
                // Damage that actually lands (prevention included: Fog Bank deals nothing), twice for a double striker
                // whose attacker survives the first-strike step.
                final int bSteps = b.hasKeyword(Keyword.DOUBLE_STRIKE) && !aGoneAfterFirst ? 2 : 1;
                final int bLands = bDeals && bp > 0 ? bSteps * ComputerUtilCombat.predictDamageTo(a, bp, b, true) : 0;
                toA += bLands;
                if (dies) {
                    dead.add(b);
                } else if (!aDeals) {
                    // the attacker died before dealing damage: nothing marked on this blocker
                } else if (bl.size() == 1 && power > 0) {
                    dmg.put(b.getId(), Math.min(b.getDamage() + power,
                            Math.max(0, b.getNetToughness() - 1)));
                } else if (assigned != null && assigned.getOrDefault(b, 0) > 0) {
                    dmg.put(b.getId(), Math.min(b.getDamage() + assigned.get(b),
                            Math.max(0, b.getNetToughness() - 1)));
                }
                if (b.hasKeyword(Keyword.LIFELINK) && bLands > 0) {
                    ll.merge(b.getController(), bLands, Integer::sum);
                }
            }
            final int through = !aDeals ? 0 : assigned != null ? stepThrough : trampleThrough(a, bl);
            // the damage each blocker is dealt: what was assigned to it (a lone blocker: all of it, less what tramples
            // over), after prevention. Read only by Arcbond's arc, so not computed without it
            final Map<Integer, Integer> dealtTo = new HashMap<>();
            if (aDeals && power > 0) {
                for (Card b : bl) {
                    final int give = assigned != null ? assigned.getOrDefault(b, 0)
                            : bl.size() == 1 ? Math.max(0, power - through) : 0;
                    final int lands = give > 0 ? ComputerUtilCombat.predictDamageTo(b, give, a, true) : 0;
                    if (lands > 0) {
                        dealtTo.put(b.getId(), lands);
                    }
                }
            }
            // The ATTACKER's lifelink, sized by the damage it actually deals: to each blocker (after prevention) plus
            // whatever tramples through -- not by its power, which a Fog Bank blocker would have credited in full.
            if (aDeals && power > 0 && a.hasKeyword(Keyword.LIFELINK) && a.getController() != null) {
                int dealt = through;
                if (assigned != null) {
                    dealt = stepDealt;
                } else if (bl.size() == 1) {
                    final Card b0 = bl.get(0);
                    final int toB = a.hasKeyword(Keyword.TRAMPLE)
                            ? Math.min(power, dt ? 1 : Math.max(0, b0.getLethalDamage())) : power;
                    dealt += ComputerUtilCombat.predictDamageTo(b0, toB, a, true);
                } else {
                    dealt += power;
                }
                if (dealt > 0) {
                    ll.merge(a.getController(), dealt, Integer::sum);
                }
            }
            return new Band(aDies, toA, through, dead, dmg, ll, aDeals, dealtTo, kills, kill);
        } finally {
            for (Card b : added) {
                combat.removeBlockAssignment(a, b);
            }
            for (Card b : prior) {
                combat.addBlocker(a, b);
            }
        }
    }

    private int unblocked(Combat combat, Card a) {
        final Pump ap = attackPump(combat, a);
        if (ap != NO_PUMP) {
            final long ts = pumpOn(a, ap);
            try {
                return ComputerUtilCombat.damageIfUnblocked(a, defenderOf(combat, a), combat, true);
            } finally {
                unpump(a, ap, ts);
            }
        }
        if (trickMode && trickTouched.containsKey(a.getId())) {
            return ComputerUtilCombat.damageIfUnblocked(a, defenderOf(combat, a), combat, true);
        }
        if (defenderOf(combat, a) instanceof Card) {
            return unblockedOnWalker(combat, a, (Card) defenderOf(combat, a));
        }
        final Integer local = unblockedDamage.get(a.getId());
        if (local != null) {
            return local;
        }
        final GameEntity def = combat.getDefenderByAttacker(a);
        final int v = fightTableUnblocked(a, def == null ? "-" : def instanceof Player ? "p" + seatOf((Player) def)
                        : def instanceof Card ? "c" + sigG((Card) def) : null,
                () -> ComputerUtilCombat.damageIfUnblocked(a, def, combat, true));
        unblockedDamage.put(a.getId(), v);
        return v;
    }

    /**
     * {@link #unblocked} for an attacker on a planeswalker or battle. Keyed by the target as well (the same attacker is
     * on the player in other options of this declaration), and across turns by the target's whole state, not its id:
     * damage to it is predicted through its own prevention and protection.
     */
    private final Map<String, Integer> unblockedWalker;  // from the Live group (searchRoot)

    private int unblockedOnWalker(Combat combat, Card a, Card w) {
        final String lk = a.getId() + "@" + w.getId();
        final Integer local = unblockedWalker.get(lk);
        if (local != null) {
            return local;
        }
        final String sw = sigG(w);
        final int v = fightTableUnblocked(a, sw == null ? null : "w" + sw,
                () -> ComputerUtilCombat.damageIfUnblocked(a, w, combat, true));
        unblockedWalker.put(lk, v);
        return v;
    }

    // ================================================================== outcomes

    /**
     * The post-combat overlay for {@code plan} against the live combat's attackers, composed from
     * memoised bands -- the Combat is not modified. Where a multi-blocked attacker could kill different sets of its
     * blockers, the outcome carries each other division ({@link #divisionChoices}) for the valuation to choose among.
     */
    private CombatOverlay outcomeOf(Combat combat, List<Card[]> plan) {
        return outcomeOf(combat, plan, null);
    }

    /** {@link #outcomeOf} on {@code built}, this plan's outcomeOf0 already composed, when given. */
    private CombatOverlay outcomeOf(Combat combat, List<Card[]> plan, CombatOverlay built) {
        final CombatOverlay o = built != null ? built : outcomeOf0(combat, plan);
        if (division == null && step == null && !noLeafCarry && plan.size() > 1) {
            final Divisions ds = divisionChoices(combat, plan, o);
            if (ds == null) {
                return o;
            }
            if (inLeaf) {
                leafDivisions = ds;                        // the leaf composes them whole: its trick is laid on after this
                return o;
            }
            final List<CombatOverlay> alts = new ArrayList<>();
            for (Map<Integer, Integer> d : ds.alts()) {
                division = d;
                try {
                    alts.add(outcomeOf0(combat, plan));
                } finally {
                    division = null;
                }
            }
            hangDivisions(combat, o, alts, ds);
        }
        return o;
    }

    /** The divisions of one outcome other than its default. */
    private record Divisions(List<Map<Integer, Integer>> alts) {}

    /** Inside {@link #leaf}: the leaf's own outcome's divisions, set by outcomeOf, which the leaf composes. */
    private boolean inLeaf;
    private Divisions leafDivisions;

    private void hangDivisions(Combat combat, CombatOverlay o, List<CombatOverlay> alts, Divisions ds) {
        o.divisions = alts;
        o.divisionMax = me.equals(combat.getAttackingPlayer());
        SolverStats.DIV_OUTCOMES.incrementAndGet();
        SolverStats.DIV_ALTS.addAndGet(alts.size());
    }

    /** Past this many divisions of one outcome (the product over its multi-blocked attackers) the default stands. */
    private static final int DIVISION_CAP = 16;

    /**
     * *** THE ATTACKER CHOOSES WHICH OF ITS BLOCKERS DIE. *** No damage assignment order: a multi-blocked attacker
     * divides its damage as it likes, and the only choices that differ are which blockers get lethal -- the MAXIMAL sets
     * it can kill (DamageSplit.killSets; any other split kills a subset of one and is dominated). Each other division is
     * composed in full, as its own outcome (deaths, carried triggers, gates, trample), and hung on {@code o};
     * {@link #overlayValues0} values them in the same batch as everything else and makes {@code o} the attacker's best.
     * Our live seat makes the same choice by the same values (chooseDamage). An outcome sent to the engine keeps the
     * default: the copy divides by DamageSplit's default, so that is the outcome its roll values.
     */
    private Divisions divisionChoices(Combat combat, List<Card[]> plan, CombatOverlay o) {
        final Map<Card, List<Card>> byA = new LinkedHashMap<>();
        for (Card[] pr : plan) {
            byA.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
        }
        final List<Integer> ids = new ArrayList<>();
        final List<int[]> sets = new ArrayList<>();
        final List<Integer> defaults = new ArrayList<>();
        long combos = 1;
        for (Map.Entry<Card, List<Card>> e : byA.entrySet()) {
            if (e.getValue().size() < 2) {
                continue;                                  // an attacker killed before it deals damage has no kills
            }
            final Band bd = band(combat, e.getKey(), e.getValue());
            if (bd.killSets().length < 2) {
                continue;
            }
            ids.add(e.getKey().getId());
            sets.add(bd.killSets());
            defaults.add(bd.kill());
            combos *= bd.killSets().length;
        }
        if (ids.isEmpty()) {
            return null;
        }
        if (o.rollReason != null) {
            SolverStats.DIV_GATED.incrementAndGet();
            return null;
        }
        if (combos > DIVISION_CAP) {
            SolverStats.DIV_CAPPED.incrementAndGet();
            return null;
        }
        final List<Map<Integer, Integer>> alts = new ArrayList<>();
        for (long c = 0; c < combos; c++) {
            long r = c;
            boolean isDefault = true;
            final Map<Integer, Integer> d = new HashMap<>();
            for (int i = 0; i < ids.size(); i++) {
                final int[] ks = sets.get(i);
                final int m = ks[(int) (r % ks.length)];
                r /= ks.length;
                d.put(ids.get(i), m);
                isDefault &= m == defaults.get(i);
            }
            if (!isDefault) {
                alts.add(d);
            }
        }
        return alts.isEmpty() ? null : new Divisions(alts);
    }

    private CombatOverlay outcomeOf0(Combat combat, List<Card[]> plan) {
        final Map<Card, List<Card>> byA = new HashMap<>();
        for (Card[] pr : plan) {
            byA.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
        }
        final CombatOverlay o = newOutcome();
        o.attacked = me.equals(combat.getAttackingPlayer()) && !attackersNow(combat).isEmpty();
        o.multiBlock = multiBlockKey(plan);
        if (o.multiBlock != null) {
            SolverStats.MULTIBLOCK_PLANS.incrementAndGet();
        }
        final Map<Player, Integer> delta = new HashMap<>();
        // Combat damage each planeswalker (or battle) takes, by the attackers on it; null until one does.
        Map<Card, Integer> toWalker = null;
        final Player atkP = combat.getAttackingPlayer();
        final boolean ours = !trickMode && me.equals(atkP);
        final java.util.Set<Card> free = ours ? new java.util.HashSet<>() : null;
        Player freeDef = null;
        for (Card a : attackersNow(combat)) {
            if (!a.hasKeyword(Keyword.VIGILANCE)) {
                o.tapped.put(a.getId(), true);
            }
            if (trickMode && trickRemoved.contains(a.getId())) {
                continue;                                      // removed before damage: it deals none
            }
            final GameEntity def = defenderOf(combat, a);
            final List<Card> bl = byA.get(a);
            if (trickMode && trickBlocked.contains(a.getId()) && (bl == null || bl.isEmpty())) {
                // still blocked, its blockers gone: only trample reaches the player
                if (a.hasKeyword(Keyword.TRAMPLE) && def instanceof Player && !trickShielded.contains(def)) {
                    delta.merge((Player) def, -Math.max(0, CardStats.damage(a)), Integer::sum);
                }
                continue;
            }
            if (bl == null || bl.isEmpty()) {
                if (ours && def instanceof Player) {
                    free.add(a);
                    freeDef = (Player) def;
                }
                // a shielded player (a prevention played in this trick leaf) is dealt nothing, and lifelink gains nothing
                final int d = def instanceof Player && trickShielded.contains(def) ? 0 : unblocked(combat, a);
                if (def instanceof Player) {
                    delta.merge((Player) def, -d, Integer::sum);
                } else if (def instanceof Card && d > 0) {
                    toWalker = toWalker == null ? new LinkedHashMap<>() : toWalker;
                    toWalker.merge((Card) def, d, Integer::sum);
                }
                if (a.hasKeyword(Keyword.LIFELINK) && atkP != null) {
                    delta.merge(atkP, d, Integer::sum);
                }
                continue;
            }
            final Band bd = band(combat, a, bl);
            final Pump ap = attackPump(combat, a);
            for (Card b : bd.deadBlockers) {
                o.kill(b);
            }
            o.damage.putAll(bd.blockerDamage);
            for (Map.Entry<Player, Integer> e : bd.blockerLifelink.entrySet()) {
                delta.merge(e.getKey(), e.getValue(), Integer::sum);
            }
            if (bd.aDies) {
                o.kill(a);
            } else if (bd.toA > 0) {
                o.damage.put(a.getId(), Math.min(a.getDamage() + bd.toA,
                        Math.max(0, a.getNetToughness() + ap.t() + ap.counters() - 1)));
            }
            if (bd.through > 0 && def instanceof Player && !trickShielded.contains(def)) {
                delta.merge((Player) def, -bd.through, Integer::sum);
            } else if (bd.through > 0 && def instanceof Card) {
                toWalker = toWalker == null ? new LinkedHashMap<>() : toWalker;
                toWalker.merge((Card) def, bd.through, Integer::sum);   // trample over a planeswalker stays on it
            }
            // (A blocked attacker's lifelink is in the band's lifelink map, sized by the damage it actually deals.)
        }
        // an attack trigger's +1/+1 counters were on the attacker through the combat (its bands) and stay after it
        for (Card a : attackersNow(combat)) {
            final int n = attackPump(combat, a).counters();
            if (n > 0 && !o.gone.contains(a.getId()) && !(trickMode && trickRemoved.contains(a.getId()))) {
                o.counters.merge(a.getId(), n, Integer::sum);
            }
        }
        if (!o.gone.isEmpty()) {
            final List<Card> parts = new ArrayList<>(attackersNow(combat));
            for (Card[] pr : plan) {
                parts.add(pr[1]);
            }
            afterBlocks(() -> {
                applyRegeneration(o, parts, combat);           // activated after blocks
                return null;
            });
        }
        if (ours && freeDef != null) {
            final int after = freeDef.getLife() + delta.getOrDefault(freeDef, 0);
            if (after > 0) {
                int pump = 0;
                for (Card a : free) {
                    if (!pumper.computeIfAbsent(a, Lethal::canPump)) {
                        continue;
                    }
                    // pumped after blocks: the pool floating now is gone by then (afterBlocks)
                    final int t = afterBlocks(() -> {
                        final Lethal.Repeats ourMana = Lethal.plannerRepeats(me, ourReps);
                        return Lethal.sacPump(a) ? Lethal.pumpTotal(a, me, free, o.gone, ourMana)
                                : manaPumpTotal.computeIfAbsent(a, c -> Lethal.pumpTotal(c, me, free, o.gone, ourMana));
                    });
                    pump = Math.max(pump, t);
                }
                if (pump >= after && !lifeGuarded(freeDef, o.gone)) {
                    delta.merge(freeDef, -pump, Integer::sum);
                    o.pumpLethal = true;
                    SolverStats.OUR_PUMP_LETHAL.incrementAndGet();
                }
            }
        }
        // *** BURN IN HAND FINISHES IT IN OUR SECOND MAIN PHASE. *** An outcome the opponent survives at a life our hand's
        // burn covers, paid from what the combat leaves untapped, is won: valued as the pump-lethal outcome is, so the
        // attack that leaves them in reach is the one the search takes (deal 2, not 3, to put them at exactly 10 for
        // Second Rite). The live main-phase lethal rule casts it, confirmed on a game copy.
        if (ours && !o.pumpLethal) {
            Player foe = freeDef;
            if (foe == null) {
                for (Player p : me.getOpponents()) {
                    foe = p;
                    break;
                }
            }
            if (foe != null) {
                final int after = foe.getLife() + delta.getOrDefault(foe, 0);
                if (after > 0 && !lifeGuarded(foe, o.gone) && burnReaches(after, o)) {
                    delta.merge(foe, -after, Integer::sum);
                    o.pumpLethal = true;
                    SolverStats.OUR_BURN_LETHAL.incrementAndGet();
                }
            }
        }
        if (!trickMode && atkP != null && !me.equals(atkP)) {
            final java.util.Set<Card> theirFree = new java.util.HashSet<>();
            for (Card a : attackersNow(combat)) {
                final List<Card> bl = byA.get(a);
                if ((bl == null || bl.isEmpty()) && me.equals(defenderOf(combat, a))) {
                    theirFree.add(a);
                }
            }
            final int after = me.getLife() + delta.getOrDefault(me, 0);
            if (!theirFree.isEmpty() && after > 0 && !lifeGuarded(me, o.gone)) {
                int pump = 0;
                for (Card a : theirFree) {
                    if (o.gone.contains(a.getId()) || !pumper.computeIfAbsent(a, Lethal::canPump)) {
                        continue;
                    }
                    final Card a0 = a;
                    pump = Math.max(pump, afterBlocks(() -> Lethal.pumpTotal(a0, atkP, theirFree, o.gone,
                            Lethal.plannerRepeats(atkP, theirReps))));
                }
                if (pump >= after) {
                    delta.merge(me, -pump, Integer::sum);
                    o.theirPumpLethal = true;
                    SolverStats.THEIR_PUMP_LETHAL.incrementAndGet();
                }
            }
        }
        for (Map.Entry<Player, Integer> e : delta.entrySet()) {
            o.life.put(e.getKey(), o.life.getOrDefault(e.getKey(), e.getKey().getLife()) + e.getValue());
        }
        applyDeathDrains(o);
        final boolean walkerLoyalty = toWalker != null && damageWalkers(o, toWalker);
        if (toWalker != null) {
            walkerDamage.put(o, toWalker);
        }
        if (taxBoard() && taxed(combat, attackersNow(combat), plan)) {
            payTaxOnOverlay(combat, o, plan);
        }
        // A pump-lethal outcome stays on the overlay: the engine's copy gives nobody priority, so no pump would happen.
        final boolean gated = !o.pumpLethal && !o.theirPumpLethal && !trickMode
                && needsEngine(combat, attackersNow(combat), plan, o, walkerLoyalty);
        // *** A TRICK LEAF CARRIES WHAT A PLAIN OUTCOME CARRIES. *** A leaf of the trick game is never rolled, so the
        // gate's carries (a dead lord's loss, the death and life-gain watchers, the dead's own triggers) are its only
        // account of them: they are laid on as on a plain outcome. Where the gate would send a plain outcome to the
        // engine, the leaf keeps what was carried up to there and is counted. Not inside bothSteps, whose composed
        // board the plain outcome carries itself.
        if (trickMode && !noLeafCarry && !o.pumpLethal && !o.theirPumpLethal) {
            if (needsEngine(combat, attackersNow(combat), plan, o, walkerLoyalty)) {
                SolverStats.LEAF_CARRY_STOPPED.incrementAndGet();
            } else {
                SolverStats.LEAF_CARRIED.incrementAndGet();
            }
            o.rollReason = null;
            o.rollCause = null;
        }
        // CONTROL (-Daz.combatrollctl): also roll outcomes the gate calls plain, to MEASURE only -- where the
        // overlay is exact, the engine must agree with it, so any gap there is the rollout's own error.
        if (gated || (!o.pumpLethal && !o.theirPumpLethal && CombatRollout.CONTROL
                && !attackersNow(combat).isEmpty())) {
            final StringBuilder k = new StringBuilder("R|");
            final List<Card> atk = new ArrayList<>(attackersNow(combat));
            // *** WHAT EACH ATTACKER ATTACKS IS PART OF THE CANDIDATE. *** The same creatures on the player and on a
            // planeswalker are two combats; keyed alike they would share one memoised rollout, and one seed. An
            // attacker on the player adds nothing, so a combat with no planeswalker attacked keeps its old key.
            Map<Card, GameEntity> targets = null;
            final Map<Integer, Integer> onWalker = new HashMap<>();
            for (Card a : atk) {
                final GameEntity d = defenderOf(combat, a);
                if (d instanceof Card) {
                    onWalker.put(a.getId(), ((Card) d).getId());
                    if (declaringAttack) {
                        targets = targets == null ? new HashMap<>() : targets;
                        targets.put(a, d);
                    }
                }
            }
            atk.stream().mapToInt(Card::getId).sorted().forEach(id -> {
                k.append(id);
                if (onWalker.containsKey(id)) {
                    k.append('@').append(onWalker.get(id));
                }
                k.append(',');
            });
            if (declaringAttack && !currentPays.isEmpty()) {
                k.append("$p");
                currentPays.stream().mapToInt(Card::getId).sorted().forEach(id -> k.append(id).append(','));
            }
            if (declaringAttack && !currentSac.isEmpty()) {
                k.append("$s");
                currentSac.entrySet().stream().map(e -> e.getKey() + ">" + e.getValue()).sorted()
                        .forEach(x -> k.append(x).append(','));
            }
            if (declaringAttack && !currentTrig.isEmpty()) {
                k.append("$t");
                currentTrig.entrySet().stream().map(e -> e.getKey().getId() + ">" + entityKey(e.getValue())).sorted()
                        .forEach(x -> k.append(x).append(','));
            }
            k.append('|');
            plan.stream().map(pr -> pr[0].getId() + ">" + pr[1].getId()).sorted().forEach(s -> k.append(s).append(','));
            if (actKey != null) {
                // the defender's activation, after the '|': the roll's seed is the attack's, shared by every response
                k.append("$d").append(actKey);
            }
            o.rollKey = k.toString();
            o.rollPays = declaringAttack ? currentPays : null;
            o.rollSac = declaringAttack && !currentSac.isEmpty() ? currentSac : null;
            o.rollX = declaringAttack ? currentX : null;
            o.rollTrig = declaringAttack && !currentTrig.isEmpty() ? triggerTargetsNow() : null;
            o.rollAttackers = atk;
            o.rollPlan = new ArrayList<>(plan);
            o.rollControl = !gated;
            if (targets != null) {
                rollTargets.put(o.rollKey, targets);
            }
        }
        o.plan = plan.isEmpty() ? List.of() : new ArrayList<>(plan);
        return o;
    }

    /**
     * {@link #outcomeOf} with its trick game built but not yet valued: the leaves wait in {@link #pending} until
     * {@link #resolvePending} values a whole list's leaves in one batch. Only where outcomes are VALUED -- an option's
     * responses, our block plans -- not where plans are merely ranked or deduplicated.
     *
     * <p>*** A GATED OUTCOME GETS ITS TRICK GAME TOO. *** An outcome sent to the engine -- a trigger, a dying lord, a
     * watcher -- scored as if we would do nothing after blocks would disagree with the live seat, which plays its
     * tricks there all the same (NetAgent.trickPick). So its game is built like any other's: the leaf at our best set
     * against their worst answer carries the outcome's roll fields, the rollout casts that set on the copy after blocks
     * (CombatRollout.playTricks) and the engine resolves the rest, and an outcome the cap leaves unrolled keeps the
     * leaf's value.
     */
    private CombatOverlay outcomeOfT(Combat combat, List<Card[]> plan) {
        return outcomeOfT(combat, plan, null);
    }

    /**
     * {@link #outcomeOfT}, starting from {@code built} when given: the ranking's own outcome of this plan in this combat
     * ({@link Ranked#builtOf}), so a kept response is composed once. Its divisions and trick game are added here, as for
     * one composed fresh.
     */
    private CombatOverlay outcomeOfT(Combat combat, List<Card[]> plan, CombatOverlay built) {
        final CombatOverlay o = outcomeOf(combat, plan, built);
        buildTricks(combat, plan, o);
        return o;
    }

    /** A trick game waiting to be valued: each side's sets, the distinct leaves, and which leaf each pair is. */
    private record Pending(String key, List<CombatTricks.Sel> ours, List<CombatTricks.Sel> theirs,
                           List<CombatOverlay> leaves, int[][] at, Fs[][] fs, int[][] hold,
                           List<List<CombatTricks.Sel>> holdSets, int[] later, int[][] laterHold, int noneAt) {}

    /*
     * *** A REMOVAL AFTER BLOCKS IS CREDITED ONLY WITH WHAT IT ADDS TO THE COMBAT. *** What
     * a set of ours does that lasts -- a kill, an exile, a bounce, damage or a shrink lethal on the board the combat leaves
     * -- is had as well by casting it after combat (their end step, our second main phase), so a set is picked by its
     * value less that standalone gain ({@link #laterBoard}: the no-trick outcome with the set's lasting effects and its
     * costs laid on it, against the no-trick outcome; only a gain is taken off, as PreCombat.charged takes it), and a set
     * with such an effect must clear {@link #TRICK_GAP} on top. Breaking up a trade or saving life is the combat's and
     * stays credited. The outcome keeps its leaf's own value: only which set is played changes.
     */
    /** the margin, on the logit scale (PreCombat.logit), a charged set must clear (default 0.1). */
    static final float TRICK_GAP = 0.1f;
    static final AtomicLong CHARGED_SETS = new AtomicLong();
    static final AtomicLong CHARGE_CHANGED_PICK = new AtomicLong();
    /** Games left uncharged: no no-trick leaf (a first-strike node without its own no-trick cell). */
    static final AtomicLong CHARGE_FS_SKIPPED = new AtomicLong();

    /** Is {@code t}'s effect one that lasts past the combat and is had as well cast after it (the trick charge)? */
    private static boolean lastingAlone(CombatTricks.Tpl t) {
        if (t.target == null || t.target.getController() == null || t.host.getController() == null
                || t.target.getController().equals(t.host.getController())) {
            return false;
        }
        return t.kind == CombatTricks.DESTROY || t.kind == CombatTricks.EXILE || t.kind == CombatTricks.BOUNCE
                || t.kind == CombatTricks.EDICT || t.kind == CombatTricks.FIGHT || t.kind == CombatTricks.DAMAGE
                || (t.kind == CombatTricks.PUMP && t.t < 0);
    }

    /**
     * The board {@code none} (this combat with no tricks) leaves if {@code s}'s lasting actions ({@link #lastingAlone}) are
     * cast after it instead: their targets still in play killed, exiled or bounced (damage and a shrink only where lethal
     * on that board), and those actions' costs paid -- the card from hand, the sources their plans tap, the creature they
     * tap, the life they pay. Null when nothing of {@code s} would last.
     */
    private CombatOverlay laterBoard(CombatOverlay none, CombatTricks.Sel s) {
        final CombatOverlay o = new CombatOverlay();
        o.canBlockMemo = none.canBlockMemo;
        o.copyBoardFrom(none);
        o.plan = none.plan;
        boolean any = false;
        for (int i = 0; i < s.tpls.size(); i++) {
            final CombatTricks.Tpl t = s.tpls.get(i);
            if (!lastingAlone(t)) {
                continue;
            }
            final Card x = t.target;
            final int id = x.getId();
            if (o.gone.contains(id) || o.bounced.contains(id) || o.exiledFromPlay.contains(id)) {
                continue;                                  // the combat took it already: nothing to add later
            }
            final int n = s.counts.get(i);
            final boolean indestructible = x.hasKeyword(Keyword.INDESTRUCTIBLE);
            final int marked = o.damage.getOrDefault(id, x.getDamage());
            boolean did = false;
            if (t.kind == CombatTricks.DESTROY || t.kind == CombatTricks.EDICT || t.kind == CombatTricks.FIGHT) {
                if (t.kind != CombatTricks.DESTROY || !indestructible) {
                    o.kill(x);
                    did = true;
                }
            } else if (t.kind == CombatTricks.EXILE) {
                outOfPlay(o, Map.of(x, t.p));
                did = true;
            } else if (t.kind == CombatTricks.BOUNCE) {
                o.bounce(x);
                did = true;
            } else if (t.kind == CombatTricks.DAMAGE) {
                if (!indestructible && marked + t.t * n >= x.getNetToughness()) {
                    o.kill(x);
                    did = true;
                }
            } else if (t.kind == CombatTricks.PUMP) {
                if (!indestructible && x.getNetToughness() + t.t * n - marked <= 0) {
                    o.kill(x);
                    did = true;
                }
            }
            if (!did) {
                continue;
            }
            any = true;
            final Player by = t.host.getController();
            if (t.fromHand && !CombatTricks.sameCast(s, i)) {
                final List<Card> h = new ArrayList<>(o.hand.containsKey(by) ? o.hand.get(by) : by.getCardsIn(ZoneType.Hand));
                h.remove(t.host);
                o.hand.put(by, h);
                final List<Card> g = new ArrayList<>(o.graveExtra.getOrDefault(by, List.of()));
                if (!g.contains(t.host)) {
                    g.add(t.host);
                }
                o.graveExtra.put(by, g);
            }
            // the target's tax: its life off the caster, its mana's sources tapped (Tpl.tax, Sel.taxPlans)
            int life = (CombatTricks.lifeCost(t.sa) + t.tax().life()) * n;
            final ManaPlans.Commitment tp = s.taxPlans == null ? null : s.taxPlans.get(t);
            if (tp != null) {
                for (int cid : tp.cardIds) {
                    o.tapped.put(cid, true);
                }
                life += tp.lifeToPay();
            }
            final List<ManaPlans.Commitment> ps = s.plans == null ? null : s.plans.get(t);
            if (ps != null) {
                for (ManaPlans.Commitment c : ps) {
                    if (c == null) {
                        continue;
                    }
                    for (int cid : c.cardIds) {
                        o.tapped.put(cid, true);
                    }
                    life += c.lifeToPay();
                }
            }
            if (life > 0) {
                o.life.put(by, o.life.getOrDefault(by, by.getLife()) - life);
            }
            if (t.tapCard() != null && !o.gone.contains(t.tapCard().getId())) {
                o.tapped.put(t.tapCard().getId(), true);
            }
        }
        return any ? o : null;
    }

    /**
     * The life the cast that {@code s}'s action {@code i} makes owes its targets' taxes (CombatTricks.Tpl#tax): each
     * target's, once per time the set aims it there.
     */
    static int taxLifeOfCast(CombatTricks.Sel s, int i) {
        final CombatTricks.Tpl first = s.tpls.get(i);
        int life = 0;
        for (int j = i; j < s.tpls.size(); j++) {
            if (s.tpls.get(j).sa == first.sa) {
                life += s.tpls.get(j).tax().life() * s.counts.get(j);
            }
        }
        return life;
    }

    /**
     * Set while a hold row's leaves are built ({@link #buildTricks}, the stack order): they act first and our
     * answer resolves before theirs, so the leaf fizzles their set against ours instead of ours against theirs.
     */
    private boolean respondOrder;

    /**
     * A first-strike node under one pair of sets ({@link #fsNode}): each side's sets there, and which leaf each pair of
     * them is. A pair of {@link Pending} with a node is worth the node's value, and its {@code at} is -1.
     */
    private record Fs(List<CombatTricks.Sel> ours, List<CombatTricks.Sel> theirs, int[][] at) {}

    /**
     * A visible cell's first-strike node as {@link #fsNode} built it: the second step, the first step's board and the zero
     * board, what the first step took out, their set before the node, each side's sets at the node (collapsed), their
     * kept results, the no-trick board there, the node's leaves ({@code at}; null where the cell had no node, neither
     * side having a second set) and their pool of actions. A read's world extends it (fsExtend). {@code b00} and
     * {@code theirKeys} are made on first use where the node stopped before them.
     */
    private static final class NodeCtx {
        final Step step;
        final CombatOverlay a;
        final CombatOverlay zero;
        final Set<Integer> out;
        final CombatTricks.Sel sj;
        final List<CombatTricks.Sel> oursC;
        final List<CombatTricks.Sel> theirsC;
        Set<String> theirKeys;
        CombatOverlay b00;
        final int[][] at;
        final FsPool theirPool;

        NodeCtx(Step step, CombatOverlay a, CombatOverlay zero, Set<Integer> out, CombatTricks.Sel sj,
                List<CombatTricks.Sel> oursC, List<CombatTricks.Sel> theirsC, Set<String> theirKeys, CombatOverlay b00,
                int[][] at, FsPool theirPool) {
            this.step = step;
            this.a = a;
            this.zero = zero;
            this.out = out;
            this.sj = sj;
            this.oursC = oursC;
            this.theirsC = theirsC;
            this.theirKeys = theirKeys;
            this.b00 = b00;
            this.at = at;
            this.theirPool = theirPool;
        }
    }

    /**
     * *** A WORLD EXTENDS A NODE; IT NEVER BUILDS IT AGAIN. *** Cell {@code c}'s node with their sets at it that cast the
     * world's trick ({@code tpW}, recognised by {@code mine}) added: the node's pool plus the trick's actions, each set
     * holding the trick, a set whose result a set of the node already gives dropped; the new sets' boards against each
     * set of ours at the node, the node's own leaves kept. Null when the trick adds nothing there; {@code failed[0]} when
     * a new set's step cannot be modelled (the cell is then its one-step leaf, as a node that cannot be modelled is).
     */
    private Fs fsExtend(Combat combat, List<Card[]> plan, NodeCtx c, List<CombatTricks.Tpl> tpW,
                        Set<CombatTricks.Tpl> mine, List<CombatTricks.Source> srcOpp, List<CombatOverlay> leaves,
                        Map<String, Integer> byKey, boolean[] failed) {
        final Step was = step;
        stepFailed = false;
        try {
            step = c.step;
            final FsPool wp = ManaPlans.withPoolGone(me.getGame().getPlayers(),
                    () -> fsPool(combat, plan, c.a, tpW, c.sj, srcOpp, me, c.out));
            if (wp.keep().isEmpty()) {
                return null;
            }
            final List<CombatTricks.Tpl> keep = new ArrayList<>(c.theirPool.keep());
            keep.addAll(wp.keep());
            final List<int[]> counts = new ArrayList<>(c.theirPool.counts());
            counts.addAll(wp.counts());
            final List<CombatTricks.Sel> sets = ManaPlans.withPoolGone(me.getGame().getPlayers(),
                    () -> CombatTricks.combos(keep, counts, wp.avail(), TRICKS_THEIRS_CAP,
                            x -> x.tpls.stream().anyMatch(mine::contains)));
            sets.remove(0);
            if (sets.isEmpty()) {
                return null;
            }
            final CombatTricks.Sel none = new CombatTricks.Sel();
            if (c.b00 == null) {
                c.b00 = leaf(combat, plan, none, none);
            }
            if (c.theirKeys == null) {
                c.theirKeys = new HashSet<>(Set.of(resultKey(c.b00)));   // the node had their doing nothing only
            }
            final Map<String, CombatTricks.Sel> best = new LinkedHashMap<>();
            for (CombatTricks.Sel x : sets) {
                final String rk = resultKey(leaf(combat, plan, none, x));
                if (c.theirKeys.contains(rk)) {
                    continue;
                }
                final CombatTricks.Sel b = best.get(rk);
                if (b == null || x.cardsSpent() < b.cardsSpent()
                        || (x.cardsSpent() == b.cardsSpent() && x.manaSpent() < b.manaSpent())) {
                    best.put(rk, x);
                }
            }
            if (stepFailed) {
                failed[0] = true;
                return null;
            }
            if (best.isEmpty()) {
                return null;
            }
            final List<CombatTricks.Sel> add = new ArrayList<>(best.values());
            final int no = c.oursC.size();
            final int nv = c.theirsC.size();
            final CombatOverlay[][] boards = new CombatOverlay[no][add.size()];
            for (int k = 0; k < no; k++) {
                for (int l = 0; l < add.size(); l++) {
                    boards[k][l] = CombatOverlay.afterSteps(c.a, leaf(combat, plan, c.oursC.get(k), add.get(l)), c.zero,
                            me.getGame());
                }
            }
            // a cell that had no node: its one board at the node, nobody casting there
            final CombatOverlay vis00 = c.at == null ? CombatOverlay.afterSteps(c.a, c.b00, c.zero, me.getGame()) : null;
            if (stepFailed) {
                failed[0] = true;
                return null;
            }
            final List<CombatTricks.Sel> theirs = new ArrayList<>(c.theirsC);
            theirs.addAll(add);
            final int[][] at = new int[no][nv + add.size()];
            for (int k = 0; k < no; k++) {
                if (c.at != null) {
                    System.arraycopy(c.at[k], 0, at[k], 0, nv);
                } else {
                    at[k][0] = leafIndex(leaves, byKey, vis00);   // no node: one set of ours, their nothing
                }
                for (int l = 0; l < add.size(); l++) {
                    at[k][nv + l] = leafIndex(leaves, byKey, boards[k][l]);
                }
            }
            return new Fs(c.oursC, theirs, at);
        } finally {
            step = was;
        }
    }

    /** A node's value (our best set against their worst-for-us answer) and the leaf it is taken at. */
    private record FsPick(float value, int leaf) {}

    /**
     * {@link Fs}'s value from the leaves' values {@code v} (the game's leaves from {@code o0}): ties to the cheaper set.
     * With their own side's values {@code u} (a reading type, see readOpp), their answer is the one best for them by
     * {@code u}, not the one worst for us.
     */
    private static FsPick fsBest(Fs f, float[] v, float[] u, int o0) {
        float bv = Float.NEGATIVE_INFINITY;
        int bk = 0;
        int bl = f.at()[0][0];
        for (int k = 0; k < f.ours().size(); k++) {
            float mn = Float.POSITIVE_INFINITY;
            float ub = Float.NEGATIVE_INFINITY;
            int ml = f.at()[k][0];
            for (int l = 0; l < f.theirs().size(); l++) {
                final int at = f.at()[k][l];
                final float x = v[o0 + at];
                if (u != null) {
                    if (u[o0 + at] > ub + 1e-6f) {
                        ub = u[o0 + at];
                        mn = x;
                        ml = at;
                    }
                } else if (x < mn) {
                    mn = x;
                    ml = at;
                }
            }
            final CombatTricks.Sel s = f.ours().get(k);
            final CombatTricks.Sel b = f.ours().get(bk);
            final boolean cheaper = s.cardsSpent() < b.cardsSpent()
                    || (s.cardsSpent() == b.cardsSpent() && s.manaSpent() < b.manaSpent());
            if (mn > bv + 1e-6f || (Math.abs(mn - bv) <= 1e-6f && cheaper)) {
                bv = mn;
                bk = k;
                bl = ml;
            }
        }
        return new FsPick(bv, bl);
    }

    /** The index of {@code l} among a trick game's distinct leaves, added when no leaf leaves its board. */
    private int leafIndex(List<CombatOverlay> leaves, Map<String, Integer> byKey, CombatOverlay l) {
        final String k = l.key() + "|" + l.graveExtra.getOrDefault(me, List.of()).stream()
                .map(c -> String.valueOf(c.getId())).sorted().reduce("", (x, y) -> x + y + ",");
        Integer idx = byKey.get(k);
        if (idx == null) {
            idx = leaves.size();
            leaves.add(l);
            byKey.put(k, idx);
            if (l.pendingDivisions != null) {
                l.pendingDivisions.run();
            }
        }
        l.pendingDivisions = null;
        return idx;
    }

    private Map<CombatOverlay, Pending> pending = new java.util.IdentityHashMap<>();

    /**
     * Value every pending trick game in {@code outs} in one batch, and replace each outcome by its leaf at our best set
     * against their worst-for-us answer (left as it is when that is doing nothing against nothing).
     */
    private void resolvePending(List<CombatOverlay> outs) {
        if (pending.isEmpty()) {
            return;
        }
        final List<Integer> every = new ArrayList<>(outs.size());
        for (int i = 0; i < outs.size(); i++) {
            every.add(i);
        }
        resolveAt(outs, every);
    }

    /**
     * {@link #resolvePending} for the outcomes at {@code positions} of {@code outs}, in that order: their pending games'
     * leaves valued in one batch, each outcome replaced in {@code outs} by its leaf.
     */
    private void resolveAt(List<CombatOverlay> outs, List<Integer> positions) {
        ensureBuilt(outs, positions);
        if (pending.isEmpty()) {
            return;
        }
        final long t0 = System.nanoTime();
        final List<CombatOverlay> all = new ArrayList<>();
        final List<Integer> where = new ArrayList<>();
        final List<Integer> off = new ArrayList<>();
        for (int i : positions) {
            final Pending p = pending.get(outs.get(i));
            if (p != null) {
                where.add(i);
                off.add(all.size());
                all.addAll(p.leaves());
            }
        }
        if (all.isEmpty()) {
            return;
        }
        final long azV0 = SolverStats.VALUED.get();
        // a type row's game (mirror) is the reader's game against that type: both sides choose on the type's values
        final float[] v = mirror && readTrick != null && readView != null ? typeLeafValues(all) : overlayValues(all);
        (inOptionLoop ? SolverStats.TRICK_NEW_OPTLOOP : SolverStats.TRICK_NEW_ELSEWHERE).addAndGet(SolverStats.VALUED.get() - azV0);
        // a reading type's cells: their answer is chosen on their side's values of each leaf (see readOpp)
        final float[] u = readOpp != null && hiddenTricks != null ? theirLeafValues(all) : null;
        for (int w = 0; w < where.size(); w++) {
            final CombatOverlay base = outs.get(where.get(w));
            final Pending p = pending.remove(base);
            final int o0 = off.get(w);
            final int[] holdLeaf = new int[p.theirs().size()];
            final int[] holdPick = new int[p.theirs().size()];
            final int[] pk = pickCell(p, v, u, o0, holdLeaf, holdPick, true);
            final int bi = pk[0];
            final int bj = pk[1];
            final TrickGame gm = games.get(p.key());
            if (gm != null && gm.p == p) {
                gm.vals = java.util.Arrays.copyOfRange(v, o0, o0 + p.leaves().size());   // kept for the reads' worlds
            }
            if (gainOut != null && u != null) {
                // their best answer to our set, and their best that never casts the hidden trick, both on their values
                float cast = Float.NEGATIVE_INFINITY;
                float pass = Float.NEGATIVE_INFINITY;
                for (int j = 0; j < p.theirs().size(); j++) {
                    final int leaf = bi == 0 && holdLeaf[j] >= 0 ? holdLeaf[j]
                            : p.fs() != null && p.fs()[bi][j] != null ? fsBest(p.fs()[bi][j], v, u, o0).leaf()
                            : p.at()[bi][j];
                    cast = Math.max(cast, u[o0 + leaf]);
                    if (!usesReadTrick(p.theirs().get(j))) {
                        pass = Math.max(pass, u[o0 + leaf]);
                    }
                }
                gainOut[0] = cast;
                gainOut[1] = pass;
            }
            final boolean held = bi == 0 && holdLeaf[bj] >= 0;
            final CombatOverlay l = p.leaves().get(held ? holdLeaf[bj] : p.fs() != null && p.fs()[bi][bj] != null
                    ? fsBest(p.fs()[bi][bj], v, u, o0).leaf() : p.at()[bi][bj]);
            CombatOverlay result = null;
            if (l != base) {
                result = l;
                result.trickOurs = p.ours().get(bi);
                result.trickTheirs = p.theirs().get(bj);
                result.trickHold = held ? p.holdSets().get(bj).get(holdPick[bj]) : null;
                if (held) {
                    CombatTricks.HOLD_LINES.incrementAndGet();
                }
                // a gated outcome stays gated as its leaf: the rollout plays the leaf's set
                result.copyRollFrom(base);
                if (!p.ours().get(bi).isEmpty()) {
                    SolverStats.TRICK_OURS.incrementAndGet();
                }
                if (!p.theirs().get(bj).isEmpty()) {
                    SolverStats.TRICK_THEIRS.incrementAndGet();
                }
                outs.set(where.get(w), result);
            }
            (result != null ? result : base).trickLeaves = p.leaves().size();
            SolverStats.LEAVES_VALUED.addAndGet(p.leaves().size());
            trickMemo.put(p.key(), result);
            if (lazyTricks && result != null) {
                leafOf.put(base, result);
            }
        }
        SolverStats.TRICK_NS.addAndGet(System.nanoTime() - t0);
    }

    /**
     * A trick game's cell: our best set of {@code p} against their answer worst for us (or, with their own side's values
     * {@code u}, best for them), the trick charge and the hold rows weighed, from the leaves' values {@code v} (the game's
     * from {@code o0}). Returns {our set, their set}; {@code holdLeaf} / {@code holdPick} get, per set of theirs, the hold
     * answer row 0 takes (-1 for none). {@code count}: the solver's counters count this pick (the search's own; a read's
     * world solves its game again over more columns and counts nothing).
     */
    private int[] pickCell(Pending p, float[] v, float[] u, int o0, int[] holdLeaf, int[] holdPick, boolean count) {
        int bi = 0;
        int bj = 0;
        float bv = Float.NEGATIVE_INFINITY;
        // row 0, their set j acting first: the leaf of our best answer (a hold line), -1 when not answering is best
        java.util.Arrays.fill(holdLeaf, -1);
        if (p.later() != null) {
            // -Daz.trickcharge: the pick on charged scores (logit units); the leaf it picks keeps its own value
            final float none = PreCombat.logit(v[o0 + p.noneAt()]);
            float bs = Float.NEGATIVE_INFINITY;
            int plainBi = -1;
            float plainBv = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < p.ours().size(); i++) {
                final float ch = p.later()[i] < 0 ? 0f
                        : Math.max(0f, PreCombat.logit(v[o0 + p.later()[i]]) - none) + TRICK_GAP;
                if (count && p.later()[i] >= 0) {
                    CHARGED_SETS.incrementAndGet();
                }
                float mn = Float.POSITIVE_INFINITY;
                float mnRaw = Float.POSITIVE_INFINITY;
                float ub = Float.NEGATIVE_INFINITY;
                int mj = 0;
                for (int j = 0; j < p.theirs().size(); j++) {
                    final float raw = p.fs() != null && p.fs()[i][j] != null ? fsBest(p.fs()[i][j], v, u, o0).value()
                            : v[o0 + p.at()[i][j]];
                    int leaf = p.fs() != null && p.fs()[i][j] != null ? fsBest(p.fs()[i][j], v, u, o0).leaf()
                            : p.at()[i][j];
                    float x = PreCombat.logit(raw) - ch;
                    if (i == 0 && p.hold() != null && p.hold()[j] != null) {
                        for (int r = 0; r < p.hold()[j].length; r++) {
                            final float hc = p.laterHold() == null || p.laterHold()[j] == null
                                    || p.laterHold()[j][r] < 0 ? 0f
                                    : Math.max(0f, PreCombat.logit(v[o0 + p.laterHold()[j][r]]) - none) + TRICK_GAP;
                            final float y = PreCombat.logit(v[o0 + p.hold()[j][r]]) - hc;
                            if (y > x + 1e-6f) {
                                x = y;
                                holdLeaf[j] = p.hold()[j][r];
                                holdPick[j] = r;
                                leaf = p.hold()[j][r];
                            }
                        }
                        if (count && holdLeaf[j] >= 0) {
                            CombatTricks.HOLD_RAISED.incrementAndGet();
                        }
                    }
                    if (u != null) {
                        if (u[o0 + leaf] > ub + 1e-6f) {        // their answer: best for them, on their values
                            ub = u[o0 + leaf];
                            mn = x;
                            mj = j;
                        }
                    } else if (x < mn) {
                        mn = x;
                        mj = j;
                    }
                    mnRaw = Math.min(mnRaw, raw);
                }
                final CombatTricks.Sel s = p.ours().get(i);
                final CombatTricks.Sel b = p.ours().get(bi);
                final boolean cheaper = s.cardsSpent() < b.cardsSpent()
                        || (s.cardsSpent() == b.cardsSpent() && s.manaSpent() < b.manaSpent());
                if (mn > bs + 1e-6f || (Math.abs(mn - bs) <= 1e-6f && cheaper)) {
                    bs = mn;
                    bi = i;
                    bj = mj;
                }
                if (plainBi < 0 || mnRaw > plainBv + 1e-6f) {
                    plainBv = mnRaw;
                    plainBi = i;
                }
            }
            if (count && plainBi != bi) {
                CHARGE_CHANGED_PICK.incrementAndGet();
            }
        } else
        for (int i = 0; i < p.ours().size(); i++) {
            float mn = Float.POSITIVE_INFINITY;
            float ub = Float.NEGATIVE_INFINITY;
            int mj = 0;
            for (int j = 0; j < p.theirs().size(); j++) {
                float x = p.fs() != null && p.fs()[i][j] != null ? fsBest(p.fs()[i][j], v, u, o0).value()
                        : v[o0 + p.at()[i][j]];
                int leaf = p.fs() != null && p.fs()[i][j] != null ? fsBest(p.fs()[i][j], v, u, o0).leaf()
                        : p.at()[i][j];
                if (i == 0 && p.hold() != null && p.hold()[j] != null) {
                    for (int r = 0; r < p.hold()[j].length; r++) {
                        final float y = v[o0 + p.hold()[j][r]];
                        if (y > x + 1e-6f) {
                            x = y;
                            holdLeaf[j] = p.hold()[j][r];
                            holdPick[j] = r;
                            leaf = p.hold()[j][r];
                        }
                    }
                    if (count && holdLeaf[j] >= 0) {
                        CombatTricks.HOLD_RAISED.incrementAndGet();
                    }
                }
                if (u != null) {
                    if (u[o0 + leaf] > ub + 1e-6f) {            // their answer: best for them, on their values
                        ub = u[o0 + leaf];
                        mn = x;
                        mj = j;
                    }
                } else if (x < mn) {
                    mn = x;
                    mj = j;
                }
            }
            final CombatTricks.Sel s = p.ours().get(i);
            final CombatTricks.Sel b = p.ours().get(bi);
            final boolean cheaper = s.cardsSpent() < b.cardsSpent()
                    || (s.cardsSpent() == b.cardsSpent() && s.manaSpent() < b.manaSpent());
            if (mn > bv + 1e-6f || (Math.abs(mn - bv) <= 1e-6f && cheaper)) {
                bv = mn;
                bi = i;
                bj = mj;
            }
        }
        return new int[]{bi, bj};
    }

    /**
     * *** LAZY TRICK GAMES. *** An attack option's responses keep their trick games unvalued until something needs that
     * response: crack-first reads a verdict all of a game's leaves agree on without values, the bound resolves first
     * responses, the pruning resolves an option when it scores it ({@link #resolveSpans}). In force for the attack
     * declaration under way, outside attack declarations off, and off under the control arm (combatrollctl), which
     * rolls plain outcomes inside the search. A diagnostic that reads every response never switches it: it resolves
     * its own copy beside the search ({@link #besideBegin}), so the search it observes is the one it would make
     * without it.
     */
    private boolean lazyTricks;
    /**
     * Lazy trick games: the leaf each resolved outcome was replaced by, keyed by the outcome object. A copy of the
     * option lists taken before resolution (the crack-back loop's restore) holds the outcomes, and must be mapped back.
     */
    private Map<CombatOverlay, CombatOverlay> leafOf = new java.util.IdentityHashMap<>();

    /** Lazy trick games: the still-pending outcomes of these option spans, resolved now in one batch. */
    private void resolveSpans(List<CombatOverlay> outs, List<int[]> spans) {
        for (int[] sp : spans) {
            ensureBuilt(outs, sp);
        }
        if (!lazyTricks || pending.isEmpty()) {
            return;
        }
        final List<Integer> at = new ArrayList<>();
        for (int[] sp : spans) {
            for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
                if (pending.containsKey(outs.get(k))) {
                    at.add(k);
                }
            }
        }
        if (!at.isEmpty()) {
            resolveAt(outs, at);
        }
    }

    /**
     * Lazy trick games: crack-back on a still-pending outcome without valuing its game -- the verdict when every leaf
     * of the game gives the same one (whichever leaf the valuation would pick then gives it too), else null.
     */
    private Boolean agreedCrackback(CombatOverlay o, Player opp) {
        final Pending p = pending.get(o);
        if (p == null) {
            return null;
        }
        Boolean v = null;
        for (CombatOverlay l : p.leaves()) {
            final boolean x = crackbackLethalMemo(l, opp);
            if (v == null) {
                v = x;
            } else if (v != x) {
                return null;
            }
        }
        return v;
    }

    /** The other player of this combat. */
    private Player oppOf(Combat combat) {
        final Player atkP = combat.getAttackingPlayer();
        if (atkP != null && !me.equals(atkP)) {
            return atkP;
        }
        if (defendingPlayerCached != null) {
            return defendingPlayerCached;
        }
        for (Player p : me.getGame().getPlayers()) {
            if (!p.equals(me) && !p.hasLost()) {
                return p;
            }
        }
        return null;
    }

    /** Run {@code r} with the blocks of {@code plan} assigned to the live combat (for targeting checks), then restore. */
    private void withBlocks(Combat combat, List<Card[]> plan, Runnable r) {
        LureMemo.suspend();
        final List<Card[]> added = new ArrayList<>();
        try {
            for (Card[] pr : plan) {
                if (!combat.getBlockers(pr[0]).contains(pr[1])) {
                    combat.addBlocker(pr[0], pr[1]);
                    added.add(pr);
                }
            }
            r.run();
        } finally {
            for (Card[] pr : added) {
                combat.removeBlockAssignment(pr[0], pr[1]);
            }
            LureMemo.resume();
        }
    }

    /**
     * The combat on {@code plan} after blocks, our actions (max) then the opponent's board pumps (min).
     * Null when neither side can act, or our best is to do nothing against their best answer of nothing -- the outcome
     * is then {@code base}. Pairs that come out as the same board are valued once; between our sets of equal value the
     * one spending fewer cards, then less mana, is kept.
     */
    /**
     * The attackers whose paid attack trigger this combat's tricks must leave mana for: the option's own while declaring
     * the attack, else this combat's attackers whose trigger has not resolved and was answered yes
     * (ExternalController.unresolvedAttackTriggerAnswers).
     */
    private Set<Card> triggerPaysNow() {
        if (declaringAttack) {
            return currentPays;
        }
        final Map<Integer, Boolean> pending = ctl == null ? null : ctl.unresolvedAttackTriggerAnswers();
        if (pending == null) {
            return Set.of();
        }
        final Set<Card> out = new HashSet<>();
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (Boolean.TRUE.equals(pending.get(c.getId())) && attackTriggerCost(c) != null) {
                out.add(c);
            }
        }
        return out;
    }

    private void buildTricks(Combat combat, List<Card[]> plan, CombatOverlay base) {
        afterBlocks(() -> {
            buildTricks0(combat, plan, base);
            return null;
        });
    }

    private void buildTricks0(Combat combat, List<Card[]> plan, CombatOverlay base) {
        final List<Card> atk = attackersNow(combat);
        if (atk.isEmpty()) {
            return;
        }
        final Set<Card> paysNow = triggerPaysNow();
        final String key = trickKey(combat, plan);
        if (trickMemo.containsKey(key)) {
            final CombatOverlay m = trickMemo.get(key);
            if (m != null) {
                base.copyBoardFrom(m);                         // the same game was played before: the same leaf
            }
            return;
        }
        // the game is kept for the declaration (TrickGame): a read's world adds its columns to it, never plays it again
        final TrickGame gm = new TrickGame(key, plan, base);
        games.put(key, gm);
        gm.fsAllowed = step == null && committed == null && !gated(base);
        final long t0 = System.nanoTime();
        try {
            final Player opp = oppOf(combat);
            if (opp == null) {
                return;
            }
            gm.opp = opp;
            final List<Card> parts = new ArrayList<>(atk);
            for (Card[] pr : plan) {
                if (!parts.contains(pr[1])) {
                    parts.add(pr[1]);
                }
            }
            if (committed != null && committed.target != null && !parts.contains(committed.target)) {
                parts.add(committed.target);                   // their action aims at it: we may answer for it
            }
            final List<CombatTricks.Entry> catMe = catalogueOf(me);
            final List<CombatTricks.Entry> catOpp = catalogueOf(opp);
            final List<List<CombatTricks.Tpl>> tp = new ArrayList<>();
            if (CombatTricks.SAC_IN_COMBAT) {
                setCombatCtx(combat, plan, base);
            }
            if (catMe.isEmpty() && catOpp.isEmpty()) {
                trickMemo.put(key, null);
                return;
            }
            final Set<Integer> blockingIds = new HashSet<>();
            for (Card[] pr : plan) {
                blockingIds.add(pr[1].getId());
            }
            final Set<Integer> tappedByAttack = new HashSet<>();
            for (Card a : atk) {
                if (!a.hasKeyword(Keyword.VIGILANCE)) {
                    tappedByAttack.add(a.getId());
                }
            }
            gm.tappedByAttack = tappedByAttack;
            final boolean[] missed = {false};
            final java.util.function.Function<Player, java.util.function.BiPredicate<forge.game.spellability.SpellAbility, Card>> memoOnly =
                    who -> (sa, c) -> {
                        final Map<String, Boolean> ofSa = trickTargetMemo.get(sa);
                        final Boolean b = ofSa == null ? null : ofSa.get(c.getId() + ":"
                                + (atk.contains(c) ? "A" : "") + (blockingIds.contains(c.getId()) ? "B" : ""));
                        if (b == null) {
                            missed[0] = true;
                            return false;
                        }
                        return b;
                    };
            tp.add(CombatTricks.aim(catMe, me, parts, memoOnly.apply(me)));
            tp.add(CombatTricks.aim(catOpp, opp, parts, memoOnly.apply(opp)));
            if (missed[0]) {
                tp.clear();
                withBlocks(combat, plan, () -> {
                    for (Player who : List.of(me, opp)) {
                        // an attacker this combat taps is a tapped target (CombatTricks.canTargetInCombat): the key's
                        // "A" carries it, since whether an attacker taps is its own vigilance
                        tp.add(CombatTricks.aim(who == me ? catMe : catOpp, who, parts, (sa, c) ->
                                trickTargetMemo.computeIfAbsent(sa, x -> new HashMap<>()).computeIfAbsent(c.getId() + ":"
                                        + (atk.contains(c) ? "A" : "") + (blockingIds.contains(c.getId()) ? "B" : ""),
                                        k -> CombatTricks.canTargetInCombat(sa, c, who,
                                                tappedByAttack.contains(c.getId())))));
                    }
                });
            }
            // *** A TARGET'S TAX IS SETTLED HERE, WHERE THE ATTACK IS KNOWN. *** An attacker this combat taps earns a
            // reduction for a tapped target (Luminous Rebuke): the search declares on a combat of its own and taps
            // nothing, so a tax read later from the card alone would charge the reduction back
            for (List<CombatTricks.Tpl> side : tp) {
                for (CombatTricks.Tpl t : side) {
                    if (t.target != null) {
                        t.settleTax(tappedByAttack.contains(t.target.getId()));
                    }
                }
            }
            if (committed != null && committedSa != null) {
                for (CombatTricks.Entry e : catMe) {
                    if (e.kind() != CombatTricks.COUNTER) {
                        continue;
                    }
                    try {
                        if (committedSa.isCounterableBy(e.sa()) && e.sa().canTarget(committedSa)) {
                            tp.get(0).add(new CombatTricks.Tpl(e.sa(), e.host(), null, CombatTricks.COUNTER, 0, 0,
                                    e.cost(), 1, true));
                        }
                    } catch (RuntimeException ignored) {
                        Failures.fail("CombatSolver.buildTricks.counter", ignored);
                        // a counter this cannot judge is not offered
                    }
                }
            }
            // a host this combat taps cannot tap again for its ability, nor a creature a granted ability would tap
            for (List<CombatTricks.Tpl> side : tp) {
                side.removeIf(x -> x.tapCard() != null && tappedByAttack.contains(x.tapCard().getId()));
            }
            gm.tp = tp;
            if (tp.get(0).isEmpty() && tp.get(1).isEmpty()) {
                trickMemo.put(key, null);
                return;
            }
            List<CombatTricks.Source> srcMe = sourcesOf(me, tappedByAttack);
            if (!paysNow.isEmpty()) {
                final List<CombatTricks.Use> trigUses = triggerUses(paysNow, srcMe, me,
                        declaringAttack ? currentX : ctl == null ? null : ctl.unresolvedAttackTriggerX(), null);
                final List<Card> paid = trigUses == null ? null : CombatTricks.paySet(trigUses, srcMe, null);
                if (paid == null) {
                    // the option pays these triggers but the sources this combat leaves cannot: the tricks would be
                    // planned on mana the triggers need
                    Failures.fail("CombatSolver.triggerReserveUnpaid", "an option's paid attack triggers cannot be "
                            + "paid from this combat's free sources");
                }
                if (paid != null) {
                    final Set<Card> gone = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                    gone.addAll(paid);
                    final List<CombatTricks.Source> left = new ArrayList<>();
                    for (CombatTricks.Source x : srcMe) {
                        if (!gone.contains(x.card())) {
                            left.add(x);
                        }
                    }
                    srcMe = left;
                }
            }
            // this combat's taxes are paid before any trick, from the same sources: tricks plan on what they leave
            srcMe = withoutTax(me, srcMe, combat, plan);
            final List<CombatTricks.Source> srcOpp = withoutTax(opp, sourcesOf(opp, tappedByAttack), combat, plan);
            gm.srcMe = srcMe;
            gm.srcOpp = srcOpp;
            final List<CombatTricks.Sel> ours = CombatTricks.combos(tp.get(0),
                    candidateCounts(combat, plan, base, tp.get(0), srcMe, opp), srcMe, TRICKS_OURS_CAP);
            final List<int[]> countsOpp = candidateCounts(combat, plan, base, tp.get(1), srcOpp, me);
            gm.countsOpp = countsOpp;
            final List<CombatTricks.Sel> theirs = CombatTricks.combos(tp.get(1), countsOpp, srcOpp, TRICKS_THEIRS_CAP);
            if (ours.size() <= 1 && theirs.size() <= 1) {
                gm.ours = ours;
                gm.oursAll = ours;
                gm.theirs = theirs;
                trickMemo.put(key, null);
                return;
            }
            // *** A SET THAT LEAVES THE SAME COMBAT AS A CHEAPER ONE IS NEVER PLAYED. *** Each side's sets are collapsed
            // by the combat they produce against the other side doing nothing -- deaths and life -- into
            // the one spending fewest cards, then least mana; doing nothing is the cheapest of all, so a pump that
            // changes nothing is gone before anything is valued.
            final List<CombatTricks.Sel> nothing = List.of(new CombatTricks.Sel());
            // with their action on the stack, "nothing" still lets it resolve
            final CombatOverlay base0 = committed == null ? base : leaf(combat, plan, nothing.get(0), nothing.get(0));
            final Map<CombatTricks.Sel, CombatOverlay> oursLeaf = new java.util.IdentityHashMap<>();
            final Map<CombatTricks.Sel, CombatOverlay> theirsLeaf = new java.util.IdentityHashMap<>();
            final List<CombatTricks.Sel> oursC = cheapestByResult(combat, plan, ours, nothing.get(0), true, base0, null,
                    oursLeaf);
            final Set<String> theirKeysC = new HashSet<>();
            final List<CombatTricks.Sel> theirsC = cheapestByResult(combat, plan, theirs, nothing.get(0), false, base0,
                    theirKeysC, theirsLeaf);
            gm.theirKeys = theirKeysC;
            if (oursC.size() <= 1 && theirsC.size() <= 1) {
                gm.ours = oursC;
                gm.oursAll = ours;
                gm.theirs = theirsC;
                gm.base0 = base0;
                trickMemo.put(key, null);
                return;
            }
            // a hold row's answers come from every set: one that changes nothing while they do nothing (Giant Growth on a
            // blocker that lives anyway) is the answer to their ping
            final List<CombatTricks.Sel> oursAll = new ArrayList<>(ours);
            ours.clear();
            ours.addAll(oursC);
            theirs.clear();
            theirs.addAll(theirsC);
            SolverStats.TRICK_GAMES.incrementAndGet();
            final List<CombatOverlay> leaves = new ArrayList<>();
            final Map<String, Integer> byKey = new HashMap<>();
            final int[][] at = new int[ours.size()][theirs.size()];
            final String[] row0Key = new String[theirs.size()];     // row 0's result per column, for the hold rows
            // a creature of this combat strikes first: the first-strike damage step is a node of its own (fsNode)
            final boolean fsGame = step == null && committed == null && !gated(base)
                    && fsPossible(combat, plan, ours, theirs);
            final Fs[][] fs = fsGame ? new Fs[ours.size()][theirs.size()] : null;
            gm.nodes = fsGame ? new NodeCtx[ours.size()][theirs.size()] : null;
            for (int i = 0; i < ours.size(); i++) {
                for (int j = 0; j < theirs.size(); j++) {
                    if (fsGame) {
                        final NodeCtx[] nc = new NodeCtx[1];
                        final Fs f = fsNode(combat, plan, ours.get(i), theirs.get(j), tp, srcMe, srcOpp, opp, leaves,
                                byKey, nc);
                        gm.nodes[i][j] = nc[0];
                        if (f != null) {
                            fs[i][j] = f;
                            at[i][j] = -1;
                            continue;
                        }
                    }
                    final CombatOverlay l = i == 0 && j == 0 ? base0
                            : cellLeaf(combat, plan, ours.get(i), theirs.get(j), oursLeaf, theirsLeaf);
                    if (i == 0 && j > 0 && ours.get(0).tpls.isEmpty()) {
                        row0Key[j] = resultKey(l);
                    }
                    at[i][j] = leafIndex(leaves, byKey, l);
                }
            }
            // *** HOLDING IS A LINE (CombatTricks, the stack order). *** Row 0 is casting nothing; there, their set acting first
            // is answered: we respond and our answer resolves before it. Each of their sets gets our answers that change
            // what it leaves -- from every set of ours, the cheapest per result -- each a leaf in that order
            // (respondOrder); the cell is worth the best of answering and not. Without it the row let their ping
            // resolve unanswered, while the cast-first row now fizzles the pump, so no line held the pump up. Not with
            // their item already on the stack (committed): we are answering it now.
            int[][] hold = null;
            List<List<CombatTricks.Sel>> holdSets = null;
            if (committed == null && oursAll.size() > 1) {
                hold = new int[theirs.size()][];
                holdSets = new ArrayList<>(java.util.Collections.nCopies(theirs.size(), (List<CombatTricks.Sel>) null));
                respondOrder = true;
                try {
                    for (int j = 1; j < theirs.size(); j++) {
                        final HoldRow h = holdRow(combat, plan, oursAll, theirs.get(j), leaves, byKey, row0Key[j]);
                        if (h == null) {
                            continue;
                        }
                        hold[j] = h.idx();
                        holdSets.set(j, h.sets());
                        CombatTricks.HOLD_ROWS.incrementAndGet();
                    }
                } finally {
                    respondOrder = false;
                }
            }
            int[] later = null;
            int[][] laterHold = null;
            int noneAt = -1;
            if (!ours.isEmpty() && ours.get(0).isEmpty() && !theirs.isEmpty() && theirs.get(0).isEmpty()) {
                // the no-trick board: the plain cell's leaf, or where that cell is a first-strike node, the node's own
                // no-trick cell (nobody casting in either step)
                noneAt = at[0][0];
                if (noneAt < 0 && fs != null && fs[0][0] != null && !fs[0][0].ours().isEmpty()
                        && fs[0][0].ours().get(0).isEmpty() && !fs[0][0].theirs().isEmpty()
                        && fs[0][0].theirs().get(0).isEmpty()) {
                    noneAt = fs[0][0].at()[0][0];
                }
                if (noneAt < 0) {
                    CHARGE_FS_SKIPPED.incrementAndGet();   // no single no-trick leaf to lay the later casts on
                } else {
                    final CombatOverlay none = leaves.get(noneAt);
                    later = new int[ours.size()];
                    for (int i = 0; i < ours.size(); i++) {
                        final CombatOverlay lb = i == 0 ? null : laterBoard(none, ours.get(i));
                        later[i] = lb == null ? -1 : leafIndex(leaves, byKey, lb);
                    }
                    if (hold != null) {
                        laterHold = new int[hold.length][];
                        for (int j = 0; j < hold.length; j++) {
                            if (hold[j] == null) {
                                continue;
                            }
                            laterHold[j] = new int[hold[j].length];
                            for (int r = 0; r < hold[j].length; r++) {
                                final CombatOverlay lb = laterBoard(none, holdSets.get(j).get(r));
                                laterHold[j][r] = lb == null ? -1 : leafIndex(leaves, byKey, lb);
                            }
                        }
                    }
                }
            }
            final Pending pnd = new Pending(key, ours, theirs, leaves, at, fs, hold, holdSets, later, laterHold, noneAt);
            gm.ours = ours;
            gm.oursAll = oursAll;
            gm.theirs = theirs;
            gm.base0 = base0;
            gm.leaves = leaves;
            gm.byKey = byKey;
            gm.p = pnd;
            pending.put(base, pnd);
        } finally {
            CombatTricks.COMBAT_CTX.remove();
            SolverStats.TRICK_NS.addAndGet(System.nanoTime() - t0);
        }
    }

    /**
     * Our answers to their set {@code tj} acting first, our answer resolving before it (the hold row; call with
     * respondOrder set): from every set of ours, each that changes what {@code tj} leaves, the cheapest per result, each
     * its leaf in {@code leaves}. Null when no answer changes anything.
     */
    private HoldRow holdRow(Combat combat, List<Card[]> plan, List<CombatTricks.Sel> oursAll, CombatTricks.Sel tj,
                            List<CombatOverlay> leaves, Map<String, Integer> byKey, String row0Key) {
        // *** UNANSWERED IS ROW 0. *** Our casting nothing in response leaves what the grid's row-0 cell leaves -- the
        // response order fizzles nothing of theirs when ours is empty -- except their face damage to us, which resolves
        // first only when they act first: with such a set the leaf is built in this order, else the caller's key stands.
        boolean faceAtUs = false;
        for (CombatTricks.Tpl t : tj.tpls) {
            faceAtUs |= t.kind == CombatTricks.FACE && me.equals(t.face);
        }
        final String unanswered = row0Key != null && !faceAtUs && oursAll.get(0).tpls.isEmpty() ? row0Key
                : resultKey(leaf(combat, plan, oursAll.get(0), tj));
        final Map<String, CombatTricks.Sel> bestSet = new LinkedHashMap<>();
        final Map<String, CombatOverlay> bestLeaf = new HashMap<>();
        for (int r = 1; r < oursAll.size(); r++) {
            final CombatTricks.Sel s = oursAll.get(r);
            final CombatOverlay l = gridLeaf(combat, plan, s, tj);  // divisions only for an answer leafIndex keeps
            final String k = resultKey(l);
            if (k.equals(unanswered)) {
                continue;
            }
            final CombatTricks.Sel b = bestSet.get(k);
            if (b == null || s.cardsSpent() < b.cardsSpent()
                    || (s.cardsSpent() == b.cardsSpent() && s.manaSpent() < b.manaSpent())) {
                bestSet.put(k, s);
                bestLeaf.put(k, l);
            }
        }
        if (bestSet.isEmpty()) {
            return null;
        }
        final int[] idx = new int[bestSet.size()];
        final List<CombatTricks.Sel> sets = new ArrayList<>(bestSet.size());
        int n = 0;
        for (Map.Entry<String, CombatTricks.Sel> e : bestSet.entrySet()) {
            idx[n++] = leafIndex(leaves, byKey, bestLeaf.get(e.getKey()));
            sets.add(e.getValue());
        }
        return new HoldRow(idx, sets);
    }

    /** Who dies in this combat before any trick, and each player's life after it (CombatTricks.SAC_IN_COMBAT). */
    private void setCombatCtx(Combat combat, List<Card[]> plan, CombatOverlay base) {
        final Set<Integer> blockerIds = new HashSet<>();
        for (Card[] pr : plan) {
            blockerIds.add(pr[1].getId());
        }
        CombatTricks.COMBAT_CTX.set(new CombatTricks.CombatCtx(new HashSet<>(base.gone), new HashMap<>(base.life),
                combatKillers(combat, plan), blockerIds));
    }

    /**
     * The ids whose combat damage kills a creature under {@code plan} before any trick (CombatTricks.chumpNow): an attacker
     * that kills one of its blockers, and the blockers of an attacker they kill.
     */
    private Set<Integer> combatKillers(Combat combat, List<Card[]> plan) {
        final Map<Card, List<Card>> byA = new LinkedHashMap<>();
        for (Card[] pr : plan) {
            byA.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
        }
        final Set<Integer> out = new HashSet<>();
        for (Map.Entry<Card, List<Card>> e : byA.entrySet()) {
            final Band bd = band(combat, e.getKey(), e.getValue());
            if (!bd.deadBlockers().isEmpty()) {
                out.add(e.getKey().getId());
            }
            if (bd.aDies()) {
                for (Card b : e.getValue()) {
                    out.add(b.getId());
                }
            }
        }
        return out;
    }

    /** This combat's creatures: its attackers, then the blockers of {@code plan}. */
    private List<Card> participants(Combat combat, List<Card[]> plan) {
        final List<Card> parts = new ArrayList<>(attackersNow(combat));
        for (Card[] pr : plan) {
            if (!parts.contains(pr[1])) {
                parts.add(pr[1]);
            }
        }
        return parts;
    }

    private static boolean strikesFirst(List<String> kws) {
        return kws.contains("First Strike") || kws.contains("Double Strike");
    }

    /**
     * Can this combat have a first-strike step the node models: a creature of it with first or double strike, or a set
     * that grants one; no attacker on a planeswalker or battle (each step's loyalty loss would be read alone), and no
     * creature of it that can regenerate (a shield spent in the first step would be spent again in the second).
     */
    private boolean fsPossible(Combat combat, List<Card[]> plan, List<CombatTricks.Sel> ours,
                               List<CombatTricks.Sel> theirs) {
        for (Card a : attackersNow(combat)) {
            if (defenderOf(combat, a) instanceof Card) {
                return false;
            }
        }
        boolean strike = false;
        for (Card c : participants(combat, plan)) {
            if (c.getShieldCount() > 0 || regenMemo.computeIfAbsent(c.getId(),
                    id -> forge.ai.ComputerUtil.canRegenerate(c.getController(), c))) {
                return false;
            }
            strike |= c.hasFirstStrike() || c.hasDoubleStrike();
        }
        for (List<CombatTricks.Sel> side : List.of(ours, theirs)) {
            for (CombatTricks.Sel s : side) {
                for (List<String> kws : CombatTricks.grants(s).values()) {
                    strike |= strikesFirst(kws);
                }
            }
        }
        return strike;
    }

    /** Kinds of a set played before first-strike damage whose effects the node carries across it ({@link #fsNode}). */
    private static final Set<Integer> FS_CARRIED = Set.of(CombatTricks.PUMP, CombatTricks.DESTROY, CombatTricks.DAMAGE,
            CombatTricks.EXILE, CombatTricks.EDICT, CombatTricks.FACE);

    /**
     * *** THE FIRST-STRIKE DAMAGE STEP IS A NODE OF THE TRICK GAME. *** When a creature of this combat strikes first,
     * both players get priority after first-strike damage, before regular damage. Under the pair of sets {@code si}
     * (ours) and {@code sj} (theirs) played after blocks, the first-strike step is played alone ({@link Step}); on the
     * board it leaves each side plays again from what that pair left ({@link #fsSets}), ours first, then their answer;
     * each pair there is the regular step played on that board, and its leaf is both steps together
     * ({@link CombatOverlay#afterSteps}). The pair is worth its node's value, so a trick held until after first-strike
     * damage is weighed against casting it now. Null -- the pair is then the one-step leaf it always was -- when neither
     * side can act at the node, when the pair's sets have effects the node does not carry across ({@link #FS_CARRIED}:
     * a regeneration, a blink, a redirect, a cast, a fog, an untap), when nothing strikes first under the pair, or when a
     * step cannot be modelled.
     */
    private Fs fsNode(Combat combat, List<Card[]> plan, CombatTricks.Sel si, CombatTricks.Sel sj,
                      List<List<CombatTricks.Tpl>> tp, List<CombatTricks.Source> srcMe,
                      List<CombatTricks.Source> srcOpp, Player opp, List<CombatOverlay> leaves,
                      Map<String, Integer> byKey) {
        return fsNode(combat, plan, si, sj, tp, srcMe, srcOpp, opp, leaves, byKey, null);
    }

    /**
     * {@link #fsNode}, its context put in {@code ctxOut[0]} once the first step is modelled (a node or not: a cell with
     * no second set at the node gets one when a read's world adds a trick there), for fsExtend.
     */
    private Fs fsNode(Combat combat, List<Card[]> plan, CombatTricks.Sel si, CombatTricks.Sel sj,
                      List<List<CombatTricks.Tpl>> tp, List<CombatTricks.Source> srcMe,
                      List<CombatTricks.Source> srcOpp, Player opp, List<CombatOverlay> leaves,
                      Map<String, Integer> byKey, NodeCtx[] ctxOut) {
        for (CombatTricks.Sel s : List.of(si, sj)) {
            for (CombatTricks.Tpl t : s.tpls) {
                if (!FS_CARRIED.contains(t.kind) || t.payoff.untap()) {
                    return null;
                }
            }
        }
        if (CombatTricks.fizzleAgainst(si, sj, null) != si) {
            return null;                                   // the node carries both sets whole; the leaf fizzles ours
        }
        final FirstStep f1 = firstStep(combat, plan, si, sj);
        if (f1 == null) {
            return null;
        }
        final CombatOverlay a = f1.a();
        final CombatOverlay zero = f1.zero();
        final Set<Integer> out = f1.out();
        final Step was = step;
        stepFailed = false;
        try {
            final Step stepNow = new Step(false, f1.first(), f1.marked(), out, f1.carry(), f1.kw(), null);
            step = stepNow;
            final List<CombatTricks.Sel> ours = fsSets(combat, plan, a, tp.get(0), si, srcMe, opp, out, TRICKS_OURS_CAP);
            final FsPool theirPool = ManaPlans.withPoolGone(me.getGame().getPlayers(),
                    () -> fsPool(combat, plan, a, tp.get(1), sj, srcOpp, me, out));
            final List<CombatTricks.Sel> theirs = ManaPlans.withPoolGone(me.getGame().getPlayers(),
                    () -> CombatTricks.combos(theirPool.keep(), theirPool.counts(), theirPool.avail(), TRICKS_THEIRS_CAP));
            if (ours.size() <= 1 && theirs.size() <= 1) {
                if (ctxOut != null) {
                    ctxOut[0] = new NodeCtx(stepNow, a, zero, out, sj, ours, theirs, null, null, null, theirPool);
                }
                return null;
            }
            final CombatTricks.Sel none = new CombatTricks.Sel();
            final CombatOverlay b00 = leaf(combat, plan, none, none);
            final Map<CombatTricks.Sel, CombatOverlay> oursLeaf = new java.util.IdentityHashMap<>();
            final Map<CombatTricks.Sel, CombatOverlay> theirsLeaf = new java.util.IdentityHashMap<>();
            final List<CombatTricks.Sel> oursC = cheapestByResult(combat, plan, ours, none, true, b00, null, oursLeaf);
            final Set<String> theirKeys = new HashSet<>();
            final List<CombatTricks.Sel> theirsC = cheapestByResult(combat, plan, theirs, none, false, b00, theirKeys,
                    theirsLeaf);
            if (stepFailed) {
                SolverStats.FS_UNMODELLED.incrementAndGet();
                return null;
            }
            if (oursC.size() <= 1 && theirsC.size() <= 1) {
                if (ctxOut != null) {
                    ctxOut[0] = new NodeCtx(stepNow, a, zero, out, sj, oursC, theirsC, theirKeys, b00, null, theirPool);
                }
                return null;
            }
            final CombatOverlay[][] boards = new CombatOverlay[oursC.size()][theirsC.size()];
            for (int k = 0; k < oursC.size(); k++) {
                for (int l = 0; l < theirsC.size(); l++) {
                    final CombatOverlay b = k == 0 && l == 0 ? b00
                            : cellLeaf(combat, plan, oursC.get(k), theirsC.get(l), oursLeaf, theirsLeaf);
                    boards[k][l] = CombatOverlay.afterSteps(a, b, zero, me.getGame());
                }
            }
            if (stepFailed) {
                SolverStats.FS_UNMODELLED.incrementAndGet();
                return null;
            }
            final int[][] at = new int[oursC.size()][theirsC.size()];
            for (int k = 0; k < oursC.size(); k++) {
                for (int l = 0; l < theirsC.size(); l++) {
                    at[k][l] = leafIndex(leaves, byKey, boards[k][l]);
                }
            }
            SolverStats.FS_NODES.incrementAndGet();
            if (ctxOut != null) {
                ctxOut[0] = new NodeCtx(stepNow, a, zero, out, sj, oursC, theirsC, theirKeys, b00, at, theirPool);
            }
            return new Fs(oursC, theirsC, at);
        } finally {
            step = was;
        }
    }

    /** The first-strike damage step played alone under one pair of sets ({@link #firstStep}). */
    private record FirstStep(CombatOverlay a, CombatOverlay zero, Set<Integer> out, Set<Integer> first,
                             Map<Integer, Integer> marked, Map<Card, int[]> carry, Map<Card, List<String>> kw) {
    }

    /**
     * The first-strike damage step alone under sets {@code si} (ours) and {@code sj} (theirs): its board, the board
     * every outcome starts from, what it took out of play, the creatures that struck in it, the damage it marked, and
     * the pumps and keywords the sets carry into the regular step. Null when nothing strikes first under the pair, or
     * the step cannot be modelled. {@link #step} is as it was on return.
     */
    private FirstStep firstStep(Combat combat, List<Card[]> plan, CombatTricks.Sel si, CombatTricks.Sel sj) {
        final Map<Card, List<String>> kw = new HashMap<>();
        final Map<Card, int[]> carry = new HashMap<>();
        final Set<Card> takenBefore = new HashSet<>();     // out of combat before any damage
        for (CombatTricks.Sel s : List.of(si, sj)) {
            for (Map.Entry<Card, List<String>> e : CombatTricks.grants(s).entrySet()) {
                kw.computeIfAbsent(e.getKey(), k -> new ArrayList<>()).addAll(e.getValue());
            }
            for (Map.Entry<Card, int[]> e : CombatTricks.boosts(s).entrySet()) {
                final int[] x = carry.computeIfAbsent(e.getKey(), k -> new int[2]);
                x[0] += e.getValue()[0];
                x[1] += e.getValue()[1];
            }
            for (CombatTricks.Tpl t : s.tpls) {
                if (t.target != null && (t.kind == CombatTricks.DESTROY || t.kind == CombatTricks.EXILE
                        || t.kind == CombatTricks.EDICT)) {
                    takenBefore.add(t.target);
                }
                if (t.sacsHost) {
                    takenBefore.add(t.host);
                }
            }
            takenBefore.addAll(CombatTricks.sacrificed(s));
        }
        // the creatures that strike first under this pair: they deal no regular damage unless they strike twice
        final Set<Integer> first = new HashSet<>();
        boolean strikes = false;
        for (Card c : participants(combat, plan)) {
            if (c.hasFirstStrike() || c.hasDoubleStrike() || strikesFirst(kw.getOrDefault(c, List.of()))) {
                first.add(c.getId());
                strikes |= !takenBefore.contains(c);
            }
        }
        if (!strikes) {
            return null;
        }
        final Step was = step;
        stepFailed = false;
        try {
            step = new Step(true, Set.of(), null, null, null, null, null);
            final CombatOverlay a = leaf(combat, plan, si, sj);
            if (stepFailed) {
                SolverStats.FS_UNMODELLED.incrementAndGet();
                return null;
            }
            // the board every outcome of this search starts from: what the first step changed is measured from it
            final CombatOverlay zero = newOutcome();
            final Set<Integer> out = new HashSet<>(a.gone);
            out.addAll(a.exiledFromPlay);
            out.addAll(a.bounced);
            final Map<Integer, Integer> marked = new HashMap<>();
            for (Map.Entry<Integer, Integer> e : a.damage.entrySet()) {
                final Card c = me.getGame().findById(e.getKey());
                final int z = c == null ? 0 : zero.damage.getOrDefault(e.getKey(), c.getDamage());
                if (c != null && !out.contains(e.getKey()) && e.getValue() > z) {
                    marked.put(e.getKey(), e.getValue() - z);
                }
            }
            return new FirstStep(a, zero, out, first, marked, carry, kw);
        } finally {
            step = was;
        }
    }

    /**
     * *** BOTH DAMAGE STEPS, WITH WHAT CHANGED BETWEEN THEM. *** The combat without sets played as two steps: the
     * first-strike step, then the regular step on the board it leaves with {@code between} laid on (a dead lord's lost
     * bonus, as a negative pump, and {@code kwLost} the keywords it took), composed as fsNode composes its leaves
     * ({@link CombatOverlay#afterSteps}). Null when the step model cannot express it, or a survivor dies to the loss
     * between the steps.
     */
    private CombatOverlay bothSteps(Combat combat, List<Card[]> plan, Map<Card, int[]> between,
                                    Map<Card, List<String>> kwLost) {
        final CombatTricks.Sel none = new CombatTricks.Sel();
        final boolean carryOuter = noLeafCarry;
        noLeafCarry = true;
        final FirstStep f1;
        try {
            f1 = firstStep(combat, plan, none, none);
        } finally {
            noLeafCarry = carryOuter;
        }
        if (f1 == null) {
            return null;
        }
        // a survivor whose first-strike damage the lost toughness makes lethal dies before regular damage: the step
        // lays marked damage as lost toughness and never takes a creature to 0, so that death is not expressed here
        for (Map.Entry<Card, int[]> e : between.entrySet()) {
            final Card c = e.getKey();
            if (f1.out().contains(c.getId())) {
                continue;
            }
            final int[] pump = f1.carry().getOrDefault(c, new int[2]);
            final boolean indestructible = c.hasKeyword(Keyword.INDESTRUCTIBLE)
                    && !kwLost.getOrDefault(c, List.of()).contains(Keyword.INDESTRUCTIBLE.toString());
            if (c.getNetToughness() + pump[1] + e.getValue()[1] - c.getDamage()
                    - f1.marked().getOrDefault(c.getId(), 0) <= 0 && !indestructible) {
                return null;
            }
        }
        final Map<Card, int[]> carry = new HashMap<>();
        for (Map<Card, int[]> m : List.of(f1.carry(), between)) {
            for (Map.Entry<Card, int[]> e : m.entrySet()) {
                final int[] x = carry.computeIfAbsent(e.getKey(), k -> new int[2]);
                x[0] += e.getValue()[0];
                x[1] += e.getValue()[1];
            }
        }
        final Step was = step;
        final boolean carryWas = noLeafCarry;
        stepFailed = false;
        noLeafCarry = true;
        try {
            step = new Step(false, f1.first(), f1.marked(), f1.out(), carry, f1.kw(), kwLost);
            final CombatOverlay b = leaf(combat, plan, none, none);
            if (stepFailed) {
                SolverStats.FS_UNMODELLED.incrementAndGet();
                return null;
            }
            return CombatOverlay.afterSteps(f1.a(), b, f1.zero(), me.getGame());
        } finally {
            step = was;
            noLeafCarry = carryWas;
        }
    }

    /**
     * One side's sets at the first-strike node: its actions that the sets played before ({@code used}) left -- a card
     * from hand not cast, an activation its limit still allows, a host neither tapped nor gone, a target still in play,
     * no sacrifice of another creature (its fodder is read before damage) -- paid from the sources {@code used} left
     * untapped, at the candidate counts read on the first step's board {@code a}.
     */
    private List<CombatTricks.Sel> fsSets(Combat combat, List<Card[]> plan, CombatOverlay a, List<CombatTricks.Tpl> all,
                                         CombatTricks.Sel used, List<CombatTricks.Source> src, Player foe,
                                         Set<Integer> out, int cap) {
        // the regular damage step is a later step than the one this node is built in: the pool floating now is gone
        return ManaPlans.withPoolGone(me.getGame().getPlayers(),
                () -> fsSets0(combat, plan, a, all, used, src, foe, out, cap));
    }

    private List<CombatTricks.Sel> fsSets0(Combat combat, List<Card[]> plan, CombatOverlay a, List<CombatTricks.Tpl> all,
                                         CombatTricks.Sel used, List<CombatTricks.Source> src, Player foe,
                                         Set<Integer> out, int cap) {
        final FsPool pool = fsPool(combat, plan, a, all, used, src, foe, out);
        return CombatTricks.combos(pool.keep(), pool.counts(), pool.avail(), cap);
    }

    /** One side's actions at a first-strike node, each with the counts worth trying, and the sources that pay them. */
    private record FsPool(List<CombatTricks.Tpl> keep, List<int[]> counts, List<CombatTricks.Source> avail) {}

    /**
     * {@link #fsSets}' actions before they are combined: kept so a read's world adds its trick's actions to the same pool
     * (fsExtend) instead of reading the node's again.
     */
    private FsPool fsPool(Combat combat, List<Card[]> plan, CombatOverlay a, List<CombatTricks.Tpl> all,
                          CombatTricks.Sel used, List<CombatTricks.Source> src, Player foe, Set<Integer> out) {
        final List<CombatTricks.Source> avail = new ArrayList<>();
        for (CombatTricks.Source s : src) {
            final int id = s.card().getId();
            if (!used.paidBy.contains(s.card()) && !Boolean.TRUE.equals(a.tapped.get(id)) && !out.contains(id)) {
                avail.add(s);
            }
        }
        final List<CombatTricks.Tpl> tpls = new ArrayList<>();
        final List<Integer> left = new ArrayList<>();
        for (CombatTricks.Tpl t : all) {
            if (t.fodder != null || (t.target != null && out.contains(t.target.getId()))
                    || (!t.fromHand && out.contains(t.host.getId()))
                    || (t.tapCard() != null && Boolean.TRUE.equals(a.tapped.get(t.tapCard().getId())))
                    || (t.helper != null && out.contains(t.helper.getId()))) {
                continue;
            }
            int usedN = 0;
            boolean cast = false;
            for (int i = 0; i < used.tpls.size(); i++) {
                final CombatTricks.Tpl u = used.tpls.get(i);
                cast |= t.fromHand && u.fromHand && u.host.equals(t.host);
                if (u.sa == t.sa) {
                    usedN += used.counts.get(i);
                }
            }
            if (cast || t.max - usedN <= 0) {
                continue;
            }
            tpls.add(t);
            left.add(t.max - usedN);
        }
        if (tpls.isEmpty() || avail.isEmpty()) {
            return new FsPool(List.of(), List.of(), avail);
        }
        final List<int[]> counts = candidateCounts(combat, plan, a, tpls, avail, foe);
        final List<CombatTricks.Tpl> keep = new ArrayList<>();
        final List<int[]> keepCounts = new ArrayList<>();
        for (int i = 0; i < tpls.size(); i++) {
            final int lim = left.get(i);
            final int[] c = java.util.Arrays.stream(counts.get(i)).filter(n -> n <= lim).toArray();
            if (c.length > 0) {
                keep.add(tpls.get(i));
                keepCounts.add(c);
            }
        }
        return new FsPool(keep, keepCounts, avail);
    }

    /**
     * *** LIVE IN THE FIRST-STRIKE DAMAGE STEP. *** First-strike damage is dealt and its deaths are off the board; what is
     * left is the regular step, which the trick game plays alone ({@link Step}: a creature that dealt first-strike damage
     * deals none now unless it has double strike). A combat the gate sends to the engine is handed to the policy, as
     * this step always was: a copy's roll plays its sets as blockers are declared, which is past.
     */
    private CombatTricks.Sel fsStepPlan(Combat combat, List<Card[]> plan) {
        if (gated(outcomeOf0(combat, plan))) {
            stepHandoff = true;
            SolverStats.FS_LIVE_HANDOFF.incrementAndGet();
            return null;
        }
        final Set<Integer> dealt = new HashSet<>();
        for (Card c : combat.azDealtFirstStrikeDamage()) {
            dealt.add(c.getId());
        }
        stepFailed = false;
        step = new Step(false, dealt, null, null, null, null, null);
        try {
            final CombatTricks.Sel none = new CombatTricks.Sel();
            final CombatOverlay base = leaf(combat, plan, none, none);
            buildTricks(combat, plan, base);
            final List<CombatOverlay> one = new ArrayList<>(List.of(base));
            resolvePending(one);
            if (stepFailed) {
                stepHandoff = true;
                SolverStats.FS_LIVE_HANDOFF.incrementAndGet();
                return null;
            }
            SolverStats.FS_LIVE.incrementAndGet();
            final CombatOverlay o = one.get(0);
            return o.trickOurs == null || o.trickOurs.isEmpty() ? null : o.trickOurs;
        } finally {
            step = null;
        }
    }

    /**
     * *** FREE COMBAT DAMAGE DIVISION (no damage assignment order), CHOSEN BY THE VALUE HEAD. *** For our attacker
     * blocked by several creatures, the candidates are the MAXIMAL sets of its blockers it can kill with the damage it
     * deals now (DamageSplit.killSets, the search's candidates too). Each is the outcome the search composes for that
     * division (outcomeOf0 with the kill forced: its deaths, carried triggers and trample), valued by the value head,
     * as the search values it (divisionChoices). Null when there is one candidate or none (the caller divides as before).
     */
    Map<Card, Integer> chooseDamage(Combat combat, Card attacker, List<Card> blockers, int damage, GameEntity defender) {
        // an attacker no longer in a band (removed from combat: a regeneration in the first-strike step) is asked nothing
        if (blockers == null || blockers.size() < 2 || damage <= 0 || combat.getBandOfAttacker(attacker) == null) {
            return null;
        }
        final List<Card> bl = byId(blockers);
        final int[] need = DamageSplit.need(attacker, bl);
        final boolean[] immune = DamageSplit.immune(attacker, bl, need);
        final int[] sets = DamageSplit.killSets(bl, need, immune, damage);
        if (sets.length <= 1) {
            return null;
        }
        CrackBack.canBlockMemoReset(me.getGame());
        declaringAttack = me.equals(combat.getAttackingPlayer());
        attackTaxUnpaid = false;                           // after blocks: every tax of this combat is paid
        blockTaxUnpaid = false;
        defendingPlayerCached = oppOf(combat);
        LureMemo.begin();
        try {
            final List<Card[]> plan = new ArrayList<>();
            for (Card a : combat.getAttackers()) {
                if (combat.getBandOfAttacker(a) == null) {
                    continue;                              // out of combat: it deals and takes nothing
                }
                for (Card b : combat.getBlockers(a)) {
                    plan.add(new Card[]{a, b});
                }
            }
            final List<CombatOverlay> boards = new ArrayList<>();
            for (int m : sets) {
                division = Map.of(attacker.getId(), m);
                try {
                    boards.add(outcomeOf0(combat, plan));
                } finally {
                    division = null;
                }
            }
            int best = agent == null ? -1 : agent.damagePiano(sets.length);
            if (best < 0) {
                final float[] v = overlayValues(boards);
                best = 0;
                for (int i = 1; i < v.length; i++) {
                    if (v[i] > v[best]) {
                        best = i;
                    }
                }
                if (agent != null) {
                    agent.logDamage(sets.length, best);
                }
            }
            final Map<Card, Integer> out = new java.util.LinkedHashMap<>();
            int left = damage;
            for (int i = 0; i < bl.size(); i++) {
                if ((sets[best] >> i & 1) != 0) {
                    out.put(bl.get(i), need[i]);
                    left -= need[i];
                }
            }
            if (left > 0) {
                if (attacker.hasKeyword(Keyword.TRAMPLE) && defender != null) {
                    out.put(null, left);
                } else {
                    Card sink = null;
                    for (Card b : bl) {
                        if (!out.containsKey(b) && !immune[bl.indexOf(b)]) {
                            sink = b;
                            break;
                        }
                    }
                    out.merge(sink != null ? sink : bl.get(0), left, Integer::sum);
                }
            }
            SolverStats.DAMAGE_CHOSEN.incrementAndGet();
            return out;
        } finally {
            LureMemo.end();
        }
    }

    /** In a trick leaf: their mana sources a regeneration against our spells taps. */
    private final Set<Integer> trickRegenTapped = new HashSet<>();

    /**
     * Grant {@code c} the combat keywords {@code kws} for a trick leaf's predictions (undone with the leaf's pumps, in
     * reverse): a timestamped keyword change, and the keyword cache rebuilt, since combat reads the cache.
     */
    private void grantKw(Card c, List<String> kws, List<Object[]> applied) {
        final long ts = TRICK_TS.incrementAndGet();
        c.addChangedCardKeywords(new ArrayList<>(kws), null, false, ts, null, false);
        c.updateKeywordsCache();
        applied.add(new Object[]{c, ts, Boolean.TRUE});
        trickKw.merge(c.getId(), String.join("+", kws), (x, y) -> x + "+" + y);
        trickTouched.putIfAbsent(c.getId(), new int[2]);
    }

    /**
     * The counts worth trying for each action: a spell or one-shot action once; a repeatable pump only at the counts
     * that change its combat -- in a block, the fewest activations with which its creature TRADES (kills what it
     * fights, and dies), EATS (kills and survives) or SURVIVES; unblocked, ALL IN (as many as the mana pays), the
     * fewest that make the attack LETHAL to {@code foe} (life after the combat as declared), and SPARE: the most that
     * still leave every spell in our hand castable after them, each on its own (the opponent's hand is taken as empty,
     * so theirs is all in) -- each alone, the other actions not taken. Between none, spare and all in, the value head
     * decides: the mana a pump taps shows on the board it values.
     */
    private List<int[]> candidateCounts(Combat combat, List<Card[]> plan, CombatOverlay base, List<CombatTricks.Tpl> tpls,
                                        List<CombatTricks.Source> avail, Player foe) {
        final List<int[]> out = new ArrayList<>();
        for (CombatTricks.Tpl t : tpls) {
            if (t.kind == CombatTricks.PUMP && t.target != null && CombatTricks.hostile(t.kind, t.p, t.t)) {
                // a shrink on their creature: once, and the fewest uses that take its toughness to 0
                int kill = 0;
                if (t.t < 0 && t.max > 1) {
                    final int left = t.target.getNetToughness() - t.target.getDamage();
                    final int c = (left + (-t.t) - 1) / (-t.t);
                    if (c > 1 && c <= t.max && CombatTricks.paySet(t.uses(c), avail,
                            null) != null) {
                        kill = c;
                    }
                }
                out.add(kill > 1 ? new int[]{1, kill} : new int[]{1});
                continue;
            }
            if (t.kind != CombatTricks.PUMP || t.max <= 1 || t.target == null) {
                out.add(new int[]{1});
                continue;
            }
            final int most = CombatTricks.repeats(t, avail, Math.min(t.max, 20));
            final java.util.TreeSet<Integer> cs = new java.util.TreeSet<>();
            final Card x = t.target;
            Card attacker = null;
            final List<Card> blockers = new ArrayList<>();
            boolean xAttacks = false;
            for (Card[] pr : plan) {
                if (pr[0].equals(x)) {
                    attacker = x;
                    xAttacks = true;
                    blockers.add(pr[1]);
                } else if (pr[1].equals(x)) {
                    attacker = pr[0];
                }
            }
            if (attacker != null && !xAttacks) {
                for (Card[] pr : plan) {
                    if (pr[0].equals(attacker)) {
                        blockers.add(pr[1]);
                    }
                }
            }
            if (attacker == null && attackersNow(combat).contains(x)) {
                // unblocked: the fewest activations that make the attack lethal
                final GameEntity def = defenderOf(combat, x);
                if (def instanceof Player && t.p > 0) {
                    final int left = base.life.getOrDefault((Player) def, ((Player) def).getLife());
                    final int per = t.p * (x.hasKeyword(Keyword.DOUBLE_STRIKE) ? 2 : 1);
                    final int c = left <= 0 ? 0 : (left + per - 1) / per;
                    if (c >= 1 && c <= most) {
                        cs.add(c);
                    }
                }
                // all in and spare are counts of DAMAGE: a pump that gives up power (-1/+1) only takes damage away
                // from an unblocked attacker, so it is never tried there
                if (most >= 1 && t.p > 0) {
                    cs.add(most);                              // all in
                    final int spare = spareCount(t, avail, most);
                    if (spare >= 1) {
                        cs.add(spare);
                    }
                }
            } else if (attacker != null) {
                boolean trade = false;
                boolean eat = false;
                boolean survive = false;
                for (int c = 1; c <= most && !(trade && eat && survive); c++) {
                    final Band bd = bandWith(combat, attacker, blockers, x, t.p * c, t.t * c);
                    final boolean xDies = xAttacks ? bd.aDies() : bd.deadBlockers().contains(x);
                    final boolean kills = xAttacks ? !bd.deadBlockers().isEmpty() : bd.aDies();
                    if (kills && xDies && !trade) {
                        trade = true;
                        cs.add(c);
                    }
                    if (kills && !xDies && !eat) {
                        eat = true;
                        cs.add(c);
                    }
                    if (!xDies && !survive) {
                        survive = true;
                        cs.add(c);
                    }
                }
            }
            final int[] arr = new int[cs.size()];
            int i = 0;
            for (int c : cs) {
                arr[i++] = c;
            }
            out.add(arr);
        }
        return out;
    }

    /**
     * The most uses of {@code t} (up to {@code most}) after which every spell in its controller's hand that is castable
     * now still is, each on its own; {@code most} when the hand holds none (the opponent's hand is taken as empty).
     */
    private int spareCount(CombatTricks.Tpl t, List<CombatTricks.Source> avail, int most) {
        final Player p = t.host.getController();
        if (p == null || !p.equals(me) || inverted) {
            return most;
        }
        final List<CombatTricks.Use> spells = new ArrayList<>();
        for (Card c : p.getCardsIn(ZoneType.Hand)) {
            if (c.isLand()) {
                continue;
            }
            final int[] cost;
            final CombatTricks.Use use;
            try {
                final forge.game.spellability.SpellAbility first = c.getFirstSpellAbility();
                cost = first == null ? CombatTricks.costOf(c.getManaCost()) : CombatTricks.dueCost(first, p);
                use = first == null ? new CombatTricks.Use(null, c.getManaCost(), 1) : new CombatTricks.Use(first, null, 1);
            } catch (RuntimeException e) {
                Failures.fail("CombatSolver.spareCount", e);
                continue;
            }
            if (cost != null && CombatTricks.paySet(List.of(use), avail, null) != null) {
                spells.add(use);
            }
        }
        int spare = 0;
        for (int c = 1; c <= most; c++) {
            boolean ok = true;
            for (CombatTricks.Use sp : spells) {
                final List<CombatTricks.Use> both = new ArrayList<>(List.of(sp));
                both.addAll(t.uses(c));
                if (CombatTricks.paySet(both, avail, null) == null) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                break;
            }
            spare = c;
        }
        return spare;
    }

    /** The band of {@code a} against {@code bl} with {@code x} pumped by {@code p}/{@code t} (taken off again). */
    private Band bandWith(Combat combat, Card a, List<Card> bl, Card x, int p, int t) {
        final long ts = TRICK_TS.incrementAndGet();
        final boolean was = trickMode;
        x.addPTBoost(p, t, ts, 0L);
        trickMode = true;
        trickTouched.put(x.getId(), new int[]{p, t});
        try {
            return band(combat, a, bl);
        } finally {
            trickTouched.remove(x.getId());
            trickMode = was;
            x.removePTBoost(ts, 0L);
        }
    }

    /**
     * The combat an outcome leaves, without what was paid for it: deaths and life. Damage that kills nothing is left
     * out: it wears off at the end of the turn, so two outcomes differing only there leave the same game.
     */
    private String resultKey(CombatOverlay o) {
        final StringBuilder sb = new StringBuilder();
        // *** A DEATH IS NAMED BY WHAT DIED, NOT WHICH CARD. *** Two vanilla creatures of one player with the same power,
        // toughness and keywords are the same loss: protecting one of two such blockers only moves the attacker's
        // damage to the other, and a trick that does that has thrown a card away for nothing, so its result must be
        // the empty set's (which this collapse keeps, as the cheapest).
        o.gone.stream().map(id -> deathName(id)).sorted().forEach(n -> sb.append(n).append(','));
        sb.append('|');
        o.counters.entrySet().stream().sorted(Map.Entry.comparingByKey())
                .forEach(e -> sb.append(e.getKey()).append('+').append(e.getValue()).append(','));
        sb.append('|');
        if (!o.loyaltyLoss.isEmpty()) {
            // a planeswalker's lost loyalty lasts, unlike marked damage: two outcomes differing there are two games
            o.loyaltyLoss.entrySet().stream().sorted(Map.Entry.comparingByKey())
                    .forEach(e -> sb.append(e.getKey()).append('-').append(e.getValue()).append(','));
            sb.append('|');
        }
        o.life.entrySet().stream().sorted(java.util.Comparator.comparingInt(e -> e.getKey().getId()))
                .forEach(e -> sb.append(e.getKey().getId()).append(':').append(e.getValue()).append(','));
        return sb.toString();
    }

    /** A dead card in {@link #resultKey}: a vanilla creature with no counters or attachments by its controller and
     *  combat stats; anything else by its id. */
    private String deathName(int id) {
        final Card c = me.getGame().findById(id);
        if (c == null || !PreCombat.plainCreature(c) || c.hasCounters() || c.hasCardAttachments()) {
            return String.valueOf(id);
        }
        final StringBuilder k = new StringBuilder("v").append(c.getController().getId()).append(':')
                .append(c.getNetPower()).append('/').append(c.getNetToughness());
        for (forge.game.keyword.KeywordInterface kw : c.getKeywords()) {
            k.append(':').append(kw.getOriginal());
        }
        return k.toString();
    }

    /**
     * {@code sets} (the empty set first) collapsed by the combat each leaves with the other side doing nothing, keeping
     * per result the set spending fewest cards, then least mana; the empty set's result is {@code base}'s.
     */
    /**
     * {@link #cheapestByResult}, its kept results' keys put in {@code keysOut} when given (a read's world reads them),
     * and each kept set's leaf against the other side's nothing put in {@code leavesOut}: the grid's row-0 or column-0
     * cell for that set, handed on rather than built again. The leaves wait for leafIndex to compose their divisions
     * (gridLeaf), so a set collapsed into a cheaper one never has them composed.
     */
    private List<CombatTricks.Sel> cheapestByResult(Combat combat, List<Card[]> plan, List<CombatTricks.Sel> sets,
                                                    CombatTricks.Sel none, boolean ours, CombatOverlay base,
                                                    Set<String> keysOut, Map<CombatTricks.Sel, CombatOverlay> leavesOut) {
        final Map<String, CombatTricks.Sel> best = new java.util.LinkedHashMap<>();
        final Map<String, CombatOverlay> bestLeaf = new HashMap<>();
        best.put(resultKey(base), sets.get(0));
        for (int i = 1; i < sets.size(); i++) {
            final CombatTricks.Sel s = sets.get(i);
            final CombatOverlay l = ours ? gridLeaf(combat, plan, s, none) : gridLeaf(combat, plan, none, s);
            final String k = resultKey(l);
            final CombatTricks.Sel b = best.get(k);
            if (b == null || s.cardsSpent() < b.cardsSpent()
                    || (s.cardsSpent() == b.cardsSpent() && s.manaSpent() < b.manaSpent())) {
                best.put(k, s);
                bestLeaf.put(k, l);
            }
        }
        final List<CombatTricks.Sel> out = new ArrayList<>(best.values());
        out.remove(sets.get(0));
        out.add(0, sets.get(0));
        if (keysOut != null) {
            keysOut.addAll(best.keySet());
        }
        if (leavesOut != null) {
            for (Map.Entry<String, CombatTricks.Sel> e : best.entrySet()) {
                final CombatOverlay l = bestLeaf.get(e.getKey());
                if (l != null) {
                    leavesOut.put(e.getValue(), l);
                }
            }
        }
        return out;
    }

    /** The cell of {@code si} against {@code sj}: a leaf cheapestByResult already built when one side is the empty row. */
    private CombatOverlay cellLeaf(Combat combat, List<Card[]> plan, CombatTricks.Sel si, CombatTricks.Sel sj,
                                   Map<CombatTricks.Sel, CombatOverlay> oursLeaf, Map<CombatTricks.Sel, CombatOverlay> theirsLeaf) {
        if (si.tpls.isEmpty() && theirsLeaf.containsKey(sj)) {
            return theirsLeaf.get(sj);
        }
        if (sj.tpls.isEmpty() && oursLeaf.containsKey(si)) {
            return oursLeaf.get(si);
        }
        return gridLeaf(combat, plan, si, sj);
    }

    /**
     * Cards put out of play for good (CombatTricks.EXILE): gone from the battlefield into no graveyard -- exile holds
     * the exiled ones, the library the ones put on top of it -- and the auras on them go to the graveyard.
     */
    private static void outOfPlay(CombatOverlay o, Map<Card, Integer> exiled) {
        for (Map.Entry<Card, Integer> e : exiled.entrySet()) {
            final Card c = e.getKey();
            o.exiledFromPlay.add(c.getId());
            if (e.getValue() == 0) {
                o.exileExtra.computeIfAbsent(c.getOwner(), q -> new ArrayList<>()).add(c);
            } else {
                o.libraryAdds.computeIfAbsent(c.getOwner(), q -> new ArrayList<>()).add(c);   // on top of its library
            }
            try {
                for (Card a : c.getAttachedCards()) {
                    if (a != null && a.isAura()) {
                        o.kill(a);
                    }
                }
            } catch (RuntimeException ignored) {
                Failures.fail("CombatSolver.outOfPlay", ignored);
                // no attachments readable: none moved
            }
        }
    }

    /**
     * One leaf of the trick game: the combat on {@code plan} with {@code ours} and {@code theirs} played. Pumps (and a
     * damage spell, as lost toughness) are put on the live cards for the band predictions and taken off again; a
     * creature destroyed, or dealt lethal damage, is out of combat; a fog deals no damage at all.
     */
    /** The cards {@code spell}'s damage to {@code caster}'s opponent returns from its graveyard (Chandra's Phoenix). */
    private static void graveReturns(CombatOverlay o, Player caster, Card spell) {
        for (Card c : CombatTricks.graveReturns(caster, spell)) {
            o.graveToHand(c);
        }
    }

    /**
     * Lay {@link #step} on this leaf's combatants (registered in {@code applied}, taken off with its pumps): first and
     * double strike stripped from each, so the predictors see one simultaneous step, and the damage of each that deals
     * none in this step taken to nothing. Each is keyed as a step's ({@link #trickKw}), so its bands are its own. False
     * when the model cannot express the step: a creature that keeps first strike, or whose combat damage is not its
     * power.
     */
    /**
     * Does {@code c} deal combat damage in this leaf's {@link #step}: in the first-strike step if it strikes first or
     * twice; in the regular step if it strikes twice or did not strike first. Read before the step strips first strike,
     * so a redirect sized on it (the redirects of {@link #leaf}) and {@link #stepDamage} judge the same creatures.
     */
    private boolean dealsInStep(Card c) {
        return step.first() ? c.hasFirstStrike() || c.hasDoubleStrike()
                : c.hasDoubleStrike() || !step.dealtFirst().contains(c.getId());
    }

    private boolean stepDamage(Combat combat, List<Card[]> plan2, List<Object[]> applied) {
        final List<Card> parts = new ArrayList<>();
        for (Card a : attackersNow(combat)) {
            if (!trickRemoved.contains(a.getId())) {
                parts.add(a);
            }
        }
        for (Card[] pr : plan2) {
            if (!parts.contains(pr[1])) {
                parts.add(pr[1]);
            }
        }
        final String tag = step.first() ? "|S1" : "|S2";
        boolean ok = true;
        for (Card c : parts) {
            final boolean deals = dealsInStep(c);
            if (c.hasFirstStrike() || c.hasDoubleStrike()) {
                final long ts = STEP_TS.incrementAndGet();
                c.addChangedCardKeywords(List.of(), List.of("First Strike", "Double Strike"), false, ts, null, false);
                c.updateKeywordsCache();
                applied.add(new Object[]{c, ts, Boolean.TRUE});
                if (c.hasFirstStrike() || c.hasDoubleStrike()) {
                    ok = false;
                    SolverStats.FS_FAIL.merge("keeps first strike: " + c.getName(), 1L, Long::sum);
                }
            }
            // an attack pump the predictors add on top of the card's power (attackPump) is zeroed with it
            final Pump ap = attackersNow(combat).contains(c) ? attackPump(combat, c) : NO_PUMP;
            final int pump = ap.p() + ap.counters();
            if (!deals && c.getNetCombatDamage() + pump > 0) {
                final int p = c.getNetPower() + pump;
                final long ts = TRICK_TS.incrementAndGet();
                c.addPTBoost(-p, 0, ts, 0L);
                applied.add(new Object[]{c, ts});
                trickTouched.computeIfAbsent(c.getId(), k -> new int[2])[0] -= p;
                if (c.getNetCombatDamage() > 0) {
                    ok = false;
                    SolverStats.FS_FAIL.merge("damage not its power: " + c.getName(), 1L, Long::sum);
                }
            }
            trickTouched.putIfAbsent(c.getId(), new int[2]);
            trickKw.merge(c.getId(), tag, String::concat);
        }
        return ok;
    }

    static final java.util.concurrent.atomic.AtomicLong ARCS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** ARCBOND'S ARC, AFTER COMBAT DAMAGE (CombatTricks.ARC). *** The bonded creature is dealt its
     * combat damage (a blocker: what its attacker assigned it, dead or not; an attacker: what its blockers dealt it; a
     * redirect at it with that damage); then it deals that much to each other creature still on the battlefield and to
     * each player, as damage from it: prevention and protection read against it, deathtouch kills, lifelink gains for its
     * controller. Arcbond is never offered where a creature strikes first, so this leaf's damage is one damage event.
     * Called inside the leaf, with its pumps still on the cards.
     */
    private void arcs(Combat combat, List<Card[]> plan2, CombatOverlay o, List<CombatTricks.Sel> sets,
                      List<Object[]> redirects) {
        for (CombatTricks.Sel s : sets) {
            for (CombatTricks.Tpl t : s.tpls) {
                if (t.kind != CombatTricks.ARC || t.target == null || trickRemoved.contains(t.target.getId())) {
                    continue;
                }
                final Card x = t.target;
                int n = dealtInCombat(combat, plan2, x);
                for (Object[] r : redirects) {
                    if (r[0] == x) {
                        n += (Integer) r[2];                  // redirected with the combat damage, as the leaf deals it
                    }
                }
                if (n <= 0) {
                    continue;
                }
                ARCS.incrementAndGet();
                int dealt = 0;
                for (Player pl : me.getGame().getPlayers()) {
                    final int d = ComputerUtilCombat.predictDamageTo(pl, n, x, false);
                    if (d > 0) {
                        o.life.put(pl, o.life.getOrDefault(pl, pl.getLife()) - d);
                        dealt += d;
                    }
                }
                final List<Card> killed = new ArrayList<>();
                for (Player pl : me.getGame().getPlayers()) {
                    for (Card c : pl.getCreaturesInPlay()) {
                        final int id = c.getId();
                        if (c == x || o.gone.contains(id) || o.bounced.contains(id) || o.exiledFromPlay.contains(id)
                                || trickBlinked.contains(c)) {
                            continue;
                        }
                        final int d = ComputerUtilCombat.predictDamageTo(c, n, x, false);
                        if (d <= 0) {
                            continue;
                        }
                        dealt += d;
                        final int marked = o.damage.getOrDefault(id, c.getDamage()) + d;
                        if (!c.hasKeyword(Keyword.INDESTRUCTIBLE)
                                && (marked >= c.getNetToughness() || x.hasKeyword(Keyword.DEATHTOUCH))) {
                            killed.add(c);
                        } else {
                            o.damage.put(id, marked);
                        }
                    }
                }
                if (x.hasKeyword(Keyword.LIFELINK) && x.getController() != null && dealt > 0) {
                    final Player xc = x.getController();
                    o.life.put(xc, o.life.getOrDefault(xc, xc.getLife()) + dealt);
                }
                for (Card c : killed) {
                    o.kill(c);
                }
                applyRegeneration(o, killed, combat);
            }
        }
    }

    /** The combat damage {@code x} is dealt in this leaf's combat ({@code plan2}: the blocks left after the tricks). */
    private int dealtInCombat(Combat combat, List<Card[]> plan2, Card x) {
        if (attackersNow(combat).contains(x)) {
            final List<Card> bl = new ArrayList<>();
            for (Card[] pr : plan2) {
                if (pr[0] == x) {
                    bl.add(pr[1]);
                }
            }
            return bl.isEmpty() ? 0 : band(combat, x, bl).toA();
        }
        Card a = null;
        for (Card[] pr : plan2) {
            if (pr[1] == x) {
                a = pr[0];
            }
        }
        if (a == null || trickRemoved.contains(a.getId())) {
            return 0;
        }
        final List<Card> bl = new ArrayList<>();
        for (Card[] pr : plan2) {
            if (pr[0] == a) {
                bl.add(pr[1]);
            }
        }
        return band(combat, a, bl).dealtTo().getOrDefault(x.getId(), 0);
    }

    /**
     * A leaf, and its damage divisions: each is the WHOLE leaf again under that division (its trick's payment, blinks
     * and grants are laid on after the combat is composed, so a division composed alone would be the board without them).
     */
    private CombatOverlay leaf(Combat combat, List<Card[]> plan, CombatTricks.Sel oursCast, CombatTricks.Sel theirsCast) {
        if (division != null || step != null || noLeafCarry) {
            return leaf0(combat, plan, oursCast, theirsCast);
        }
        final boolean wasIn = inLeaf;
        final Divisions wasDs = leafDivisions;
        inLeaf = true;
        leafDivisions = null;
        try {
            final CombatOverlay o = leaf0(combat, plan, oursCast, theirsCast);
            final Divisions ds = leafDivisions;
            if (ds != null) {
                if (deferLeafDivisions) {
                    o.pendingDivisions = () -> composeLeafDivisions(combat, plan, oursCast, theirsCast, o, ds);
                } else {
                    composeLeafDivisions(combat, plan, oursCast, theirsCast, o, ds);
                }
            }
            return o;
        } finally {
            inLeaf = wasIn;
            leafDivisions = wasDs;
        }
    }

    private void composeLeafDivisions(Combat combat, List<Card[]> plan, CombatTricks.Sel oursCast, CombatTricks.Sel theirsCast,
                                      CombatOverlay o, Divisions ds) {
        final List<CombatOverlay> alts = new ArrayList<>();
        for (Map<Integer, Integer> d : ds.alts()) {
            division = d;
            try {
                alts.add(leaf0(combat, plan, oursCast, theirsCast));
            } finally {
                division = null;
            }
        }
        hangDivisions(combat, o, alts, ds);
    }

    /**
     * *** A GRID LEAF'S DIVISIONS ARE COMPOSED ONLY IF THE LEAF IS KEPT. *** The trick game's grid builds a leaf and
     * deduplicates it at once ({@link #leafIndex}); a duplicate is dropped unvalued. Set around those calls, the leaf
     * hangs its divisions' composition on itself and leafIndex runs it for a new leaf -- in the same frame, so under the
     * same combat and trick state the leaf was built in.
     */
    private boolean deferLeafDivisions;

    private CombatOverlay gridLeaf(Combat combat, List<Card[]> plan, CombatTricks.Sel ours, CombatTricks.Sel theirs) {
        final boolean was = deferLeafDivisions;
        deferLeafDivisions = true;
        try {
            return leaf(combat, plan, ours, theirs);
        } finally {
            deferLeafDivisions = was;
        }
    }

    private CombatOverlay leaf0(Combat combat, List<Card[]> plan, CombatTricks.Sel oursCast, CombatTricks.Sel theirsCast) {
        // under CombatTricks.STACKWISE the set cast second resolves first -- their answer to our set, or on a hold line
        // (respondOrder) our answer to theirs -- and the other set's effects on what it removed fizzle. What each set
        // costs (sacrifices, taps, cards spent) reads the set as cast: paid whatever resolves
        final CombatTricks.Sel ours = !respondOrder
                ? CombatTricks.fizzleAgainst(oursCast, theirsCast, CombatTricks.FIZZLED) : oursCast;
        final CombatTricks.Sel theirs = respondOrder
                ? CombatTricks.fizzleAgainst(theirsCast, oursCast, CombatTricks.THEIRS_FIZZLED) : theirsCast;
        boolean countered = false;
        for (CombatTricks.Tpl t : ours.tpls) {
            countered |= t.kind == CombatTricks.COUNTER;
        }
        // their action on the stack resolves after our response, unless we countered it
        // or our set made its target illegal for it (Vines of Vastwood, hexproof, protection): it fizzles
        final CombatTricks.Tpl cm = committed != null && !countered
                && !(CombatTricks.shieldedFrom(ours, committed)) ? committed : null;
        boolean fog = cm != null && cm.kind == CombatTricks.FOG;
        final Set<Card> destroyed = new java.util.LinkedHashSet<>();
        // *** OUT OF PLAY FOR GOOD (CombatTricks.EXILE): exiled, or put into its owner's library. *** Not a death: no
        // regeneration, indestructible does not help, and the card goes to no graveyard. Value: the destination.
        final Map<Card, Integer> exiled = new java.util.LinkedHashMap<>();
        if (cm != null && cm.kind == CombatTricks.DESTROY) {
            destroyed.add(cm.target);
        }
        if (cm != null && cm.kind == CombatTricks.EXILE) {
            exiled.put(cm.target, cm.p);
        }
        final Map<Card, int[]> boost = new HashMap<>();
        for (CombatTricks.Sel s : List.of(oursCast, theirsCast)) {
            for (CombatTricks.Tpl t : s.tpls) {
                if (t.sacsHost && !CombatTricks.fetchesLand(t)) {
                    // sacrificed to pay for its ability (a cost: paid as cast); a land fetched by its sacrifice takes its
                    // place, so a fetch's host stays, tapped by its cost as the land it fetched enters
                    destroyed.add(t.host);
                }
            }
            destroyed.addAll(CombatTricks.sacrificed(s));      // fed to its sacrifice outlets
        }
        for (CombatTricks.Sel s : List.of(ours, theirs)) {
            for (CombatTricks.Tpl t : s.tpls) {
                fog |= t.kind == CombatTricks.FOG;
                if (t.kind == CombatTricks.DESTROY || t.kind == CombatTricks.EDICT) {
                    destroyed.add(t.target);                   // an edict's creature is sacrificed: dies, unregenerated
                }
                if (t.kind == CombatTricks.FIGHT && t.source != null) {
                    // a fight FightSearch says eats or trades: its victim dies, and in a trade its fighter too
                    final FightSearch.Shape fs = FightSearch.shape(t.mode != null ? t.mode : CombatTricks.targetingLink(t.sa));
                    destroyed.add(t.target);
                    if (fs != null && FightSearch.outcome(me.getGame(), t.source, t.target, fs) == FightSearch.TRADE) {
                        destroyed.add(t.source);
                    }
                }
                if (t.kind == CombatTricks.EXILE) {
                    exiled.put(t.target, t.p);
                }
            }
            for (Map.Entry<Card, int[]> e : CombatTricks.boosts(s).entrySet()) {
                final int[] x = boost.computeIfAbsent(e.getKey(), k -> new int[2]);
                x[0] += e.getValue()[0];
                x[1] += e.getValue()[1];
            }
        }
        // a switch (Twisted Image) applies to the creature's final values, its pumps from both sets on:
        // the switched creature's change is (its toughness then - its power now, its power then - its toughness now)
        for (CombatTricks.Sel s : List.of(ours, theirs)) {
            for (CombatTricks.Tpl t : s.tpls) {
                if (t.kind == CombatTricks.SWITCH && t.target != null) {
                    final int[] x = boost.getOrDefault(t.target, new int[2]);
                    final int pNow = t.target.getNetPower();
                    final int tNow = t.target.getNetToughness();
                    boost.put(t.target, new int[]{(tNow + x[1]) - pNow, (pNow + x[0]) - tNow});
                }
            }
        }
        // the regular step after a first-strike step the search played: the earlier sets' pumps stay on, and the damage
        // that step marked is laid as lost toughness (never to 0: an indestructible creature keeps its last point)
        final Map<Card, List<String>> carriedKw = new HashMap<>();
        if (step != null && !step.first()) {
            if (step.carryBoost() != null) {
                for (Map.Entry<Card, int[]> e : step.carryBoost().entrySet()) {
                    final int[] x = boost.computeIfAbsent(e.getKey(), k -> new int[2]);
                    x[0] += e.getValue()[0];
                    x[1] += e.getValue()[1];
                }
            }
            if (step.marked() != null) {
                for (Map.Entry<Integer, Integer> e : step.marked().entrySet()) {
                    final Card c = me.getGame().findById(e.getKey());
                    if (c == null) {
                        continue;
                    }
                    final int[] x = boost.computeIfAbsent(c, k -> new int[2]);
                    final int room = Math.max(0, c.getNetToughness() + x[1] - c.getDamage() - 1);
                    x[1] -= Math.min(e.getValue(), room);
                }
            }
            if (step.carryKw() != null) {
                carriedKw.putAll(step.carryKw());
            }
        }
        CombatOverlay o;
        if (fog) {
            o = newOutcome();
            o.attacked = me.equals(combat.getAttackingPlayer()) && !attackersNow(combat).isEmpty();
            for (Card a : attackersNow(combat)) {
                if (!a.hasKeyword(Keyword.VIGILANCE)) {
                    o.tapped.put(a.getId(), true);
                }
            }
            destroyed.removeAll(exiled.keySet());
            for (Card c : destroyed) {
                o.kill(c);
            }
            outOfPlay(o, exiled);
        } else {
            final List<Object[]> applied = new ArrayList<>();
            trickMode = true;
            trickRemoved.clear();
            trickBlocked.clear();
            try {
                trickTouched.clear();
                trickKw.clear();
                final Set<Player> sh = new HashSet<>(CombatTricks.shielded(ours));
                sh.addAll(CombatTricks.shielded(theirs));
                trickShielded = sh;
                for (Map.Entry<Card, int[]> e : boost.entrySet()) {
                    final long ts = TRICK_TS.incrementAndGet();
                    e.getKey().addPTBoost(e.getValue()[0], e.getValue()[1], ts, 0L);
                    applied.add(new Object[]{e.getKey(), ts});
                    trickTouched.put(e.getKey().getId(), e.getValue().clone());
                }
                final Map<Card, List<String>> grant = new HashMap<>();
                for (CombatTricks.Sel s : List.of(ours, theirs)) {
                    for (Map.Entry<Card, List<String>> e : CombatTricks.grants(s).entrySet()) {
                        grant.computeIfAbsent(e.getKey(), k -> new ArrayList<>()).addAll(e.getValue());
                    }
                }
                for (Map.Entry<Card, List<String>> e : carriedKw.entrySet()) {
                    grant.computeIfAbsent(e.getKey(), k -> new ArrayList<>()).addAll(e.getValue());
                }
                for (Map.Entry<Card, List<String>> e : grant.entrySet()) {
                    grantKw(e.getKey(), e.getValue(), applied);
                }
                if (step != null && !step.first() && step.carryKwLost() != null) {
                    for (Map.Entry<Card, List<String>> e : step.carryKwLost().entrySet()) {
                        final long ts = TRICK_TS.incrementAndGet();
                        e.getKey().addChangedCardKeywords(List.of(), e.getValue(), false, ts, null, false);
                        e.getKey().updateKeywordsCache();
                        applied.add(new Object[]{e.getKey(), ts, Boolean.TRUE});
                    }
                }
                for (Card c : boost.keySet()) {
                    if (c.getNetToughness() - c.getDamage() <= 0 && !c.hasKeyword(Keyword.INDESTRUCTIBLE)) {
                        destroyed.add(c);                      // the damage spell killed it before combat damage
                    }
                }
                // their committed pump or damage lands after ours: our damage was judged without it, their damage
                // is judged with our pump on
                if (cm != null && (cm.kind == CombatTricks.PUMP || cm.kind == CombatTricks.DAMAGE)
                        && !destroyed.contains(cm.target)) {
                    final int cp = cm.kind == CombatTricks.PUMP ? cm.p : 0;
                    final int ct = cm.kind == CombatTricks.PUMP ? cm.t : -cm.t;
                    final long ts = TRICK_TS.incrementAndGet();
                    cm.target.addPTBoost(cp, ct, ts, 0L);
                    applied.add(new Object[]{cm.target, ts});
                    final int[] prev = trickTouched.getOrDefault(cm.target.getId(), new int[2]);
                    trickTouched.put(cm.target.getId(), new int[]{prev[0] + cp, prev[1] + ct});
                    if (!cm.kws.isEmpty()) {
                        grantKw(cm.target, cm.kws, applied);
                    }
                    if (cm.target.getNetToughness() - cm.target.getDamage() <= 0
                            && !cm.target.hasKeyword(Keyword.INDESTRUCTIBLE)) {
                        destroyed.add(cm.target);
                    }
                }
                // *** REGENERATION AGAINST OUR SPELLS. *** Each of our destroy or lethal damage spells on one of their
                // creatures is one destruction; the shields already up, then the regenerations their mana still pays
                // for (after their answers in this leaf), absorb them in turn. A creature that regenerates is tapped and
                // out of combat; one destroyed more times than they can pay for is dead. Their regeneration on the
                // stack is no shield yet: our response resolves first.
                final Set<Card> regenerated = new HashSet<>();
                // *** A REGENERATION TRICK IS A SHIELD BY STACK ORDER. *** (CombatTricks.catalogue, REGEN: Vampire
                // Warlord's sacrifice.) Their response resolves before our set, so their shield absorbs our removal and
                // ours does not absorb theirs; our set resolves before their committed item, so ours absorbs that; either
                // side's shield left over absorbs this combat's lethal damage (after the outcome, below).
                final Map<Card, Integer> trickShields = new HashMap<>();
                for (CombatTricks.Sel s : List.of(ours, theirs)) {
                    for (CombatTricks.Tpl t : s.tpls) {
                        if (t.kind == CombatTricks.REGEN && t.target != null) {
                            trickShields.merge(t.target, 1, Integer::sum);
                        }
                    }
                }
                final Map<Card, Integer> hits = new HashMap<>();
                for (CombatTricks.Tpl t : ours.tpls) {
                    if ((t.kind == CombatTricks.DESTROY || t.kind == CombatTricks.DAMAGE) && t.target != null) {
                        hits.merge(t.target, 1, Integer::sum);
                    }
                }
                if (!hits.isEmpty()) {
                    final Player foe = oppOf(combat);
                    final Set<Integer> tappedByAttack = new HashSet<>();
                    for (Card a : attackersNow(combat)) {
                        if (!a.hasKeyword(Keyword.VIGILANCE)) {
                            tappedByAttack.add(a.getId());
                        }
                    }
                    final List<CombatTricks.Source> freeMana = new ArrayList<>();
                    final List<CombatTricks.Use> regenUses = new ArrayList<>();
                    if (foe != null) {
                        for (CombatTricks.Source src : sourcesOf(foe, tappedByAttack)) {
                            if (!src.tapOnly() && !theirs.paidBy.contains(src.card())) {
                                freeMana.add(src);
                            }
                        }
                    }
                    for (Card c : new ArrayList<>(destroyed)) {
                        final Integer k = hits.get(c);
                        if (k == null || me.equals(c.getController())) {
                            continue;
                        }
                        final int ts = trickShields.getOrDefault(c, 0);
                        final int shields = c.getShieldCount() + ts;
                        final boolean can = regenMemo.computeIfAbsent(c.getId(),
                                id -> forge.ai.ComputerUtil.canRegenerate(c.getController(), c));
                        final int need = Math.max(0, k - shields);
                        final List<Card> paid = need == 0 ? List.of() : can ? payShields(c, need, regenUses, freeMana) : null;
                        if (paid != null) {
                            trickShields.put(c, Math.max(0, ts - Math.max(0, k - c.getShieldCount())));
                            destroyed.remove(c);
                            regenerated.add(c);
                            for (Card p : paid) {
                                trickRegenTapped.add(p.getId());
                            }
                        }
                    }
                }
                // *** OUR REGENERATION AGAINST THEIR BOARD. *** Their board removal reaches our creatures;
                // since ours regenerate live (ExternalController's regeneration rule), each of their destroy or lethal damage actions on
                // one of ours is absorbed as theirs are above, from our mana this leaf leaves unspent
                final Map<Card, Integer> theirHits = new HashMap<>();
                {   // a block of its own: theirHits is local to it
                    for (CombatTricks.Tpl t : theirs.tpls) {
                        if ((t.kind == CombatTricks.DESTROY || t.kind == CombatTricks.DAMAGE) && t.target != null
                                && me.equals(t.target.getController())) {
                            theirHits.merge(t.target, 1, Integer::sum);
                        }
                    }
                }
                if (!theirHits.isEmpty()) {
                    final Set<Integer> tappedByAttack = new HashSet<>();
                    for (Card a : attackersNow(combat)) {
                        if (!a.hasKeyword(Keyword.VIGILANCE)) {
                            tappedByAttack.add(a.getId());
                        }
                    }
                    final List<CombatTricks.Source> freeMana = new ArrayList<>();
                    final List<CombatTricks.Use> regenUses = new ArrayList<>();
                    for (CombatTricks.Source src : sourcesOf(me, tappedByAttack)) {
                        if (!src.tapOnly() && !ours.paidBy.contains(src.card())
                                && !trickRegenTapped.contains(src.card().getId())) {
                            freeMana.add(src);
                        }
                    }
                    for (Card c : new ArrayList<>(destroyed)) {
                        final Integer k = theirHits.get(c);
                        if (k == null) {
                            continue;
                        }
                        final int shields = c.getShieldCount();
                        final boolean can = regenMemo.computeIfAbsent(c.getId(),
                                id -> forge.ai.ComputerUtil.canRegenerate(c.getController(), c));
                        final int need = Math.max(0, k - shields);
                        final List<Card> paid = need == 0 ? List.of() : can ? payShields(c, need, regenUses, freeMana) : null;
                        if (paid != null) {
                            destroyed.remove(c);
                            regenerated.add(c);
                            for (Card p : paid) {
                                trickRegenTapped.add(p.getId());
                            }
                        }
                    }
                }
                // their committed destroy or lethal damage on one of ours, absorbed by our regeneration trick
                if (cm != null && (cm.kind == CombatTricks.DESTROY || cm.kind == CombatTricks.DAMAGE)
                        && cm.target != null && me.equals(cm.target.getController()) && destroyed.contains(cm.target)
                        && trickShields.getOrDefault(cm.target, 0) > 0) {
                    trickShields.merge(cm.target, -1, Integer::sum);
                    destroyed.remove(cm.target);
                    regenerated.add(cm.target);
                }
                // a blink is out of reach of destroy and damage: it left before they resolved
                final Set<Card> blinked = new HashSet<>();
                final Set<Card> blinkedTapped = new HashSet<>();
                for (CombatTricks.Sel s : List.of(ours, theirs)) {
                    for (CombatTricks.Tpl t : s.tpls) {
                        if (t.kind == CombatTricks.BLINK && t.target != null) {
                            blinked.add(t.target);
                            if (CombatTricks.blinkReturnsTapped(t.sa)) {
                                blinkedTapped.add(t.target);
                            }
                        }
                    }
                }
                destroyed.removeAll(blinked);
                regenerated.removeAll(blinked);
                exiled.keySet().removeAll(blinked);
                // *** A BOUNCE AFTER BLOCKS LEAVES COMBAT BEFORE DAMAGE (CombatTricks.BOUNCE, a hidden trick read). *** Out of
                // reach of the damage and destroys that follow, and back in its owner's hand (the bounce below). A
                // pre-combat bounce's target is in no block plan, so taking it out of combat here changes nothing for it.
                final Set<Card> bouncedNow = new HashSet<>();
                for (CombatTricks.Sel s : List.of(ours, theirs)) {
                    for (CombatTricks.Tpl t : s.tpls) {
                        if (t.kind == CombatTricks.BOUNCE && t.target != null && !blinked.contains(t.target)) {
                            bouncedNow.add(t.target);
                        }
                        if (t.kind == CombatTricks.RECALL) {
                            // every attacker still in this combat (CombatTricks.RECALL, a hidden trick read)
                            for (Card a : combat.getAttackers()) {
                                if (!blinked.contains(a)) {
                                    bouncedNow.add(a);
                                }
                            }
                        }
                    }
                }
                destroyed.removeAll(bouncedNow);
                regenerated.removeAll(bouncedNow);
                exiled.keySet().removeAll(bouncedNow);
                destroyed.removeAll(exiled.keySet());
                regenerated.removeAll(exiled.keySet());
                for (Card c : destroyed) {
                    trickRemoved.add(c.getId());
                }
                for (Card c : exiled.keySet()) {
                    trickRemoved.add(c.getId());
                }
                for (Card c : regenerated) {
                    trickRemoved.add(c.getId());                // out of combat, alive
                }
                for (Card c : blinked) {
                    trickRemoved.add(c.getId());                // out of combat, alive, back untapped at the end step
                }
                for (Card c : bouncedNow) {
                    trickRemoved.add(c.getId());                // out of combat, to its owner's hand
                }
                if (step != null && step.out() != null) {
                    trickRemoved.addAll(step.out());           // out of play since the first-strike step
                }
                trickBlinked.clear();
                trickBlinked.addAll(blinked);
                trickBlinkedTapped.clear();
                trickBlinkedTapped.addAll(blinkedTapped);
                final List<Card[]> plan2 = new ArrayList<>();
                for (Card[] pr : plan) {
                    if (!trickRemoved.contains(pr[0].getId()) && !trickRemoved.contains(pr[1].getId())) {
                        plan2.add(pr);
                    }
                }
                for (Card[] pr : plan) {
                    if (!trickRemoved.contains(pr[0].getId())) {
                        boolean left = false;
                        for (Card[] q : plan2) {
                            left |= q[0].equals(pr[0]);
                        }
                        if (!left) {
                            trickBlocked.add(pr[0].getId());
                        }
                    }
                }
                if (step != null) {
                    // live in the first-strike step, an attacker whose blockers that step killed is still blocked
                    for (Card a : attackersNow(combat)) {
                        if (!trickRemoved.contains(a.getId()) && combat.isBlocked(a) && combat.getBlockers(a).isEmpty()) {
                            trickBlocked.add(a.getId());
                        }
                    }
                }
                // *** A REDIRECT (CombatTricks.REDIRECT: Harm's Way). *** Its source deals up to N less to the caster's
                // side -- as N less power for this combat, the only side its damage reaches -- and that much goes to the
                // target WITH the combat damage, not before it: a source the redirect kills still deals the rest.
                // *** ONLY DAMAGE THE SOURCE DEALS IN THIS STEP. *** In the regular step after first strike, a source that
                // struck first deals nothing more, so a redirect cast after first-strike damage has nothing to move; sized
                // on its power it sent N to the target from damage already dealt (a Black Knight's, onto the defender).
                final List<Object[]> redirects = new ArrayList<>();
                for (CombatTricks.Sel s : List.of(ours, theirs)) {
                    for (CombatTricks.Tpl t : s.tpls) {
                        if (t.kind != CombatTricks.REDIRECT || t.source == null || destroyed.contains(t.source)
                                || trickRemoved.contains(t.source.getId()) || (step != null && !dealsInStep(t.source))) {
                            continue;
                        }
                        final int m = Math.min(t.t, Math.max(0, t.source.getNetPower()));
                        if (m <= 0) {
                            continue;
                        }
                        final long ts = TRICK_TS.incrementAndGet();
                        t.source.addPTBoost(-m, 0, ts, 0L);
                        applied.add(new Object[]{t.source, ts});
                        redirects.add(new Object[]{t.target, t.face, m});
                    }
                }
                if (step != null && !stepDamage(combat, plan2, applied)) {
                    stepFailed = true;
                }
                o = outcomeOf(combat, plan2);
                for (Object[] r : redirects) {
                    final int m = (Integer) r[2];
                    if (r[0] instanceof Card tc) {
                        if (o.gone.contains(tc.getId())) {
                            continue;
                        }
                        final int dmg = o.damage.getOrDefault(tc.getId(), tc.getDamage()) + m;
                        if (dmg >= tc.getNetToughness() && !tc.hasKeyword(Keyword.INDESTRUCTIBLE)) {
                            o.kill(tc);
                        } else {
                            o.damage.put(tc.getId(), dmg);
                        }
                    } else if (r[1] instanceof Player pl) {
                        o.life.put(pl, o.life.getOrDefault(pl, pl.getLife()) - m);
                    }
                }
                // a regeneration trick's shield left over: the creature fought, and lives through the damage tapped
                for (Map.Entry<Card, Integer> e : trickShields.entrySet()) {
                    final Card c = e.getKey();
                    if (e.getValue() > 0 && o.gone.contains(c.getId()) && !destroyed.contains(c)
                            && !exiled.containsKey(c) && !regenerated.contains(c)) {
                        o.revive(c);
                        o.tapped.put(c.getId(), true);
                        o.damage.remove(c.getId());
                    }
                }
                for (Card c : destroyed) {
                    o.kill(c);
                }
                outOfPlay(o, exiled);
                // a pre-combat set's taps and bounces (CombatTricks.preCombat; the trick game after blocks has none)
                for (CombatTricks.Sel s : List.of(ours, theirs)) {
                    for (CombatTricks.Tpl t : s.tpls) {
                        if (t.kind == CombatTricks.RECALL) {
                            for (Card a : combat.getAttackers()) {
                                if (bouncedNow.contains(a) && !o.gone.contains(a.getId())) {
                                    o.bounce(a);               // to its owner's hand, as the bounce below
                                }
                            }
                            continue;
                        }
                        if (t.target == null || o.gone.contains(t.target.getId())) {
                            continue;
                        }
                        if (t.kind == CombatTricks.TAP) {
                            o.tapped.put(t.target.getId(), true);
                        } else if (t.kind == CombatTricks.BOUNCE) {
                            o.bounce(t.target);
                        }
                        if (t.pins) {
                            o.pinned.add(t.target.getId());
                        }
                    }
                }
                for (Card c : trickBlinked) {
                    o.tapped.put(c.getId(), trickBlinkedTapped.contains(c));   // back untapped, or tapped as its return says
                }
                for (Card c : regenerated) {
                    o.tapped.put(c.getId(), true);
                }
                for (int id : trickRegenTapped) {
                    o.tapped.put(id, true);
                }
                // their regeneration from the stack: a shield once our response has resolved, for the combat damage
                if (cm != null && cm.kind == CombatTricks.REGEN && cm.target != null && !destroyed.contains(cm.target)
                        && !regenerated.contains(cm.target) && o.gone.contains(cm.target.getId())) {
                    o.revive(cm.target);
                    o.tapped.put(cm.target.getId(), true);
                    o.damage.remove(cm.target.getId());
                }
                arcs(combat, plan2, o, List.of(ours, theirs), redirects);
                // *** UNDYING AND PERSIST IN THE TRICK GAME. *** Its outcomes are never the engine's
                // (gated only outside trickMode), so a creature that dies here with undying (no +1/+1 counter) or
                // persist (no -1/-1 counter) -- printed, or granted by this leaf (Undying Evil: still on it here, before
                // the grants come off) -- returns as the rules return it, after every death of the leaf is in
                for (Card c : new ArrayList<>(o.goneCards())) {
                    if (!c.isCreature()) {
                        continue;
                    }
                    if (c.hasKeyword(Keyword.UNDYING) && c.getCounters(forge.game.card.CounterEnumType.P1P1)
                            + Math.max(0, o.counters.getOrDefault(c.getId(), 0)) == 0) {
                        o.returnAsNew(c, 1);
                        CombatTricks.UNDYING_RETURNED.incrementAndGet();
                    } else if (c.hasKeyword(Keyword.PERSIST)
                            && c.getCounters(forge.game.card.CounterEnumType.M1M1) == 0) {
                        o.returnAsNew(c, -1);
                        CombatTricks.UNDYING_RETURNED.incrementAndGet();
                    }
                }
            } finally {
                for (int i = applied.size() - 1; i >= 0; i--) {
                    final Object[] x = applied.get(i);
                    if (x.length == 3) {
                        ((Card) x[0]).removeChangedCardKeywords((Long) x[1], 0L, false);
                        ((Card) x[0]).updateKeywordsCache();
                    } else {
                        ((Card) x[0]).removePTBoost((Long) x[1], 0L);
                    }
                }
                trickMode = false;
                trickShielded = Set.of();
                trickRemoved.clear();
                trickBlocked.clear();
                trickTouched.clear();
                trickKw.clear();
                trickRegenTapped.clear();
            }
        }
        // *** WHAT A SET COSTS ITS CASTER IN LIFE. *** (the wide trick shapes, where such costs are catalogued.) The Phyrexian
        // pips its plans pay with life (ManaPlans.Commitment.lifeToPay: the planner chose life over the colour) and a life
        // payment in the cost itself (Thrull Parasite's 2), per activation: paid when cast, whatever the trick then does
        for (CombatTricks.Sel s : List.of(ours, theirs)) {
            for (int i = 0; i < s.tpls.size(); i++) {
                if (CombatTricks.sameCast(s, i)) {
                    continue;                            // a further target of a cast already counted
                }
                final CombatTricks.Tpl t = s.tpls.get(i);
                final Player caster = t.host.getController();
                int life = CombatTricks.lifeCost(t.sa) * s.counts.get(i) + taxLifeOfCast(s, i);
                final List<ManaPlans.Commitment> ps = s.plans.get(t);
                if (ps != null) {
                    for (ManaPlans.Commitment c : ps) {
                        life += c == null ? 0 : c.lifeToPay();
                    }
                }
                if (life > 0) {
                    o.life.put(caster, o.life.getOrDefault(caster, caster.getLife()) - life);
                    CombatTricks.LIFE_PAID.addAndGet(life);
                }
            }
        }
        // what a trick does to its creature's controller: Condemn's life (when it took the creature out), Chandra's
        // Outrage's 2 damage (CombatTricks.controllerLife)
        final List<CombatTricks.Tpl> outs = new ArrayList<>();
        if (cm != null) {
            outs.add(cm);
        }
        for (CombatTricks.Sel s : List.of(ours, theirs)) {
            outs.addAll(s.tpls);
        }
        for (CombatTricks.Tpl t : outs) {
            final Player caster = t.host.getController();
            if (t.kind == CombatTricks.SACVALUE) {
                // a creature dying here sacrificed itself: its lasting effect lands on the outcome (CombatTricks.sacValue)
                final CombatTricks.SacValue sv = CombatTricks.sacValue(t.sa);
                if (sv != null) {
                    if (sv.gain() > 0) {
                        o.life.put(caster, o.life.getOrDefault(caster, caster.getLife()) + sv.gain());
                    }
                    if (sv.oppLoss() > 0) {
                        for (Player op : caster.getOpponents()) {
                            o.life.put(op, o.life.getOrDefault(op, op.getLife()) - sv.oppLoss());
                        }
                    }
                    if (sv.tokens() > 0 && ctl != null) {
                        o.fieldAdds.computeIfAbsent(caster, k -> new ArrayList<>()).addAll(
                                TapEngine.tokens(ctl, me.getGame(), sv.script(), t.sa, caster, sv.tokens()));
                    }
                    CombatTricks.SAC_IN_COMBAT_VALUE.incrementAndGet();
                }
                continue;
            }
            if (t.kind == CombatTricks.FACE && t.face != null) {
                o.life.put(t.face, o.life.getOrDefault(t.face, t.face.getLife()) - t.t);   // a share at a player
                if (!t.face.equals(caster)) {
                    graveReturns(o, caster, t.host);
                }
                continue;
            }
            if (t.target == null || t.kind == CombatTricks.EDICT || (t.kind == CombatTricks.EXILE && !exiled.containsKey(t.target))) {
                continue;
            }
            final Player who = t.target.getController();
            final int d = CombatTricks.controllerLife(t.sa, t.target);
            if (d != 0) {
                o.life.put(who, o.life.getOrDefault(who, who.getLife()) + d);
            }
            if (!who.equals(caster) && t.fromHand && CombatTricks.controllerDamage(t.sa, t.target) > 0) {
                graveReturns(o, caster, t.host);
            }
        }
        // face damage in the set resolving first (their answer; ours on a hold line), lethal at that player's life
        // before the combat: the other set's gains come too late
        final CombatTricks.Sel first = respondOrder ? ours : theirs;
        final Player hit = respondOrder ? oppOf(combat) : me;
        int face = 0;
        for (CombatTricks.Tpl t : first.tpls) {
            if (t.kind == CombatTricks.FACE && hit != null && hit.equals(t.face)) {
                face += t.t;
            }
        }
        if (face > 0) {
            final int before = newOutcome().life.getOrDefault(hit, hit.getLife());
            if (before - face <= 0) {
                o.life.put(hit, Math.min(o.life.getOrDefault(hit, hit.getLife()), before - face));
            }
        }
        if (CombatTricks.untapsOurs(ours)) {
            for (Card a : attackersNow(combat)) {
                if (me.equals(a.getController()) && !o.gone.contains(a.getId())) {
                    o.tapped.put(a.getId(), false);        // the engine untapped them: home to block the crack-back
                }
            }
        }
        for (CombatTricks.Sel s : List.of(oursCast, theirsCast)) {
            for (Card c : s.paidBy) {
                o.tapped.put(c.getId(), true);
            }
            for (CombatTricks.Tpl t : s.tpls) {
                if (t.tapCard() != null && !o.gone.contains(t.tapCard().getId())) {
                    o.tapped.put(t.tapCard().getId(), true);   // tapped for its ability, or for the one granted it
                }
            }
        }
        for (CombatTricks.Sel s : List.of(ours, theirs)) {
            for (int i = 0; i < s.tpls.size(); i++) {
                final CombatTricks.Tpl t = s.tpls.get(i);
                if (t.kind == CombatTricks.PUMP && t.sa.getApi() == forge.game.ability.ApiType.PutCounter
                        && t.target != null && !o.gone.contains(t.target.getId())) {
                    o.counters.merge(t.target.getId(), t.p * s.counts.get(i), Integer::sum);
                }
                if (t.kind == CombatTricks.MASS || t.kind == CombatTricks.CAST) {
                    // a CAST's counters are a landfall's (landfallPayoff); a hand spell cast for its triggers keeps none
                    for (Map.Entry<Card, Integer> c : t.payoff.counters().entrySet()) {
                        if (!o.gone.contains(c.getKey().getId())) {
                            o.counters.merge(c.getKey().getId(), c.getValue() * s.counts.get(i), Integer::sum);
                        }
                    }
                }
            }
        }
        // spent cards by their controller (a pre-combat set on their turn is ours, the other side of their search), each
        // taken from the hand and added to the graveyard the outcome already shows -- an Aura cast instead enters the
        // battlefield attached to its target, where it is
        final Map<Player, List<Card>> spent = new LinkedHashMap<>();
        for (CombatTricks.Sel s : List.of(oursCast, theirsCast)) {
            for (CombatTricks.Tpl t : s.tpls) {
                final Player by = t.host.getController();
                if (t.fromHand && by != null && t.host.isAura() && t.target != null && !o.gone.contains(t.target.getId())) {
                    final List<Card> h = new ArrayList<>(o.hand.containsKey(by) ? o.hand.get(by) : by.getCardsIn(ZoneType.Hand));
                    h.remove(t.host);
                    o.hand.put(by, h);
                    final List<Card> f = o.fieldAdds.computeIfAbsent(by, k -> new ArrayList<>());
                    if (!f.contains(t.host)) {
                        f.add(t.host);
                    }
                    o.attachTo.put(t.host.getId(), t.target.getId());
                    continue;
                }
                if (t.fromHand && by != null) {
                    final List<Card> l = spent.computeIfAbsent(by, k -> new ArrayList<>());
                    if (!l.contains(t.host)) {
                        l.add(t.host);
                    }
                }
            }
        }
        for (Map.Entry<Player, List<Card>> e : spent.entrySet()) {
            final Player by = e.getKey();
            final List<Card> h = new ArrayList<>(o.hand.containsKey(by) ? o.hand.get(by) : by.getCardsIn(ZoneType.Hand));
            h.removeAll(e.getValue());
            // *** A HIDDEN TRICK READ IS CAST FROM A HAND WE CANNOT SEE. *** Its template is in no zone, so the
            // hand loses one card of its own; which one does not matter to a seat that reads that hand as a count.
            for (Card c : e.getValue()) {
                if (CardTemplates.isReadable(c) && !h.isEmpty()) {
                    h.remove(h.size() - 1);
                }
            }
            o.hand.put(by, h);
            final List<Card> g = new ArrayList<>(o.graveExtra.getOrDefault(by, List.of()));
            for (Card c : e.getValue()) {
                if (!g.contains(c)) {
                    g.add(c);
                }
            }
            o.graveExtra.put(by, g);
        }
        o.plan = plan.isEmpty() ? List.of() : new ArrayList<>(plan);
        SolverStats.TRICK_LEAVES.incrementAndGet();
        return o;
    }

    /**
     * After blocks: our planned actions on the live combat as it stands, or null when the plan is to do
     * nothing. Called by NetAgent.trickPick at each of our decisions in the declare-blockers step (and the first-strike
     * damage step, {@link #trickStep}), so a repeated pump is re-planned on the board its earlier activations left.
     */
    CombatTricks.Sel trickPlan(Combat combat) {
        return trickPlan(combat, null, null);
    }

    /**
     * {@link #trickPlan(Combat)} with the opponent's action {@code cm} ({@code sa}) on the stack: our response, which
     * resolves before it -- so our damage meets the toughness it has now, our pump is on before their damage lands, and
     * a counterspell cancels it. Null: let it resolve.
     */
    CombatTricks.Sel trickPlan(Combat combat, CombatTricks.Tpl cm, forge.game.spellability.SpellAbility sa) {
        stepHandoff = false;
        committed = cm;
        committedSa = sa;
        if (cm != null) {
            SolverStats.TRICK_RESPONSES.incrementAndGet();
        }
        CrackBack.canBlockMemoReset(me.getGame());
        declaringAttack = me.equals(combat.getAttackingPlayer());
        attackTaxUnpaid = false;                           // after blocks: every tax of this combat is paid
        blockTaxUnpaid = false;
        defendingPlayerCached = oppOf(combat);
        LureMemo.begin();
        try {
            final List<Card[]> plan = new ArrayList<>();
            for (Card a : combat.getAttackers()) {
                for (Card b : combat.getBlockers(a)) {
                    plan.add(new Card[]{a, b});
                }
            }
            if (me.getGame().getPhaseHandler().getPhase() == forge.game.phase.PhaseType.COMBAT_FIRST_STRIKE_DAMAGE) {
                return fsStepPlan(combat, plan);
            }
            final List<CombatOverlay> one = new ArrayList<>(List.of(outcomeOfT(combat, plan)));
            resolvePending(one);
            final CombatOverlay o = one.get(0);
            return o.trickOurs == null || o.trickOurs.isEmpty() ? null : o.trickOurs;
        } finally {
            LureMemo.end();
        }
    }

    /**
     * *** WHAT {@code opp} GAINS BY CASTING A TRICK NOW, VALUED FROM THEIR SEAT. *** On the live combat after blocks, for
     * each trick (its entries on a template, as a read's worlds): the trick game with that trick in their hidden hand,
     * every leaf valued from their side with their hand as that trick plus mean cards of {@code unseen}, our sets on our
     * values. Per trick {cast, pass}: their value at their best answer to our set, and at their
     * best answer that never casts the trick; NaN for both when no trick game is built (the trick changes nothing here).
     *
     * <p>TrickSpots reads a passed spot by this gain: a holder who passes a spot where casting was clearly better for
     * them is rare, one who passes a spot where holding was as good is not, and only the gain tells the two apart.
     */
    float[][] passValues(Combat combat, Player opp, List<List<CombatTricks.Entry>> tricks, Map<String, Double> unseen) {
        final float[][] out = new float[tricks.size()][];
        stepHandoff = false;
        committed = null;
        committedSa = null;
        CrackBack.canBlockMemoReset(me.getGame());
        declaringAttack = me.equals(combat.getAttackingPlayer());
        attackTaxUnpaid = false;
        blockTaxUnpaid = false;
        defendingPlayerCached = oppOf(combat);
        final ZoneEncode.TheirView view = theirView(opp, unseen);
        final List<Card[]> plan = new ArrayList<>();
        for (Card a : combat.getAttackers()) {
            for (Card b : combat.getBlockers(a)) {
                plan.add(new Card[]{a, b});
            }
        }
        LureMemo.begin();
        try {
            for (int k = 0; k < tricks.size(); k++) {
                hiddenTricks = tricks.get(k);
                readOpp = opp;
                readTrick = hiddenTricks.get(0).host();
                readView = view;
                gainOut = new float[]{Float.NaN, Float.NaN};
                resetTrickGames();
                try {
                    final List<CombatOverlay> one = new ArrayList<>(List.of(outcomeOfT(combat, plan)));
                    resolvePending(one);
                    out[k] = gainOut;
                } finally {
                    hiddenTricks = null;
                    readOpp = null;
                    readTrick = null;
                    readView = null;
                    gainOut = null;
                    resetTrickGames();
                }
            }
        } finally {
            LureMemo.end();
        }
        return out;
    }

    /**
     * Could a trick change {@code c}'s combat (free-eat and the throw prune step aside for it)? Its controller has an
     * affordable action aimed at it: a board pump, or -- ours only -- an instant from hand, a fog included.
     */
    /** Could a trick change this plan's combat: an attacker or blocker in it {@link #mayTrick}? */
    private boolean trickable(List<Card[]> plan) {
        for (Card[] pr : plan) {
            if (mayTrick(pr[0]) || mayTrick(pr[1])) {
                return true;
            }
        }
        return false;
    }


    private boolean mayTrick(Card c) {
        return mayTrickMemo.computeIfAbsent(c.getId(), k -> afterBlocks(() -> {
            final Player p = c.getController();
            try {
                final List<CombatTricks.Entry> cat = catalogueOf(p);
                if (!cat.isEmpty() && CombatTricks.singles(CombatTricks.aim(cat, p, List.of(c),
                        (sa, x) -> CombatTricks.canTargetLive(sa, x, p)), sourcesOf(p, Set.of()), 2).size() > 1) {
                    return true;
                }
                // the other side's board removal may hit it: a tapped target if it attacks
                for (Player q : me.getGame().getPlayers()) {
                    if (q.equals(p)) {
                        continue;
                    }
                    final List<CombatTricks.Entry> catQ = catalogueOf(q);
                    if (!catQ.isEmpty() && CombatTricks.singles(CombatTricks.aim(catQ, q, List.of(c),
                            (sa, x) -> CombatTricks.canTargetInCombat(sa, x, q, !x.hasKeyword(Keyword.VIGILANCE))),
                            sourcesOf(q, Set.of()), 2).size() > 1) {
                        return true;
                    }
                }
                // a hidden trick the read weighs may touch it
                if (hiddenSpec != null) {
                    for (TrickWorld w : hiddenSpec) {
                        for (CombatTricks.Entry e : w.entries) {
                            if (touchesInCombat(e, e.host().getController(), List.of(c), hiddenTapped)) {
                                return true;
                            }
                        }
                    }
                }
                return false;
            } catch (RuntimeException e) {
                Failures.fail("CombatSolver.mayTrick", e);
                return false;
            }
        }));
    }

    /**
     * Per declaration: for a candidate whose attackers include one on a planeswalker or battle, what each such attacker
     * attacks, by rollout key (the key names the targets, so one key has one map). A block declaration needs none: its
     * attackers are declared, and the copy's combat carries their targets.
     */
    private final Map<String, Map<Card, GameEntity>> rollTargets = new HashMap<>();

    /**
     * Per declaration: the combat damage each outcome deals to planeswalkers, for the outcomes that deal any. The
     * overlay records a planeswalker only when it dies, so two responses that differ only in the loyalty they cost
     * would otherwise look like one outcome to the defender's pruning ({@link #pruneForDefender}) and its heuristic.
     */
    private final Map<CombatOverlay, Map<Card, Integer>> walkerDamage = new java.util.IdentityHashMap<>();

    /** {@link #walkerDamage} of an outcome as a key suffix ("" when it damages none). */
    private String walkerKey(CombatOverlay o) {
        final Map<Card, Integer> m = walkerDamage.get(o);
        if (m == null) {
            return "";
        }
        final StringBuilder sb = new StringBuilder("|W");
        m.entrySet().stream().sorted(java.util.Comparator.comparingInt(e -> e.getKey().getId()))
                .forEach(e -> sb.append(e.getKey().getId()).append(':').append(e.getValue()).append(','));
        return sb.toString();
    }

    /**
     * Take the combat damage in {@code toWalker} off each planeswalker: one whose damage reaches its loyalty leaves the
     * battlefield, as the state-based action removes it. Returns true when a damaged one SURVIVES, which the overlay
     * cannot show, or when a battle is damaged: a defeated battle is exiled and cast, which is the engine's to play. A
     * planeswalker that survives keeps its lost loyalty on the overlay instead.
     */
    private boolean damageWalkers(CombatOverlay o, Map<Card, Integer> toWalker) {
        boolean survives = false;
        for (Map.Entry<Card, Integer> e : toWalker.entrySet()) {
            final Card w = e.getKey();
            if (w.isPlaneswalker() && e.getValue() >= w.getCurrentLoyalty()) {
                o.kill(w);
                SolverStats.WALKER_KILLS.incrementAndGet();
            } else if (w.isPlaneswalker()) {
                if (e.getValue() > 0) {
                    o.loyaltyLoss.merge(w.getId(), e.getValue(), Integer::sum);
                    SolverStats.WALKER_CHIPS.incrementAndGet();
                }
            } else {
                survives = true;
            }
        }
        return survives;
    }

    // ================================================================== when the overlay is not enough

    /**
     * Does this outcome need Forge's engine (CombatRollout) rather than the overlay? Per OUTCOME, not per board:
     * <ul>
     *   <li>a creature that PARTICIPATES (attacks or blocks in this outcome) has a trigger that combat can fire;</li>
     *   <li>a creature that DIES in this outcome has a static ability affecting other cards (a lord or anthem
     *       stops applying);</li>
     *   <li>some card on either battlefield WATCHES combat events of other cards (whenever a creature attacks /
     *       dies / deals damage), and this outcome has attackers.</li>
     * </ul>
     * Scroll Thief matters only in outcomes where it attacks; a lord only where it dies. Everything else is stats
     * and keywords, which the overlay composes exactly from Forge's own predictor.
     */
    /*
     * *** LIFE ARITHMETIC IS ONLY ARITHMETIC WHEN NOTHING REPLACES IT. *** The overlay subtracts damage
     * from life and calls a player at 0 dead; the race, the crack-back, forced chumps and our lethal pumps count the
     * same way. Two kinds of replacement break that, recognised by the KIND of effect, never by card name:
     * <ul>
     *   <li>{@link #cantLose}: the player cannot lose (Platinum Angel; Forge's own can't-lose; an opponent's "your
     *       opponents can't win"). The damage still lands, so the overlay's life is right; only the conclusion is
     *       wrong -- no outcome is terminal for them and no lethal rule counts them as killed.</li>
     *   <li>{@link #lifeAltered}: damage or life loss to the player is itself replaced (Elderscale Wurm's floor of 7,
     *       damage to them prevented or redirected). The overlay's life is wrong, so an outcome that changes their life
     *       goes to the engine; and no lethal rule counts them as killed.</li>
     * </ul>
     */

    /**
     * The cards that guard each player, by kind, and Forge's own can't-lose answer, read every question from the zone
     * index's maintained per-mode replacement carriers (a card joins its mode lists as its replacements or its zone
     * change). Nothing is kept between questions: a creature dying while another enters changes the answer at once.
     */
    private static final class Guards {
        Game game;
        final Map<Player, List<Integer>> cantLoseCards = new HashMap<>();
        final Map<Player, List<Integer>> alterCards = new HashMap<>();
        final Map<Player, Boolean> forgeCantLose = new HashMap<>();
    }

    private static final int[] GUARD_MODES = {forge.game.replacement.ReplacementType.GameLoss.ordinal(),
            forge.game.replacement.ReplacementType.GameWin.ordinal(), forge.game.replacement.ReplacementType.LifeReduced.ordinal(),
            forge.game.replacement.ReplacementType.DamageDone.ordinal()};

    private static Guards guardsFromCarriers(Game g) {
        final Guards gd = new Guards();
        gd.game = g;
        for (Player p : g.getPlayers()) {
            gd.cantLoseCards.put(p, new ArrayList<>());
            gd.alterCards.put(p, new ArrayList<>());
            boolean f;
            try {
                f = p.cantLose();
            } catch (RuntimeException e) {
                Failures.fail("CombatSolver.guardsFromCarriers", e);
                f = false;
            }
            gd.forgeCantLose.put(p, f);
        }
        java.util.Set<Card> seen = null;
        for (Player owner : g.getPlayers()) {
            final forge.game.zone.Zone bf = owner.getZone(ZoneType.Battlefield);
            for (final int mode : GUARD_MODES) {
                for (final Card c : ZoneCarriers.getMode(bf, mode, () -> ((forge.game.zone.PlayerZoneBattlefield) bf).getCards(false))) {
                    if (c.isPhasedOut()) {
                        continue;    // the stock read's battlefield view leaves phased-out cards out
                    }
                    if (seen == null) {
                        seen = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                    }
                    if (!seen.add(c)) {
                        continue;    // a card holding two of the modes is classified once, as the stock read does
                    }
                    classifyGuard(g, gd, c);
                }
            }
        }
        return gd;
    }

    private static void classifyGuard(Game g, Guards gd, Card c) {
        for (forge.game.replacement.ReplacementEffect re : c.getReplacementEffects()) {
            final forge.game.replacement.ReplacementType m = re.getMode();
            for (Player p : g.getPlayers()) {
                final boolean mine = p.equals(c.getController());
                if ((mine && m == forge.game.replacement.ReplacementType.GameLoss)
                        || (!mine && m == forge.game.replacement.ReplacementType.GameWin)) {
                    gd.cantLoseCards.get(p).add(c.getId());
                }
                if (mine && (m == forge.game.replacement.ReplacementType.LifeReduced
                        || (m == forge.game.replacement.ReplacementType.DamageDone && re.getParam("ValidTarget") != null
                            && (re.getParam("ValidTarget").contains("You")
                                || re.getParam("ValidTarget").contains("Player"))))) {
                    gd.alterCards.get(p).add(c.getId());
                }
            }
        }
    }

    private static Guards guards(Game g) {
        return guardsFromCarriers(g);
    }

    private static boolean anyStanding(List<Integer> cards, java.util.Set<Integer> gone) {
        for (int id : cards) {
            if (!gone.contains(id)) {
                return true;
            }
        }
        return false;
    }

    static boolean cantLose(Player p) {
        return cantLose(p, java.util.Set.of());
    }

    /** Can {@code p} not lose on the board an outcome leaves, {@code gone} being the cards it removes? */
    static boolean cantLose(Player p, java.util.Set<Integer> gone) {
        if (p == null) {
            return false;
        }
        try {
            final Guards gd = guards(p.getGame());
            final List<Integer> cards = gd.cantLoseCards.getOrDefault(p, List.of());
            if (anyStanding(cards, gone)) {
                return true;
            }
            // Forge's own answer covers what no card's replacement shows (a static, an emblem); it cannot see the
            // outcome, so it is trusted only when none of the cards that guard p dies in it
            return cards.isEmpty() && Boolean.TRUE.equals(gd.forgeCantLose.get(p));
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.cantLose", e);
            return false;
        }
    }

    static boolean lifeAltered(Player p) {
        return lifeAltered(p, java.util.Set.of());
    }

    static boolean lifeAltered(Player p, java.util.Set<Integer> gone) {
        if (p == null) {
            return false;
        }
        try {
            return anyStanding(guards(p.getGame()).alterCards.getOrDefault(p, List.of()), gone);
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.lifeAltered", e);
            return false;
        }
    }

    /** Neither kind lets the solver's arithmetic count the player as killed. */
    static boolean lifeGuarded(Player p) {
        return cantLose(p) || lifeAltered(p);
    }

    static boolean lifeGuarded(Player p, java.util.Set<Integer> gone) {
        return cantLose(p, gone) || lifeAltered(p, gone);
    }

    private boolean needsEngine(Combat combat, List<Card> attackers, List<Card[]> plan, CombatOverlay o,
                                boolean walkerLoyalty) {
        if (attackers.isEmpty()) {
            return false;
        }
        if (o.multiBlock != null) {
            if (!trickMode) SolverStats.GATE_MULTIBLOCK.incrementAndGet();
            o.rollReason = "multiblock";
            if (CAUSES) o.rollCause = "a creature blocks several attackers";
            return true;
        }
        for (Player p : me.getGame().getPlayers()) {
            final Integer after = o.life.get(p);
            if (after != null && after != p.getLife() && lifeAltered(p, o.gone)) {
                if (!trickMode) SolverStats.GATE_LIFE.incrementAndGet();
                o.rollReason = "life";
                if (CAUSES) o.rollCause = "life guarded by a replacement effect";
                return true;
            }
        }
        // First, so its exactness is not traded for another reason's approximate bound: a damaged battle the overlay
        // cannot resolve (a planeswalker's lost loyalty it carries; damageWalkers) is only right on the engine.
        if (walkerLoyalty) {
            if (!trickMode) SolverStats.GATE_WALKER.incrementAndGet();
            o.rollReason = "walker";
            if (CAUSES) o.rollCause = "planeswalker loses loyalty";
            return true;
        }
        if (taxed(combat, attackers, plan)) {
            if (!trickMode) CombatRollout.GATE_TAX.incrementAndGet();
            o.rollReason = "tax";
            if (CAUSES) o.rollCause = "tax";
            return true;
        }
        if (watchMask == null) {
            int m = 0;
            final java.util.TreeSet<String> names = new java.util.TreeSet<>();
            final java.util.TreeSet<String> alone = new java.util.TreeSet<>();
            // Triggers that work from OUTSIDE the battlefield (Vengeful Pharaoh, from the graveyard) watch combat too.
            for (Card c : me.getGame().getCardsIn(java.util.List.of(ZoneType.Graveyard, ZoneType.Exile, ZoneType.Command))) {
                try {
                    for (forge.game.trigger.Trigger t : c.getTriggers()) {
                        final String zones = t.getParam("TriggerZones");
                        if (zones != null && !zones.equals("Battlefield") && combatMode(t) && !exilesOwnEffect(c, t)) {
                            m |= watchClass(t);
                            names.add(c.getName() + " (" + zones + (CAUSES ? " " + t.getMode() + ": " + effectText(c, t) : "")
                                    + ")");
                        }
                    }
                    // A resolved damage shield lives as an effect card in the command zone (a Fog: prevent all combat
                    // damage this turn). Forge's damage predictor does not read it; the engine applies it.
                    if (c.getZone() != null && c.getZone().is(ZoneType.Command)) {
                        for (forge.game.replacement.ReplacementEffect re : c.getReplacementEffects()) {
                            if (re.getMode() == forge.game.replacement.ReplacementType.DamageDone) {
                                m |= WATCH_DAMAGE;
                                names.add("damage shield " + c.getName());
                            }
                        }
                    }
                } catch (RuntimeException e) {
                    Failures.fail("CombatSolver.needsEngine", e);
                    m |= WATCH_ALWAYS;
                    names.add(c.getName() + " (unreadable)");
                }
            }
            srcCounters.clear();
            watchCarry.clear();
            entersWatched.clear();
            for (Card c : me.getGame().getCardsIn(ZoneType.Battlefield)) {
                try {
                    for (forge.game.trigger.Trigger t : c.getTriggers()) {
                        final int k = combatMode(t) ? TriggerClass.sourceCounters(c, t) : 0;
                        if (k > 0) {
                            srcCounters.add(new Object[]{c.getController(), k, c.getName()});
                        }
                        final TriggerClass.Result wc = combatMode(t) ? TriggerClass.watcherCarry(c, t) : null;
                        if (wc != null) {
                            watchCarry.add(new Object[]{c, t, wc});
                        }
                    }
                } catch (RuntimeException e) {
                    Failures.fail("CombatSolver.needsEngine.counters", e);
                    // unreadable: watchesOthersMask gates it (WATCH_ALWAYS)
                }
                if (declaringAttack && watchesAlone(c)) {
                    boardWatcherAlone = true;
                    alone.add(c.getName());
                }
                final int w = watchesOthersMask(c, attackers.get(0).getController(), !declaringAttack, watches);
                if (w != 0) {
                    m |= w;
                    names.add(c.getName() + watcherEffects(c));
                    if (CombatRollout.CONTROL) {
                        for (forge.game.trigger.Trigger t : c.getTriggers()) {
                            if (combatMode(t)) {
                                CombatRollout.WATCHERS.merge(c.getName() + " [" + t.getMode() + " "
                                        + (t.hasParam("ValidCard") ? t.getParam("ValidCard") : t.getParam("ValidSource"))
                                        + "]", 1L, Long::sum);
                            }
                        }
                    }
                }
            }
            for (Object[] pw : watches) {
                final String mode = ((forge.game.trigger.Trigger) pw[1]).getMode().name();
                lossWatched |= mode.startsWith("LifeLost") || (mode.startsWith("Life") && !mode.startsWith("LifeGained"));
                names.add(((Card) pw[0]).getName() + " [" + mode + "]");
            }
            watchMask = m;
            watchNames = String.join(" + ", names);
            aloneNames = String.join(" + ", alone);
        }
        // *** DEAD LORDS FIRST, TO A FIXED POINT. *** A dead lord's survivors lose what it gave them (lordLoss), and one
        // whose marked damage the lower toughness makes lethal dies too -- possibly a lord itself. Every later gate (the
        // board watchers, the participants' and the dead's own triggers, the carried effects) then reads the final deaths.
        // *** A LORD DEAD IN THE FIRST-STRIKE STEP. *** The creatures still fighting deal and take regular damage without
        // what it gave them, so the outcome is rebuilt as the two damage steps (bothSteps, the trick game's own step
        // model) with that loss laid between them, and the fixed point starts again on that board; the post-combat loss
        // then follows as for any dead lord.
        final List<Card> lossKilled = new ArrayList<>();
        final Set<Integer> lordsDone = new HashSet<>();
        final Set<Integer> fsBuilt = new HashSet<>();
        final Map<Card, int[]> between = new HashMap<>();
        final Map<Card, List<String>> kwBetween = new HashMap<>();
        for (boolean more = true; more; ) {
            more = false;
            for (Card c : new ArrayList<>(o.goneCards())) {
                if (!lordsDone.add(c.getId())
                        || !lordMemo.computeIfAbsent(c.getId(), k -> affectsOthers(c) || endsEffectsOnLeaving(c))) {
                    continue;
                }
                String why = endsEffectsOnLeaving(c) ? "ends an effect as it leaves"
                        : lordLoss(o, c, combat, attackers, plan, lossKilled, fsBuilt, between, kwBetween);
                if (FS_REBUILD.equals(why)) {
                    // never from inside a trick leaf: bothSteps composes leaves, and a leaf's state is not re-entrant
                    final CombatOverlay two = step == null && committed == null && !trickMode
                            && fsPossible(combat, plan, List.of(), List.of())
                            ? bothSteps(combat, plan, between, kwBetween) : null;
                    if (two == null) {
                        why = FS_LORD + ", and the two steps are not modelled";
                    } else {
                        o.copyBoardFrom(two);
                        o.carryTag += "F" + c.getId() + ",";
                        SolverStats.FS_LORD_STEPS.incrementAndGet();
                        lordsDone.clear();
                        lossKilled.clear();
                        more = true;
                        break;
                    }
                }
                if (why != null) {
                    if (!trickMode) CombatRollout.GATE_LORD.incrementAndGet();
                    o.rollReason = "lord";
                    if (CAUSES) o.rollCause = c.getName() + " (" + why + ")";
                    return true;
                }
                more = true;
            }
        }
        for (Card x : lossKilled) {
            if (trigMemo.computeIfAbsent(x.getId() * 16 + 2, k -> engineTrigger(x, false, true, false))) {
                if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                o.rollReason = "trigger";
                if (CAUSES) o.rollCause = x.getName() + " (dies to a dead lord's loss)" + effectsOf(x, false, true);
                return true;
            }
        }
        if ((boardWatcherAlone && attackers.size() == 1) || watchedEventHappens(o, attackers)) {
            if (!trickMode) CombatRollout.GATE_WATCHER.incrementAndGet();
            if (!trickMode) SolverStats.WATCHER_GATES.merge(watchNames == null ? "?" : watchNames, 1L, Long::sum);
            o.rollReason = "watcher";
            if (CAUSES) o.rollCause = (boardWatcherAlone && attackers.size() == 1 ? "alone: " + aloneNames + " | " : "") + watchNames;
            return true;
        }
        final java.util.Set<Integer> dying = new HashSet<>();
        for (Card c : o.goneCards()) {
            dying.add(c.getId());
        }
        final java.util.Set<Integer> blocked = new HashSet<>();
        for (Card[] pr : plan) {
            blocked.add(pr[0].getId());
        }
        // An attacker whose only engine need is its own attack trigger is noted, not yet sent: the probe may settle it
        // (resolveByProbe). Every other reason below still sends the outcome as it did.
        String attackOnly = null;
        for (Card a : attackers) {
            if (declaringAttack
                    && (attackPumpUnread.contains(a.getId())
                    || (attackPump(combat, a) != NO_PUMP && defenderOf(combat, a) instanceof Card))) {
                if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                o.rollReason = "trigger";
                if (CAUSES) o.rollCause = a.getName() + " (attack pump, not modelled here)";
                return true;
            }
        }
        for (Card a : attackers) {
            final boolean dies = dying.contains(a.getId());
            // an attacker on a planeswalker deals its combat damage to the planeswalker, never to a player
            final boolean hits = (!blocked.contains(a.getId()) || a.hasKeyword(Keyword.TRAMPLE))
                    && !(defenderOf(combat, a) instanceof Card);
            final boolean done = !declaringAttack;
            // its attack trigger is laid in this option's overlay (TrigState): only what else it does may need the engine
            if (declaringAttack && currentTrigState != null && currentTrigState.modelled().contains(a.getId())
                    && !trigMemo.computeIfAbsent(a.getId() * 16 + 8 + (hits ? 4 : 0) + (dies ? 1 : 0) + 64,
                    k -> engineTrigger(a, false, dies, hits))) {
                continue;
            }
            if (trigMemo.computeIfAbsent(a.getId() * 16 + 8 + (hits ? 4 : 0) + (dies ? 1 : 0),
                    k -> engineTrigger(a, true, dies, hits, done))) {
                if (!trigMemo.computeIfAbsent(a.getId() * 16 + 8 + (hits ? 4 : 0) + (dies ? 1 : 0) + 64,
                        k -> engineTrigger(a, false, dies, hits))) {
                    if (attackOnly == null) {
                        attackOnly = a.getName();
                    }
                    continue;
                }
                if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                o.rollReason = "trigger";
                if (CAUSES) o.rollCause = a.getName() + (dies ? " (attacks, dies)" + pingContext(a, o) : " (attacks)")
                        + effectsOf(a, true, dies);
                notePart(a, "attacker");
                return true;
            }
        }
        for (Card[] pr : plan) {
            final boolean dies = dying.contains(pr[1].getId());
            if (trigMemo.computeIfAbsent(pr[1].getId() * 16 + (dies ? 1 : 0),
                    k -> engineTrigger(pr[1], false, dies, false))) {
                if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                o.rollReason = "trigger";
                if (CAUSES) o.rollCause = pr[1].getName() + (dies ? " (blocks, dies)" + pingContext(pr[1], o) : " (blocks)")
                        + effectsOf(pr[1], false, dies);
                notePart(pr[1], "blocker");
                return true;
            }
        }
        // An opposing participant's pumps are the trick game's (outcomeOfT): its answer is in the overlay, and a rollout
        // plays that same answer on the copy (CombatRollout.playTricks), so a pump sends nothing to the engine.
        if (attackOnly != null) {
            if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
            o.rollReason = "trigger";
            o.attackTriggerOnly = true;
            if (CAUSES) o.rollCause = attackOnly + " (attacks)";
            return true;
        }
        return carryTriggers(combat, attackers, plan, o, dying, blocked, lossKilled);
    }

    /**
     * The combat damage that lands on {@code c} in this plan, as the band predicts it (prevention included), or null
     * where that is not read exactly here: a blocker in a multi-block or blocking several attackers, or blocking a
     * double striker. An attacker's is its band's damage taken (first and double strike included); a blocker's alone
     * is what its attacker assigns it -- all of it, or exactly lethal with trample -- the band's own lifelink rule.
     */
    private Integer damageTaken(Combat combat, List<Card[]> plan, Card c) {
        final List<Card> bl = new ArrayList<>();
        Card blocking = null;
        int blocks = 0;
        for (Card[] pr : plan) {
            if (pr[0].getId() == c.getId()) {
                bl.add(pr[1]);
            }
            if (pr[1].getId() == c.getId()) {
                blocking = pr[0];
                blocks++;
            }
        }
        if (!bl.isEmpty()) {
            return band(combat, c, bl).toA();
        }
        if (blocking == null) {
            return 0;                                      // unblocked, or not in this combat: dealt nothing
        }
        final Card a = blocking;
        final List<Card> abl = new ArrayList<>();
        for (Card[] pr : plan) {
            if (pr[0].getId() == a.getId()) {
                abl.add(pr[1]);
            }
        }
        if (blocks != 1 || abl.size() != 1 || a.hasKeyword(Keyword.DOUBLE_STRIKE)) {
            return null;
        }
        final Band bd = band(combat, a, abl);
        final int power = Math.max(0, CardStats.damage(a));
        if (!bd.aDeals() || power == 0) {
            return 0;
        }
        final int toB = a.hasKeyword(Keyword.TRAMPLE)
                ? Math.min(power, a.hasKeyword(Keyword.DEATHTOUCH) ? 1 : Math.max(0, c.getLethalDamage())) : power;
        return ComputerUtilCombat.predictDamageTo(c, toB, a, true);
    }

    /**
     * Put the effects of the participants' overlay-carried triggers (TriggerClass MODEL) on this
     * outcome's overlay. Returns true when the outcome must go to the engine after all: a counter from a trigger in a
     * combat with first or double strike (a second damage step would see it), or a life change once a player is at 0
     * (that player has lost before any trigger resolves). Under -Daz.trigclassaudit the effects are applied and the
     * outcome is still rolled, labelled "class", so rolled minus overlay measures the class.
     */
    private boolean carryTriggers(Combat combat, List<Card> attackers, List<Card[]> plan, CombatOverlay o,
                                  java.util.Set<Integer> dying, java.util.Set<Integer> blocked, List<Card> lossKilled) {
        final List<Object[]> carried = new ArrayList<>();
        for (Card x : lossKilled) {
            for (TriggerClass.Result r : carriedTriggers(x, false, true, false)) {
                carried.add(new Object[]{x, r});
            }
        }
        boolean strike = false;
        for (Card a : attackers) {
            final boolean dies = dying.contains(a.getId());
            final boolean hits = (!blocked.contains(a.getId()) || a.hasKeyword(Keyword.TRAMPLE))
                    && !(defenderOf(combat, a) instanceof Card);
            strike |= a.hasFirstStrike() || a.hasDoubleStrike();
            for (TriggerClass.Result r : carriedTriggers(a, true, dies, hits, !declaringAttack)) {
                carried.add(new Object[]{a, r});
            }
        }
        for (Card[] pr : plan) {
            strike |= pr[1].hasFirstStrike() || pr[1].hasDoubleStrike();
            for (TriggerClass.Result r : carriedTriggers(pr[1], false, dying.contains(pr[1].getId()), false)) {
                carried.add(new Object[]{pr[1], r});
            }
        }
        if (!srcCounters.isEmpty()) {
            for (Card a : attackers) {
                if (!(defenderOf(combat, a) instanceof Player)) {
                    continue;
                }
                int n = 0;
                for (Object[] w : srcCounters) {
                    if (w[0].equals(a.getController())) {
                        n += (Integer) w[1];
                    }
                }
                if (n == 0) {
                    continue;
                }
                final int dealt;
                if (!blocked.contains(a.getId())) {
                    dealt = unblocked(combat, a);
                } else if (a.hasKeyword(Keyword.TRAMPLE)) {
                    final List<Card> bl = new ArrayList<>();
                    for (Card[] pr : plan) {
                        if (pr[0].getId() == a.getId()) {
                            bl.add(pr[1]);
                        }
                    }
                    dealt = band(combat, a, bl).through();
                } else {
                    dealt = 0;
                }
                if (dealt > 0) {
                    carried.add(new Object[]{a, new TriggerClass.Result(TriggerClass.Kind.MODEL,
                            List.of(new TriggerClass.Effect("PutCounter", 0, n)), "DamageDone:PutCounter (watcher)")});
                }
            }
        }
        if (!watchCarry.isEmpty()) {
            final Boolean g = carryWatchers(combat, attackers, plan, o, blocked, carried);
            if (g == null) {
                return true;
            }
        }
        if (counterSelfPass(o, carried)) {
            return true;
        }
        if (carried.isEmpty()) {
            return false;
        }
        final Map<Object[], List<Card>> tokensOf = new java.util.IdentityHashMap<>();
        for (Object[] c : carried) {
            for (TriggerClass.Effect e : ((TriggerClass.Result) c[1]).effects()) {
                if ("ReturnSelf".equals(e.api())) {
                    final Card host = (Card) c[0];
                    final String why = o.gone.contains(host.getId()) && entersWatched(host, false)
                            ? "its return is watched" : null;
                    if (why != null) {
                        if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                        o.rollReason = "trigger";
                        if (CAUSES) o.rollCause = host.getName() + " {" + ((TriggerClass.Result) c[1]).label() + "} (" + why + ")";
                        return true;
                    }
                    continue;
                }
                if (!e.api().startsWith("Token:")) {
                    continue;
                }
                final Card host = (Card) c[0];
                String why = ctl == null ? "no controller to make tokens" : null;
                final Player p = host.getController();
                final List<Card> have = o.fieldAdds.getOrDefault(p, List.of());
                final List<Card> made = new ArrayList<>();
                if (why == null) {
                    for (Card tk : TapEngine.tokens(ctl, me.getGame(), e.api().substring("Token:".length()),
                            host.getFirstSpellAbility(), p, have.size() + e.amount())) {
                        if (made.size() < e.amount() && !have.contains(tk)) {
                            made.add(tk);
                        }
                    }
                    if (!made.isEmpty() && entersWatched(made.get(0), true)) {
                        why = "a token entering is watched";
                    }
                }
                if (why != null || made.size() < e.amount()) {
                    if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                    o.rollReason = "trigger";
                    if (CAUSES) o.rollCause = host.getName() + " {" + ((TriggerClass.Result) c[1]).label() + "} ("
                            + (why != null ? why : "token not made") + ")";
                    return true;
                }
                tokensOf.put(c, made);
            }
        }
        boolean anyDead = false;
        for (Player p : me.getGame().getPlayers()) {
            anyDead |= o.life.getOrDefault(p, p.getLife()) <= 0;
        }
        for (Object[] c : carried) {
            for (TriggerClass.Effect e : ((TriggerClass.Result) c[1]).effects()) {
                if (e.api().endsWith("Attacking") && attackingCount((Card) c[0], attackers) < 0) {
                    if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                    o.rollReason = "trigger";
                    if (CAUSES) o.rollCause = ((Card) c[0]).getName() + " {" + ((TriggerClass.Result) c[1]).label() + "} (count unread)";
                    return true;
                }
                if (("Draw".equals(e.api()) || "DrawCreature".equals(e.api()))
                        && ((Card) c[0]).getController().getCardsIn(ZoneType.Library).size() < e.amount() + 1) {
                    return gateWatcher(o, (Card) c[0], (TriggerClass.Result) c[1], "library too small") == null;
                }
            }
        }
        final StringBuilder labels = new StringBuilder();
        final Map<Object[], Integer> taken = new java.util.IdentityHashMap<>();
        // *** A PLAYER DEAD AFTER DAMAGE: NO LATER TRIGGER RESOLVES. *** A player at 0 life loses as a state-based
        // action before any trigger goes on the stack, so the effects of triggers that fire on combat damage or the
        // deaths it causes never happen: dropped, not rolled. A trigger of the declarations (an attack trigger) resolved
        // before damage and stands. Free death drains already in the outcome's life (applyDeathDrains) may be what
        // killed the player, after other triggers resolved: then the old gate holds.
        final Set<Object[]> dropped = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        final boolean deadAtDamage = anyDead && deathDrains().isEmpty();
        for (Object[] c : carried) {
            final TriggerClass.Result r = (TriggerClass.Result) c[1];
            if (deadAtDamage && !declarationTrigger(r)) {
                dropped.add(c);
                continue;
            }
            for (TriggerClass.Effect e : r.effects()) {
                if ("DamageYou".equals(e.api())) {
                    final Card host = (Card) c[0];
                    Integer d = host.hasKeyword(Keyword.INFECT) ? null : damageTaken(combat, plan, host);
                    // a life watcher was judged on the outcome before this loss: it would see it on the engine
                    if (d != null && d > 0 && watchMask != null && ((watchMask & (WATCH_LIFE | WATCH_LOSS)) != 0 || lossWatched)) {
                        d = null;
                    }
                    if (d == null) {
                        if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                        o.rollReason = "trigger";
                        if (CAUSES) o.rollCause = host.getName() + " {" + r.label() + "} (damage taken not exact here)";
                        return true;
                    }
                    taken.put(c, d);
                }
                if ("AttackPump".equals(e.api())) {
                    continue;                              // already in this attacker's predictions (attackPump)
                }
                // a watcher's gain counter (WatchCounter) was placed by its damage step already (carryWatchers)
                final boolean gainsDead = deadAtDamage && e.api().startsWith("GainLife") && raisesDeadLife(o, c, e, attackers);
                if (("PutCounter".equals(e.api()) && strike) || gainsDead
                        || (!deadAtDamage && !"PutCounter".equals(e.api()) && !"WatchCounter".equals(e.api()) && anyDead)) {
                    if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                    o.rollReason = "trigger";
                    if (CAUSES) o.rollCause = ((Card) c[0]).getName() + " {" + r.label() + "} (carried, but not here)";
                    return true;
                }
            }
            labels.append(labels.length() == 0 ? "" : " + ").append(r.kind()).append(' ').append(r.label());
        }
        for (Object[] c : carried) {
            final Card host = (Card) c[0];
            final TriggerClass.Result r = (TriggerClass.Result) c[1];
            if (dropped.contains(c)) {
                continue;
            }
            for (TriggerClass.Effect e : r.effects()) {
                if ("PutCounter".equals(e.api()) || "WatchCounter".equals(e.api())) {
                    if (!o.gone.contains(host.getId())) {
                        o.counters.merge(host.getId(), e.amount(), Integer::sum);
                        if ("WatchCounter".equals(e.api())) {
                            o.carryTag += "c" + host.getId() + "x" + e.amount() + ",";
                        }
                    }
                } else if ("AttackPump".equals(e.api())) {
                    // already in this attacker's predictions (attackPump)
                } else if ("Draw".equals(e.api()) || "DrawCreature".equals(e.api())) {
                    drawOnto(o, host.getController(), e.amount(), "DrawCreature".equals(e.api()));
                    o.carryTag += "d" + host.getId() + "x" + e.amount() + ("DrawCreature".equals(e.api()) ? "c" : "") + ",";
                } else if ("ReturnSelf".equals(e.api())) {
                    // died (every death watcher above saw it), then back as a new object, as undying's return is
                    if (o.gone.contains(host.getId())) {
                        o.returnAsNew(host, e.amount());
                        o.carryTag += "r" + host.getId() + "x" + e.amount() + ",";
                    }
                } else if (e.api().startsWith("Token:")) {
                    o.fieldAdds.computeIfAbsent(host.getController(), k -> new ArrayList<>()).addAll(tokensOf.get(c));
                    o.carryTag += "t" + host.getId() + e.api() + "x" + e.amount() + ",";
                } else if ("Loyalty".equals(e.api())) {
                    o.loyaltyLoss.merge(host.getId(), -e.amount(), Integer::sum);
                    o.carryTag += "l" + host.getId() + "x" + e.amount() + ",";
                } else if ("DamageYou".equals(e.api())) {
                    final int d = taken.getOrDefault(c, 0);
                    // a source with lifelink gains its controller what it deals them: no net change
                    if (d > 0 && !host.hasKeyword(Keyword.LIFELINK)) {
                        final Player ctl = host.getController();
                        o.life.put(ctl, o.life.getOrDefault(ctl, ctl.getLife()) - d);
                    }
                } else {
                    final Player ctl = host.getController();
                    Player who = ctl;
                    if (e.who() == 1) {
                        for (Player p : me.getGame().getPlayers()) {
                            if (!p.equals(ctl)) {
                                who = p;
                            }
                        }
                    }
                    final int amount = e.api().endsWith("Attacking") ? e.amount() * attackingCount(host, attackers) : e.amount();
                    o.life.put(who, o.life.getOrDefault(who, who.getLife()) + amount);
                }
            }
            if (!TriggerClass.AUDIT) {
                TriggerClass.count(r);
            }
        }
        if (TriggerClass.AUDIT) {
            o.rollReason = "class";
            if (CAUSES) o.rollCause = labels.toString();
            return true;
        }
        return false;
    }

    /**
     * The board watchers' effects in outcome {@code o}, added to {@code carried}: each death a death watcher's trigger
     * matches draws its controller a card (a creature card for a dig), and each life-gain event of a counter watcher's
     * controller puts its counters on it. Null when the outcome must go to the engine after all (gated here, reason and
     * cause set): a library too small, a lifelinker whose damage steps this cannot tell, a counter gained in the
     * first-strike step on a creature still in the combat.
     */
    private Boolean carryWatchers(Combat combat, List<Card> attackers, List<Card[]> plan, CombatOverlay o,
                                  java.util.Set<Integer> blocked, List<Object[]> carried) {
        final java.util.Collection<Card> dead = o.goneCards();
        final List<Object[]> counterWatchers = new ArrayList<>();
        for (Object[] w : watchCarry) {
            final Card host = (Card) w[0];
            final forge.game.trigger.Trigger t = (forge.game.trigger.Trigger) w[1];
            final TriggerClass.Result r = (TriggerClass.Result) w[2];
            if (r.effects().isEmpty()) {
                continue;                                  // a gain effect the encoder does not read
            }
            final TriggerClass.Effect e = r.effects().get(0);
            final Player ctl = host.getController();
            if ("CounterCounter".equals(e.api())) {
                counterWatchers.add(w);                    // after every other counter of the outcome is known
                continue;
            }
            if ("LoyaltyOnHit".equals(e.api())) {
                // each creature of its controller's that deals combat damage to a player puts its counters on it
                int n = 0;
                boolean strikeAtIt = false;
                for (Card a : attackers) {
                    if (!ctl.equals(a.getController())) {
                        continue;
                    }
                    try {
                        if (!t.matchesValidParam("ValidSource", a)) {
                            continue;
                        }
                    } catch (RuntimeException ex) {
                        Failures.fail("CombatSolver.carryWatchers", ex);
                        return gateWatcher(o, host, r, "unreadable");
                    }
                    final GameEntity def = defenderOf(combat, a);
                    final int dealt = !blocked.contains(a.getId()) ? unblocked(combat, a)
                            : a.hasKeyword(Keyword.TRAMPLE) ? band(combat, a, blockersOf(plan, a)).through() : 0;
                    if (def instanceof Player && dealt > 0) {
                        n++;
                    }
                }
                for (Card a : attackers) {
                    strikeAtIt |= defenderOf(combat, a) instanceof Card d && d.getId() == host.getId()
                            && (a.hasFirstStrike() || a.hasDoubleStrike());
                }
                if (n > 0 && strikeAtIt) {
                    return gateWatcher(o, host, r, "loyalty between damage steps");
                }
                if (n > 0) {
                    carried.add(new Object[]{host, new TriggerClass.Result(TriggerClass.Kind.MODEL,
                            List.of(new TriggerClass.Effect("Loyalty", 0, e.amount() * n)), r.label())});
                }
                continue;
            }
            if ("GainCounter".equals(e.api())) {
                final int[] ge = gainEvents(combat, attackers, plan, ctl, o, carried);
                if (ge == null) {
                    return gateWatcher(o, host, r, "which damage step a lifelinker deals in");
                }
                if (ge[0] == 0) {
                    continue;
                }
                if (ge[1] == 1 && participates(host, attackers, plan)) {
                    // gained in the first-strike step: the counter lands before regular damage, on a creature in it
                    return gateWatcher(o, host, r, "a counter between damage steps");
                }
                carried.add(new Object[]{host, new TriggerClass.Result(TriggerClass.Kind.MODEL,
                        List.of(new TriggerClass.Effect("WatchCounter", 0, e.amount() * ge[0])), r.label())});
                continue;
            }
            int n = 0;
            for (Card x : dead) {
                boolean fires;
                try {
                    fires = t.matchesValidParam("ValidCard", x);
                } catch (RuntimeException ex) {
                    Failures.fail("CombatSolver.carryWatchers", ex);
                    return gateWatcher(o, host, r, "unreadable");
                }
                n += fires ? 1 : 0;
            }
            if (n == 0) {
                continue;
            }
            carried.add(new Object[]{host, new TriggerClass.Result(TriggerClass.Kind.MODEL,
                    List.of(new TriggerClass.Effect(e.api(), 0, e.amount() * n)), r.label())});
        }
        // "whenever +1/+1 counters are put on another creature you control": one event per counter effect the outcome
        // carries onto a creature it names ("one or more": once per effect; otherwise per counter)
        for (Object[] w : counterWatchers) {
            final Card host = (Card) w[0];
            final forge.game.trigger.Trigger t = (forge.game.trigger.Trigger) w[1];
            final TriggerClass.Result r = (TriggerClass.Result) w[2];
            final TriggerClass.Effect e = r.effects().get(0);
            int n = 0;
            for (Object[] c : carried) {
                final Card on = (Card) c[0];
                if (on.getId() == host.getId() || o.gone.contains(on.getId())) {
                    continue;
                }
                for (TriggerClass.Effect ce : ((TriggerClass.Result) c[1]).effects()) {
                    if (!"PutCounter".equals(ce.api()) && !"WatchCounter".equals(ce.api())) {
                        continue;
                    }
                    try {
                        if (t.matchesValidParam("ValidCard", on)) {
                            n += e.who() == 1 ? 1 : ce.amount();
                        }
                    } catch (RuntimeException ex) {
                        Failures.fail("CombatSolver.carryWatchers", ex);
                        return gateWatcher(o, host, r, "unreadable");
                    }
                }
            }
            if (n == 0) {
                continue;
            }
            for (Object[] w2 : counterWatchers) {
                if (w2 != w) {
                    try {
                        if (((forge.game.trigger.Trigger) w2[1]).matchesValidParam("ValidCard", host)) {
                            return gateWatcher(o, host, r, "counters setting off counters");
                        }
                    } catch (RuntimeException ex) {
                        return gateWatcher(o, host, r, "unreadable");
                    }
                }
            }
            carried.add(new Object[]{host, new TriggerClass.Result(TriggerClass.Kind.MODEL,
                    List.of(new TriggerClass.Effect("WatchCounter", 0, e.amount() * n)), r.label())});
        }
        return false;
    }

    /** A trigger of the attack or block declaration: it resolved before combat damage. */
    private static boolean declarationTrigger(TriggerClass.Result r) {
        final String l = r.label();
        return l.startsWith("Attacks") || l.startsWith("AttackersDeclared") || l.startsWith("Blocks")
                || l.startsWith("BlockersDeclared");
    }

    /** A carried life gain lands on a player whom combat leaves at 0 life or less (it would have kept them alive). */
    private boolean raisesDeadLife(CombatOverlay o, Object[] c, TriggerClass.Effect e, List<Card> attackers) {
        final Card host = (Card) c[0];
        final int amount = e.api().endsWith("Attacking") ? e.amount() * attackingCount(host, attackers) : e.amount();
        if (amount <= 0) {
            return false;
        }
        Player who = host.getController();
        if (e.who() == 1) {
            for (Player p : me.getGame().getPlayers()) {
                if (!p.equals(host.getController())) {
                    who = p;
                }
            }
        }
        return o.life.getOrDefault(who, who.getLife()) <= 0;
    }

    /**
     * *** A CARD'S OWN COUNTER TRIGGERS, ONCE ALL THE OUTCOME'S COUNTERS ARE KNOWN. *** "Whenever one or more +1/+1
     * counters are put on this, draw a card" (Exemplar of Light) fires for every counter the outcome carries onto it,
     * whichever trigger put it there. Its draw is carried (TriggerClass.counterDraw); any other counter trigger, or
     * counters the overlay already held before the carried effects (a trick's), go to the engine. True: gated.
     */
    private boolean counterSelfPass(CombatOverlay o, List<Object[]> carried) {
        final Set<Integer> seen = new HashSet<>();
        for (Object[] c : new ArrayList<>(carried)) {
            final Card host = (Card) c[0];
            if (o.gone.contains(host.getId()) || seen.contains(host.getId()) || !hasSelfCounterTrigger(host)) {
                continue;
            }
            boolean counted = false;
            for (TriggerClass.Effect e : ((TriggerClass.Result) c[1]).effects()) {
                counted |= ("PutCounter".equals(e.api()) || "WatchCounter".equals(e.api())) && e.amount() > 0;
            }
            if (!counted) {
                continue;
            }
            seen.add(host.getId());
            final Boolean cd = TriggerClass.counterDraw(host);
            if (cd == null) {
                return gateWatcher(o, host, (TriggerClass.Result) c[1], "a counter trigger not read") == null;
            }
            if (cd) {
                carried.add(new Object[]{host, new TriggerClass.Result(TriggerClass.Kind.MODEL,
                        List.of(new TriggerClass.Effect("Draw", 0, 1)), "CounterAddedOnce:Draw (self)")});
            }
        }
        for (Map.Entry<Integer, Integer> e : o.counters.entrySet()) {
            if (e.getValue() <= 0 || seen.contains(e.getKey())) {
                continue;
            }
            final Card x = me.getGame().findById(e.getKey());
            if (x != null && hasSelfCounterTrigger(x)) {
                if (!trickMode) CombatRollout.GATE_TRIGGER.incrementAndGet();
                o.rollReason = "trigger";
                if (CAUSES) o.rollCause = x.getName() + " (counters put on it before the carried effects)";
                return true;
            }
        }
        return false;
    }

    private static boolean hasSelfCounterTrigger(Card c) {
        try {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                final String m = t.getMode() == null ? "" : t.getMode().name();
                if (m.startsWith("CounterAdded") && selfBound(t)) {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.hasSelfCounterTrigger", e);
            return true;
        }
        return false;
    }

    /**
     * Something on the battlefield triggers on {@code entering} entering it (a token made, when {@code token}; a card
     * returned from its graveyard otherwise): a trigger on another card about cards entering whose own filter and
     * origin admit this one, or any token-made trigger. combatMode leaves such triggers out (combat itself never makes a
     * permanent enter), so the overlay's carried entries ask here. Unreadable: watched. Once per card per declaration.
     */
    private final Map<Long, Boolean> entersWatched = new HashMap<>();

    private boolean entersWatched(Card entering, boolean token) {
        return entersWatched.computeIfAbsent(entering.getId() * 2L + (token ? 1 : 0), k -> {
            for (Card c : me.getGame().getCardsIn(ZoneType.Battlefield)) {
                try {
                    for (forge.game.trigger.Trigger t : c.getTriggers()) {
                        final String m = t.getMode() == null ? "" : t.getMode().name();
                        if (token && m.startsWith("TokenCreated")) {
                            return true;
                        }
                        final String dest = t.getParam("Destination");
                        if (!m.startsWith("ChangesZone") || dest == null || !dest.contains("Battlefield") || selfBound(t)) {
                            continue;
                        }
                        final String origin = t.getParam("Origin");
                        if (origin != null && !origin.contains("Any") && (token || !origin.contains("Graveyard"))) {
                            continue;
                        }
                        if (!t.hasParam("ValidCard") || t.matchesValidParam("ValidCard", entering)) {
                            return true;
                        }
                    }
                } catch (RuntimeException e) {
                    Failures.fail("CombatSolver.entersWatched", e);
                    return true;
                }
            }
            return false;
        });
    }

    private static List<Card> blockersOf(List<Card[]> plan, Card a) {
        final List<Card> bl = new ArrayList<>();
        for (Card[] pr : plan) {
            if (pr[0].getId() == a.getId()) {
                bl.add(pr[1]);
            }
        }
        return bl;
    }

    /** "For each attacking [creature] you control": the attackers of this outcome its filter names (TriggerClass). */
    private static int attackingCount(Card host, List<Card> attackers) {
        try {
            for (forge.game.trigger.Trigger t : host.getTriggers()) {
                final String m = t.getMode() == null ? "" : t.getMode().name();
                if (!m.startsWith("Attacks")) {
                    continue;
                }
                final String spec = TriggerClass.attackingSpec(host, TriggerClass.lifeAmount(host, t));
                if (spec == null) {
                    continue;
                }
                int n = 0;
                for (Card a : attackers) {
                    n += a.isValid(spec, host.getController(), host, null) ? 1 : 0;
                }
                return n;
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.attackingCount", e);
        }
        return -1;
    }

    private Boolean gateWatcher(CombatOverlay o, Card host, TriggerClass.Result r, String why) {
        if (!trickMode) CombatRollout.GATE_WATCHER.incrementAndGet();
        if (!trickMode) SolverStats.WATCHER_GATES.merge(host.getName() + " {" + r.label() + "} (" + why + ")", 1L, Long::sum);
        o.rollReason = "watcher";
        if (CAUSES) o.rollCause = host.getName() + " {" + r.label() + "} (" + why + ")";
        return null;
    }

    /**
     * {events, early}: the life-gain events of {@code p} in this outcome, and 1 when one of them happens in the
     * first-strike damage step. Each lifelink source's combat damage in each step it deals damage is one event, and each
     * other gain is one: a death drain's gain per death it fires on, a carried trigger's gain. Null when a lifelinker's
     * steps depend on which of several blockers dies first, which this does not tell.
     */
    private int[] gainEvents(Combat combat, List<Card> attackers, List<Card[]> plan, Player p, CombatOverlay o,
                             List<Object[]> carried) {
        int ev = 0;
        boolean early = false;
        for (Object[] c : carried) {
            final Card host = (Card) c[0];
            for (TriggerClass.Effect e : ((TriggerClass.Result) c[1]).effects()) {
                final boolean gainNow = "GainLife".equals(e.api()) && e.amount() > 0
                        || "GainLifeAttacking".equals(e.api()) && attackingCount(host, attackers) > 0;
                if (gainNow && (e.who() == 0) == p.equals(host.getController())) {
                    ev++;
                }
            }
        }
        if (!o.gone.isEmpty()) {
            for (Object[] d : deathDrains()) {
                if (((int[]) d[2])[1] <= 0 || !p.equals(d[3])) {
                    continue;
                }
                for (Card x : o.goneCards()) {
                    try {
                        ev += ((forge.game.trigger.Trigger) d[1]).matchesValidParam("ValidCard", x) ? 1 : 0;
                    } catch (RuntimeException e) {
                        Failures.fail("CombatSolver.gainEvents", e);
                        return null;
                    }
                }
            }
        }
        for (Card a : attackers) {
            final List<Card> bl = new ArrayList<>();
            for (Card[] pr : plan) {
                if (pr[0].getId() == a.getId()) {
                    bl.add(pr[1]);
                }
            }
            boolean any = p.equals(a.getController()) && a.hasKeyword(Keyword.LIFELINK);
            for (Card b : bl) {
                any |= p.equals(b.getController()) && b.hasKeyword(Keyword.LIFELINK);
            }
            if (!any) {
                continue;
            }
            final boolean aFirst = a.hasFirstStrike() || a.hasDoubleStrike();
            boolean bFirst = false;
            for (Card b : bl) {
                bFirst |= b.hasFirstStrike() || b.hasDoubleStrike();
            }
            final int aPow = bl.isEmpty() ? unblocked(combat, a) : CardStats.damage(a);
            if (!aFirst && !bFirst) {
                // one damage step: every source deals its damage at once
                ev += p.equals(a.getController()) && a.hasKeyword(Keyword.LIFELINK) && aPow > 0 ? 1 : 0;
                for (Card b : bl) {
                    ev += p.equals(b.getController()) && b.hasKeyword(Keyword.LIFELINK) && CardStats.damage(b) > 0 ? 1 : 0;
                }
                continue;
            }
            // who dies to first-strike damage alone
            int firstAtA = 0;
            boolean dtAtA = false;
            for (Card b : bl) {
                if ((b.hasFirstStrike() || b.hasDoubleStrike()) && CardStats.damage(b) > 0) {
                    firstAtA += CardStats.damage(b);
                    dtAtA |= b.hasKeyword(Keyword.DEATHTOUCH);
                }
            }
            final boolean aDies1 = !a.hasKeyword(Keyword.INDESTRUCTIBLE) && !bl.isEmpty()
                    && (dtAtA || firstAtA >= Math.max(0, a.getNetToughness() - a.getDamage()));
            boolean allDie1 = false;
            if (aFirst && !bl.isEmpty() && aPow > 0) {
                int need = 0;
                boolean kills = true;
                for (Card b : bl) {
                    if (b.hasKeyword(Keyword.INDESTRUCTIBLE)) {
                        kills = false;
                    }
                    need += a.hasKeyword(Keyword.DEATHTOUCH) ? 1 : Math.max(0, b.getNetToughness() - b.getDamage());
                }
                allDie1 = kills && need <= aPow;
                if (!allDie1 && bl.size() > 1) {
                    return null;                           // some of several blockers die first: which ones is not told
                }
            }
            if (p.equals(a.getController()) && a.hasKeyword(Keyword.LIFELINK) && aPow > 0) {
                if (aFirst) {
                    ev++;
                    early = true;
                }
                final boolean target2 = bl.isEmpty() || a.hasKeyword(Keyword.TRAMPLE) || !allDie1;
                if ((a.hasDoubleStrike() || !aFirst) && !aDies1 && target2) {
                    ev++;
                }
            }
            for (Card b : bl) {
                if (!p.equals(b.getController()) || !b.hasKeyword(Keyword.LIFELINK) || CardStats.damage(b) <= 0) {
                    continue;
                }
                final boolean bf = b.hasFirstStrike() || b.hasDoubleStrike();
                if (bf) {
                    ev++;
                    early = true;
                }
                if ((b.hasDoubleStrike() || !bf) && !allDie1 && !aDies1) {
                    ev++;
                }
            }
        }
        return new int[]{ev, early ? 1 : 0};
    }

    private static boolean participates(Card c, List<Card> attackers, List<Card[]> plan) {
        for (Card a : attackers) {
            if (a.getId() == c.getId()) {
                return true;
            }
        }
        for (Card[] pr : plan) {
            if (pr[1].getId() == c.getId()) {
                return true;
            }
        }
        return false;
    }

    /**
     * {@code n} cards drawn by {@code p} on the overlay: placeholders from their library. The valuing seat's own are
     * encoded as the mean over its library (ZoneEncode.overlayDraws); the other seat's hand is hidden from it, so its
     * draws show as that hand's size (ZoneEncode reads it through the overlay). Both are in the memo key.
     */
    private static void drawOnto(CombatOverlay o, Player p, int n, boolean creature) {
        final List<Card> h = new ArrayList<>(o.hand.containsKey(p) ? o.hand.get(p) : p.getCardsIn(ZoneType.Hand));
        int k = 0;
        for (Card c : p.getCardsIn(ZoneType.Library)) {
            if (k >= n) {
                break;
            }
            if (h.contains(c)) {
                continue;
            }
            h.add(c);
            o.meanDrawn.add(c.getId());
            if (creature) {
                o.meanCreature.add(c.getId());
            }
            k++;
        }
        o.hand.put(p, h);
    }

    /**
     * Settle an outcome gated only by an attacker's own attack trigger from its attack's probe, when the probe is
     * SIMPLE (an attack's own triggers resolve once, before any block): +infinity for a response using a block the trigger forbids, the overlay's
     * value otherwise. Leaves it to be rolled when the probe could not run or was not simple.
     */
    private void resolveByProbe(CombatOverlay o) {
        if (!o.attackTriggerOnly || !declaringAttack || o.rollKey == null
                || rollMemo.containsKey(o.rollKey) || ctl == null || agent == null) {
            return;
        }
        final int bar = o.rollKey.indexOf('|', 2);
        final String ak = bar > 0 ? o.rollKey.substring(0, bar) : o.rollKey;
        final CombatRollout.AttackProbe pr = probeCache.computeIfAbsent(ak, k -> java.util.Optional.ofNullable(
                CombatRollout.probeAttack(ctl, agent, me, o.rollAttackers, defendingPlayerCached, k,
                        rollTargets.get(o.rollKey), o.rollPays, o.rollX, o.rollTrig))).orElse(null);
        if (pr != null && pr.ended != null) {
            if (pr.endedValue == null) {
                pr.endedValue = pr.ended instanceof Valuer.EncodedState es
                        ? agent.valuer().valuesOfEncoded(List.of(es))[0] : (Float) pr.ended;
            }
            SolverStats.PROBE_ENDED_SETTLED.incrementAndGet();
            rollMemo.put(o.rollKey, pr.endedValue);
            if (pr.board != null) {
                boardMemo.put(o.rollKey, pr.board);
            }
            probeSettled.add(o.rollKey);
            return;
        }
        if (pr == null || !pr.simple) {
            return;
        }
        for (Card[] pl : o.rollPlan) {
            final Set<Integer> ok = pr.legal.get(pl[0].getId());
            if (ok != null && !ok.contains(pl[1].getId())) {
                SolverStats.PROBE_RULED_OUT.incrementAndGet();
                rollMemo.put(o.rollKey, Float.POSITIVE_INFINITY);
                probeSettled.add(o.rollKey);
                return;
            }
        }
        SolverStats.PROBE_GATES_SKIPPED.incrementAndGet();
        rollMemo.put(o.rollKey, overlayValues(List.of(o))[0]);
        probeSettled.add(o.rollKey);
    }


    /**
     * Could any of these blockers regenerate out of the death Forge's band predicts for it -- the test the overlay
     * applies ({@link #applyRegeneration}: a shield up, or a regeneration its controller can pay for now)? The band
     * never regenerates, so a Troll or a Skeleton blocking with mana open reads as a chump when it is a free block.
     */
    private boolean mayRegenerate(List<Card> blockers) {
        for (Card c : blockers) {
            final Player ctl = c.getController();
            if (ctl == null || !LiveMemo.get(c, LiveMemo.SHIELDABLE, c::canBeShielded)) {
                continue;
            }
            if (c.getShieldCount() > 0) {
                return true;
            }
            if (regenMemo.computeIfAbsent(c.getId(), k -> forge.ai.ComputerUtil.canRegenerate(ctl, c))
                    && regenNowMemo.computeIfAbsent(c.getId(),
                    k -> payShields(c, 1, new ArrayList<>(), sourcesOf(ctl, Set.of())) != null)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Does blocking {@code a} stop one of its own triggers: one that fires on its dealing combat damage to a player (a
     * damage trigger not limited to non-combat damage, whose target may be a player) or on its going unblocked? Then a
     * block that throws a creature away still denies the trigger, and it is not judged a pointless throw. Any other
     * trigger -- on attacking, entering, landfall, dealing damage to a creature -- fires whether it is blocked or not
     * (or because it is), so it is no reason to block it at a loss.
     */
    private static boolean blockStopsTrigger(Card a) {
        for (forge.game.trigger.Trigger t : a.getTriggers()) {
            final forge.game.trigger.TriggerType m = t.getMode();
            if (m == forge.game.trigger.TriggerType.AttackerUnblocked
                    || m == forge.game.trigger.TriggerType.AttackerUnblockedOnce) {
                return true;
            }
            if (m == forge.game.trigger.TriggerType.DamageDone || m == forge.game.trigger.TriggerType.DamageDoneOnce
                    || m == forge.game.trigger.TriggerType.DamageDealtOnce) {
                if ("False".equalsIgnoreCase(t.getParam("CombatDamage"))) {
                    continue;
                }
                final String vt = t.getParam("ValidTarget");
                if (vt == null || vt.contains("Player") || vt.contains("Opponent") || vt.contains("You")) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * Is any of these blockers' death worth something to its controller -- a trigger on its going to the graveyard
     * (Dragon Egg's Dragon), persist, undying? Then chumping with it is a real answer, never pruned.
     */
    private static boolean deathWorthSomething(List<Card> blockers) {
        for (Card b : blockers) {
            if (b.hasKeyword(Keyword.PERSIST) || b.hasKeyword(Keyword.UNDYING)) {
                return true;
            }
            for (forge.game.trigger.Trigger t : b.getTriggers()) {
                if (t.getMode() != null && t.getMode().name().startsWith("ChangesZone")
                        && "Graveyard".equals(t.getParam("Destination"))) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * Disjoint groups of the defender's blockers that each EAT {@code a}: block it legally, kill it, none of them dies,
     * nothing gets through. Single eaters first; then blockers that survive {@code a} alone but do not kill it are
     * gathered, strongest first, into gangs that do (two 1/3s eat a 2/2). A blocker {@code a} could kill alone is in no
     * group, since the attacker picks where its damage goes.
     */
    private List<List<Card>> freeEatGroups(Combat combat, Card a, List<Card> oppBlockers) {
        final List<List<Card>> groups = new ArrayList<>();
        final List<Card> survivors = new ArrayList<>();
        final boolean single = blockableWith(a, 1, combat);
        for (Card b : oppBlockers) {
            if (!canBlockNow(a, b, combat)) {
                continue;
            }
            final Band bd = band(combat, a, List.of(b));
            if (!bd.deadBlockers.isEmpty()) {
                continue;
            }
            if (single && bd.aDies && bd.through == 0) {
                groups.add(List.of(b));
            } else if (!bd.aDies) {
                survivors.add(b);
            }
        }
        survivors.sort((x, y) -> Integer.compare(CardStats.damage(y), CardStats.damage(x)));
        List<Card> cur = new ArrayList<>();
        for (Card b : survivors) {
            cur.add(b);
            if (cur.size() >= 2 && blockableWith(a, cur.size(), combat)) {
                final Band g = band(combat, a, cur);
                if (g.aDies && g.deadBlockers.isEmpty() && g.through == 0) {
                    groups.add(cur);
                    cur = new ArrayList<>();
                }
            }
        }
        return groups;
    }

    /** Does any of these attackers have a trigger of its own that fires when it attacks? */
    private static boolean hasAttackTrigger(List<Card> atk) {
        for (Card a : atk) {
            for (forge.game.trigger.Trigger t : a.getTriggers()) {
                final String m = t.getMode() == null ? "" : t.getMode().name();
                if (m.startsWith("Attacks") || m.startsWith("AttackersDeclared")) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * Nothing to lose by attacking (a creature with nothing to lose attacks): stays a blocker or never is one, no trigger of its own,
     * and every creature of {@code opp} that could block it, together, deals less than lethal damage and none has
     * deathtouch.
     */
    private static boolean nothingToLose(Card s, Player opp) {
        if (!s.getTriggers().isEmpty()) {
            return false;
        }
        // without vigilance, attacking taps it: a tap ability (a mana ability too) is a use the attack takes away
        if (!s.hasKeyword(Keyword.VIGILANCE)) {
            for (forge.game.spellability.SpellAbility sa : s.getAllSpellAbilities()) {
                if (sa.isActivatedAbility() && sa.getPayCosts() != null && sa.getPayCosts().hasTapCost()) {
                    return false;
                }
            }
        }
        if (!s.hasKeyword(Keyword.VIGILANCE) && !s.hasKeyword("CARDNAME can't block.")) {
            return false;
        }
        if (s.hasKeyword(Keyword.INDESTRUCTIBLE)) {
            return true;
        }
        int dmg = 0;
        for (Card b : opp.getCreaturesInPlay()) {
            if (!canBlockNow(s, b)) {
                continue;
            }
            if (b.hasKeyword(Keyword.DEATHTOUCH)) {
                return false;
            }
            dmg += Math.max(0, CardStats.damage(b)) * (b.hasKeyword(Keyword.DOUBLE_STRIKE) ? 2 : 1);
        }
        return dmg < s.getNetToughness() - s.getDamage();
    }

    /** An instant-speed, non-tap activated ability that pumps this creature or puts +1/+1 counters on it. */
    private static boolean canPump(Card c) {
        try {
            for (forge.game.spellability.SpellAbility sa : c.getAllSpellAbilities()) {
                if (!sa.isActivatedAbility() || sa.isManaAbility() || sa.hasParam("SorcerySpeed")
                        || sa.hasParam("ActivationPhases") || sa.getPayCosts().hasTapCost()) {
                    continue;
                }
                final forge.game.ability.ApiType api = sa.getApi();
                if (api == forge.game.ability.ApiType.Pump && (sa.hasParam("NumAtt") || sa.hasParam("NumDef"))) {
                    return true;
                }
                if (api == forge.game.ability.ApiType.PutCounter && "P1P1".equals(sa.getParam("CounterType"))) {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.canPump", e);
            return true;
        }
        return false;
    }

    /** -Daz.combatrolldiag: notePart records each rolled part; read once, because notePart runs per combatant. */
    static final boolean ROLL_DIAG = AzFlags.on("combatrolldiag");

    private static void notePart(Card c, String role) {
        if (!CombatRollout.CONTROL && !ROLL_DIAG) {
            return;
        }
        for (forge.game.trigger.Trigger t : c.getTriggers()) {
            if (combatMode(t)) {
                CombatRollout.WATCHERS.merge("PART " + role + " " + c.getName() + " [" + t.getMode() + " o="
                        + t.getParam("Origin") + " d=" + t.getParam("Destination") + "]", 1L, Long::sum);
            }
        }
    }

    /** Per declaration: the gate's per-card answers (the board does not change within one declaration). */
    private final Map<Integer, Boolean> trigMemo;  // from the Live group (searchRoot)
    private final Map<Integer, Boolean> lordMemo;  // from the Live group (searchRoot)

    /** Per declaration: WHICH combat events some card watches on other cards (WATCH_* bits). Null until computed. */
    /**
     * For the report only: a dying card whose death trigger deals a fixed amount of damage (Goblin Arsonist) matters
     * a lot when that damage can finish something on the post-combat board, and little when it can only go face.
     * Labels the cause with which, so the two are measured apart.
     */
    private String pingContext(Card c, CombatOverlay o) {
        if (!CAUSES) {
            return "";
        }
        int n = 0;
        try {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                final String ex = t.getParam("Execute");
                final String sv = ex == null ? null : c.getSVar(ex);
                if (sv != null && sv.contains("DealDamage")) {
                    final java.util.regex.Matcher mm = java.util.regex.Pattern.compile("NumDmg\\$ *(\\d+)").matcher(sv);
                    if (mm.find()) {
                        n = Math.max(n, Integer.parseInt(mm.group(1)));
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.pingContext", e);
            return " [ping ?]";
        }
        if (n == 0) {
            return "";
        }
        for (Card x : me.getGame().getCardsIn(ZoneType.Battlefield)) {
            if (!x.isCreature() || x.equals(c) || o.gone.contains(x.getId())
                    || x.getController().equals(c.getController())) {
                continue;
            }
            final int dmg = o.damage.getOrDefault(x.getId(), x.getDamage());
            if (x.getNetToughness() - dmg <= n) {
                return " [ping kills]";
            }
        }
        for (Player p : me.getGame().getPlayers()) {
            if (!p.equals(c.getController()) && o.life.getOrDefault(p, p.getLife()) <= n) {
                return " [ping lethal]";
            }
        }
        return " [ping face only]";
    }

    private static final java.util.regex.Pattern API = java.util.regex.Pattern.compile("^\\s*(?:DB|AB|SP)\\$\\s*(\\w+)");
    private static final java.util.regex.Pattern SUB = java.util.regex.Pattern.compile("SubAbility\\$\\s*(\\w+)");

    /**
     * For the report only: the effect chain a trigger runs, read from the card script's SVars as text
     * ("DealDamage>GainLife"). Text, not Trigger.ensureAbility(), which would build and cache an ability on the
     * live card.
     */
    private static String effectChain(Card c, forge.game.trigger.Trigger t) {
        String name = t.getParam("Execute");
        final StringBuilder sb = new StringBuilder();
        for (int hop = 0; name != null && hop < 6; hop++) {
            final String sv = c.getSVar(name);
            if (sv == null || sv.isEmpty()) {
                break;
            }
            final java.util.regex.Matcher m = API.matcher(sv);
            sb.append(sb.length() == 0 ? "" : ">").append(m.find() ? m.group(1) : "?");
            final java.util.regex.Matcher sm = SUB.matcher(sv);
            name = sm.find() ? sm.group(1) : null;
        }
        return sb.length() == 0 ? "?" : sb.toString();
    }

    /** The mode:effect of each of this participant's combat-fireable triggers (firedTriggers' rules), for the report. */
    private static String effectsOf(Card c, boolean attacking, boolean dies) {
        if (!CAUSES) {
            return "";
        }
        final java.util.TreeSet<String> out = new java.util.TreeSet<>();
        try {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                if (!combatMode(t) || "True".equalsIgnoreCase(t.getParam("Alone"))) {
                    continue;
                }
                final String m = t.getMode() == null ? "" : t.getMode().name();
                if (("ChangesZone".equals(m) || "ChangesZoneAll".equals(m)) && !dies) {
                    continue;
                }
                if ((m.startsWith("Attacks") || m.startsWith("AttackersDeclared")) && !attacking) {
                    continue;
                }
                if (("Blocks".equals(m) || m.startsWith("BlockersDeclared")) && attacking) {
                    continue;
                }
                out.add(m + ":" + effectChain(c, t));
            }
            // an Aura's or Equipment's trigger about this card (attachedFires) is named with its card
            for (Card a : c.getAttachedCards()) {
                for (forge.game.trigger.Trigger t : a == null ? List.<forge.game.trigger.Trigger>of() : a.getTriggers()) {
                    if (boundToAttached(t)) {
                        out.add(a.getName() + " " + (t.getMode() == null ? "" : t.getMode().name()) + ":" + effectChain(a, t));
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.effectsOf", e);
            return " {?}";
        }
        return " {" + String.join(", ", out) + "}";
    }

    /** The mode:effect of each combat-mode trigger on a watching card, for the report. */
    private static String watcherEffects(Card c) {
        if (!CAUSES) {
            return "";
        }
        final java.util.TreeSet<String> out = new java.util.TreeSet<>();
        try {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                if (combatMode(t)) {
                    out.add((t.getMode() == null ? "" : t.getMode().name()) + ":" + effectChain(c, t));
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.watcherEffects", e);
            return " {?}";
        }
        return " {" + String.join(", ", out) + "}";
    }

    private Integer watchMask;
    /** The cards behind watchMask and boardWatcherAlone, named for the per-cause error report. */
    private String watchNames = "";
    private String aloneNames = "";

    // *** A WATCHER MATTERS ONLY TO THE OUTCOMES WHERE ITS EVENT HAPPENS. *** "Whenever a creature dies" cannot fire
    // in an outcome where nothing dies, so that outcome is exactly as the overlay predicts. Gating every outcome of
    // the declaration on the mere presence of a watcher sent most of them to the engine for nothing. A trigger whose
    // event cannot be read off the outcome (attack and block declarations, counters, anything unrecognised) keeps
    // gating every outcome.
    static final int WATCH_ALWAYS = 1;
    static final int WATCH_DEATH = 2;
    static final int WATCH_DAMAGE = 4;
    static final int WATCH_LIFE = 8;
    /** Life gained (LifeGained): fires only on a gain, which most combats do not have (lifelink aside). */
    static final int WATCH_GAIN = 16;
    /** Life lost (LifeLost): fires only on a loss. */
    static final int WATCH_LOSS = 32;
    /*
     * A board watcher whose combat trigger is "a creature you
     * control deals combat damage to a player: N +1/+1 counters on it" (TriggerClass.sourceCounters) is not a watcher:
     * the overlay puts the counters on each of its controller's attackers that deal damage to a player, after damage,
     * as it does a participant's own post-damage counters (a combat with first or double strike still goes to the
     * engine). -Daz.trigclassaudit rolls these outcomes anyway and records rolled minus overlay under the class.
     * Attack triggers do not gate a block declaration's outcomes (firedTriggers): they resolved before it.
     */
    /** Per declaration: {controller, N, card name} of each such watcher on the battlefield. */
    private final List<Object[]> srcCounters = new ArrayList<>();
    /**
     * Per declaration: {card, trigger, TriggerClass.watcherCarry} of each board watcher the overlay carries -- a death's
     * draw or creature dig, a life gain's counters (TriggerClass.watcherCarry). Each outcome gets the effects of the
     * events that happen in it (carryTriggers).
     */
    private final List<Object[]> watchCarry = new ArrayList<>();

    private static int watchClass(forge.game.trigger.Trigger t) {
        final String m = t.getMode() == null ? "" : t.getMode().name();
        if ("ChangesZone".equals(m) || "ChangesZoneAll".equals(m)) {
            return WATCH_DEATH;                          // combatMode admits only leaving the battlefield
        }
        if (m.startsWith("LifeGained")) {
            return WATCH_GAIN;
        }
        if (m.startsWith("LifeLost")) {
            return WATCH_LOSS;
        }
        if (m.startsWith("Life")) {
            return WATCH_LIFE;
        }
        if (m.startsWith("Damage")) {
            return WATCH_DAMAGE;
        }
        return WATCH_ALWAYS;
    }

    /** watchesOthers, as the WATCH_* classes of the triggers that make the card a watcher (0 = not a watcher). */
    private static int watchesOthersMask(Card c, Player attacking) {
        return watchesOthersMask(c, attacking, false);
    }

    /** {@code attacksDone}: a block declaration, whose attack triggers resolved before it (see firedTriggers). */
    private static int watchesOthersMask(Card c, Player attacking, boolean attacksDone) {
        return watchesOthersMask(c, attacking, attacksDone, null);
    }

    /**
     * {@link #watchesOthersMask}, a trigger whose firing the outcome can answer exactly ({@link #preciseWatch}) added to
     * {@code precise} as {card, trigger} instead of its coarse class; null: every trigger by its class, as before.
     */
    private static int watchesOthersMask(Card c, Player attacking, boolean attacksDone, List<Object[]> precise) {
        int m = 0;
        try {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                if (!combatMode(t) || "True".equalsIgnoreCase(t.getParam("Alone"))) {
                    continue;
                }
                final String tm = t.getMode() == null ? "" : t.getMode().name();
                if (attacksDone && (tm.startsWith("Attacks") || tm.startsWith("AttackersDeclared"))) {
                    continue;
                }
                if (!firesForAttacker(t, c, attacking)) {
                    continue;
                }
                if (TriggerClass.watcherCarry(c, t) != null) {
                    continue;                              // carried by the overlay (carryTriggers, watchCarry)
                }
                if (t.getMode() != null && t.getMode().name().startsWith("Life")) {
                    if (precise != null && preciseWatch(t)) {
                        precise.add(new Object[]{c, t});
                    } else {
                        m |= watchClass(t);
                    }
                    continue;
                }
                if (TriggerClass.sourceCounters(c, t) > 0) {
                    continue;                              // carried by the overlay (carryTriggers)
                }
                if (Lethal.freeDrain(c, t) != null) {
                    continue;                              // carried by the overlay (applyDeathDrains)
                }
                if ("DamageDone".equals(tm) && "False".equals(t.getParam("CombatDamage"))
                        && !noncombatDamageModelled(c.getGame())) {
                    continue;                              // noncombat damage only: combat cannot fire it
                }
                if (!selfBound(t)) {
                    // the same triggers the class gate took, matched by their own event where the outcome answers it
                    if (precise != null && preciseWatch(t)) {
                        precise.add(new Object[]{c, t});
                    } else {
                        m |= watchClass(t);
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.watchesOthersMask", e);
            return WATCH_ALWAYS;
        }
        return m;
    }

    /**
     * *** AN ATTACK TRIGGER KEYED ON WHO ATTACKS CANNOT FIRE ON THE OTHER PLAYER'S ATTACK. *** "Whenever you attack"
     * (AttackingPlayer$ You: Military Intelligence) and "whenever a creature you control attacks" (ValidCard ...YouCtrl)
     * fire only when the watcher's controller is the attacker; the OppCtrl forms only when it is not. Blocks the
     * same way. Exact by the script, so a defender's "you attack" card no longer sends every outcome to the engine.
     */
    private static boolean firesForAttacker(forge.game.trigger.Trigger t, Card c, Player attacking) {
        final String m = t.getMode() == null ? "" : t.getMode().name();
        final boolean atk = m.startsWith("Attacks") || m.startsWith("AttackersDeclared");
        final boolean blk = "Blocks".equals(m) || m.startsWith("BlockersDeclared");
        if (!atk && !blk) {
            return true;
        }
        final boolean mine = c.getController() != null && c.getController().equals(attacking);
        final String ap = t.hasParam("AttackingPlayer") ? t.getParam("AttackingPlayer") : null;
        if (atk && ap != null) {
            if (ap.trim().equals("You") && !mine) {
                return false;
            }
            if ((ap.trim().equals("Opponent") || ap.trim().startsWith("Player.Opponent")) && mine) {
                return false;
            }
        }
        final String valid = t.hasParam("ValidCard") ? t.getParam("ValidCard")
                : t.hasParam("ValidAttackers") ? t.getParam("ValidAttackers")
                : t.hasParam("ValidBlockers") ? t.getParam("ValidBlockers") : null;
        if (valid != null && !valid.contains(",")) {
            // the creatures named are the attacker's (attack modes) or the defender's (block modes)
            final boolean ownersSide = atk ? mine : !mine;
            if (valid.contains("YouCtrl") && !ownersSide) {
                return false;
            }
            if (valid.contains("OppCtrl") && ownersSide) {
                return false;
            }
        }
        return true;
    }

    /**
     * Whether the overlay can deal noncombat damage on this board: a battlefield trigger it models as damage to a player
     * (TriggerClass DamageYou). Only then can a noncombat-damage watcher fire inside an overlay outcome.
     */
    private static boolean noncombatDamageModelled(Game g) {
        for (Card c : g.getCardsIn(ZoneType.Battlefield)) {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                final TriggerClass.Result r = TriggerClass.classify(c, t);
                if (r != null && r.kind() == TriggerClass.Kind.MODEL) {
                    for (TriggerClass.Effect e : r.effects()) {
                        if ("DamageYou".equals(e.api())) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    /** Does this outcome contain an event some board watcher is waiting for? */
    private boolean watchedEventHappens(CombatOverlay o, List<Card> attackers) {
        for (Object[] pw : watches) {
            if (preciseFires((Card) pw[0], (forge.game.trigger.Trigger) pw[1], o, attackers)) {
                return true;
            }
        }
        final int m = watchMask;
        if (m == 0) {
            if (!watches.isEmpty()) {
                SolverStats.WATCH_PRECISE_SKIPPED.incrementAndGet();
            }
            return false;
        }
        if ((m & WATCH_ALWAYS) != 0) {
            return true;
        }
        final boolean death = !o.gone.isEmpty();
        boolean lifeChange = false;
        boolean gain = false;
        boolean loss = false;
        for (Map.Entry<Player, Integer> e : o.life.entrySet()) {
            lifeChange |= e.getValue() != e.getKey().getLife();
            gain |= e.getValue() > e.getKey().getLife();
            loss |= e.getValue() < e.getKey().getLife();
        }
        final boolean damage = death || lifeChange || !o.damage.isEmpty();
        if (((m & WATCH_DEATH) != 0 && death) || ((m & WATCH_LIFE) != 0 && lifeChange)
                || ((m & WATCH_GAIN) != 0 && gain) || ((m & WATCH_LOSS) != 0 && loss)
                || ((m & WATCH_DAMAGE) != 0 && damage)) {
            return true;
        }
        SolverStats.WATCH_SKIPPED.incrementAndGet();
        return false;
    }
    /** Per declaration: our hand's burn (Lethal.handBurns), read once; null until read. */
    private List<Lethal.HandBurn> handBurns;
    /** Per declaration: whether the burn reaches a life with these sources spent ("life|tapped ids"). */
    private final Map<String, Boolean> burnReachMemo = new HashMap<>();

    /**
     * Does our hand's burn take an opponent at {@code life} to 0 in our second main phase, paid from the sources outcome
     * {@code o} leaves untapped (Lethal.burnFinishes)? Mana floating now is gone by then (afterBlocks).
     */
    private boolean burnReaches(int life, CombatOverlay o) {
        if (handBurns == null) {
            handBurns = Lethal.handBurns(me);
        }
        if (handBurns.isEmpty()) {
            return false;
        }
        final java.util.TreeSet<Integer> spent = new java.util.TreeSet<>();
        for (Map.Entry<Integer, Boolean> e : o.tapped.entrySet()) {
            if (e.getValue()) {
                spent.add(e.getKey());
            }
        }
        return burnReachMemo.computeIfAbsent(life + "|" + spent, k -> afterBlocks(
                () -> Lethal.burnFinishes(handBurns, life, CombatTricks.sources(me, spent))));
    }

    /** Per declaration: an "attacks alone" watcher (exalted) -- relevant only to a one-creature attack. */
    private boolean boardWatcherAlone;

    /**
     * *** A WATCHER IS SENT TO THE ENGINE ONLY WHEN ITS OWN EVENT HAPPENS. *** Per declaration, the board's triggers whose
     * firing an outcome answers exactly ({@link #preciseWatch}), as {card, trigger}: tested one by one against each
     * outcome by Forge's own Valid tests ({@link #preciseFires}) instead of by their class. By class, "whenever you gain
     * life" fired on the opponent's lifelink, "whenever you attack with three or more" and "whenever counters are put on
     * another creature you control" on every outcome of every attack.
     */
    private final List<Object[]> watches = new ArrayList<>();
    /** A precise watch reads a loss of life (the carried DamageYou check asks whether one is watched at all). */
    private boolean lossWatched;

    /**
     * Can an outcome answer exactly whether {@code t} fires? Life gained or lost (by the players its ValidPlayer names),
     * a creature leaving the battlefield (the cards its ValidCard names, to the zone its Destination names), +1/+1
     * counters put on a card (its ValidCard), and attackers declared in a number (ValidAttackersAmount). Any other
     * mode, or a parameter these do not read, stays with its class.
     */
    static boolean preciseWatch(forge.game.trigger.Trigger t) {
        final String m = t.getMode() == null ? "" : t.getMode().name();
        switch (m) {
            case "LifeGained", "LifeLost" -> {
                return true;
            }
            case "ChangesZone" -> {
                return "Battlefield".equals(t.getParam("Origin")) && t.hasParam("ValidCard")
                        && (!t.hasParam("Destination") || PRECISE_DEST.contains(t.getParam("Destination")));
            }
            case "CounterAdded", "CounterAddedOnce" -> {
                return "P1P1".equals(t.getParam("CounterType")) && t.hasParam("ValidCard");
            }
            case "AttackersDeclared" -> {
                // no amount: it fires on any attack its kind of creature is in
                return !t.hasParam("ValidAttackersAmount") || amountTest(t.getParam("ValidAttackersAmount")) != null;
            }
            default -> {
                return false;
            }
        }
    }

    private static final java.util.Set<String> PRECISE_DEST = java.util.Set.of("Graveyard", "Exile", "Hand", "Any");

    /** "GE3" as {op, n}; null when it is not that shape. */
    private static String[] amountTest(String s) {
        if (s == null || s.length() < 3) {
            return null;
        }
        final String op = s.substring(0, 2);
        if (!java.util.Set.of("GE", "GT", "LE", "LT", "EQ", "NE").contains(op)) {
            return null;
        }
        try {
            Integer.parseInt(s.substring(2));
        } catch (NumberFormatException e) {
            return null;
        }
        return new String[]{op, s.substring(2)};
    }

    /** Does {@code host}'s {@code t} ({@link #preciseWatch}) fire on outcome {@code o} of attacking with {@code attackers}? */
    private boolean preciseFires(Card host, forge.game.trigger.Trigger t, CombatOverlay o, List<Card> attackers) {
        try {
            final String m = t.getMode().name();
            switch (m) {
                case "LifeGained", "LifeLost" -> {
                    final boolean gain = "LifeGained".equals(m);
                    for (Map.Entry<Player, Integer> e : o.life.entrySet()) {
                        final int d = e.getValue() - e.getKey().getLife();
                        if ((gain ? d > 0 : d < 0)
                                && (!t.hasParam("ValidPlayer") || t.matchesValidParam("ValidPlayer", e.getKey()))) {
                            return true;
                        }
                    }
                    return false;
                }
                case "ChangesZone" -> {
                    final String dest = t.hasParam("Destination") ? t.getParam("Destination") : "Any";
                    for (Card c : o.goneCards()) {
                        final boolean toHand = o.bounced.contains(c.getId());
                        final boolean toExile = o.exiledFromPlay.contains(c.getId());
                        final boolean there = switch (dest) {
                            case "Graveyard" -> !toHand && !toExile;
                            case "Hand" -> toHand;
                            case "Exile" -> toExile;
                            default -> true;
                        };
                        if (there && t.matchesValidParam("ValidCard", c)) {
                            return true;
                        }
                    }
                    return false;
                }
                case "CounterAdded", "CounterAddedOnce" -> {
                    for (Map.Entry<Integer, Integer> e : o.counters.entrySet()) {
                        final Card c = e.getValue() > 0 ? host.getGame().findById(e.getKey()) : null;
                        if (c != null && t.matchesValidParam("ValidCard", c)) {
                            return true;
                        }
                    }
                    return false;
                }
                case "AttackersDeclared" -> {
                    final HostPump hp = declaringAttack && currentTrig.containsKey(host) ? hostPump(host) : null;
                    if (hp != null && hp.t() == t) {
                        return false;                      // aimed by the option, in its target's predictions
                    }
                    int n = 0;
                    for (Card a : attackers) {
                        n += !t.hasParam("ValidAttackers") || t.matchesValidParam("ValidAttackers", a) ? 1 : 0;
                    }
                    if (!t.hasParam("ValidAttackersAmount")) {
                        return n > 0;
                    }
                    final String[] at = amountTest(t.getParam("ValidAttackersAmount"));
                    return forge.util.Expressions.compare(n, at[0], Integer.parseInt(at[1]));
                }
                default -> {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.preciseFires", e);
            return true;                                   // unreadable: the engine answers, as a coarse watcher would
        }
    }

    /** An "attacks alone" trigger (exalted): it fires only when exactly one creature attacks. */
    private static boolean watchesAlone(Card c) {
        try {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                if (combatMode(t) && "True".equalsIgnoreCase(t.getParam("Alone"))) {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.watchesAlone", e);
            return true;
        }
        return false;
    }

    /**
     * Trigger modes combat cannot fire, by NAME (compared as strings, so a mode this Forge version lacks is not a
     * compile error). ChangesZone is handled separately: an ETB trigger cannot fire in combat, a dies trigger can.
     */
    private static final Set<String> NON_COMBAT_MODES = Set.of("Phase", "SpellCast", "SpellCastOrCopy",
            "SpellAbilityCast", "SpellAbilityCopy", "Drawn", "LandPlayed", "Discarded", "Cycled", "Scry", "Surveil",
            "Shuffled", "NewGame", "TurnBegin", "Championed", "Transformed", "TurnFaceUp", "Explored", "Crewed",
            "Abilityactivated", "AbilityCast", "Countered", "Mutates", "BecomesTarget", "BecomesTargetOnce",
            // monstrosity is an activated ability: the engine's combat never makes a creature monstrous
            "BecomeMonstrous");

    private static boolean combatMode(forge.game.trigger.Trigger t) {
        final String m = t.getMode() == null ? "" : t.getMode().name();
        if (NON_COMBAT_MODES.contains(m)) {
            return false;
        }
        if ("ChangesZone".equals(m) || "ChangesZoneAll".equals(m)) {
            // Leaving the battlefield (dies, exiled) can happen in combat; entering it cannot. A trigger with no
            // origin fires from anywhere, so it is combat-relevant unless its destination is the battlefield.
            final String origin = t.getParam("Origin");
            if (origin != null) {
                return origin.contains("Battlefield");
            }
            final String dest = t.getParam("Destination");
            return dest == null || !dest.contains("Battlefield");
        }
        return true;
    }

    /**
     * Does any trigger this outcome fires on this card need the engine? A trigger whose effects the overlay carries
     * (TriggerClass NONE or MODEL) does not; an unreadable card does. Which triggers THIS outcome can fire, by the card's
     * role in it, is {@link #firedTriggers}.
     */
    private static boolean engineTrigger(Card c, boolean attacking, boolean dies, boolean canHitPlayer) {
        return engineTrigger(c, attacking, dies, canHitPlayer, false);
    }

    private static boolean engineTrigger(Card c, boolean attacking, boolean dies, boolean canHitPlayer,
                                         boolean attacksDone) {
        final List<forge.game.trigger.Trigger> fired = firedTriggers(c, attacking, dies, canHitPlayer, attacksDone);
        if (fired == null) {
            return true;
        }
        for (forge.game.trigger.Trigger t : fired) {
            if (TriggerClass.classify(c, t).kind() == TriggerClass.Kind.ENGINE) {
                return true;
            }
        }
        return attachedFires(c, attacking, dies, canHitPlayer, attacksDone);
    }

    /**
     * *** WHAT IS ATTACHED TO A PARTICIPANT WATCHES IT. *** An Aura or Equipment's trigger about the creature it is
     * attached to (AttachedBy, EnchantedBy, EquippedBy: Brink of Disaster destroying its creature as it taps) fires
     * only when that creature takes part, so the board watcher scan leaves it to the participant gate (selfBound) --
     * which reads the participant's own triggers, and must read these too, or the overlay plays the attack as if the
     * Aura were not there. Always the engine's: the trigger classes model an effect on the trigger's own card, and
     * this trigger's card is the attachment, not the participant. True when one fires in this outcome, or an
     * attachment is unreadable.
     */
    private static boolean attachedFires(Card c, boolean attacking, boolean dies, boolean canHitPlayer,
                                         boolean attacksDone) {
        try {
            for (Card a : c.getAttachedCards()) {
                if (a == null) {
                    continue;
                }
                for (forge.game.trigger.Trigger t : a.getTriggers()) {
                    if (boundToAttached(t) && fires(a, t, attacking, dies, canHitPlayer, attacksDone)) {
                        return true;
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.attachedFires", e);
            return true;
        }
        return false;
    }

    /** The trigger names the card its host is attached to, in some role (the attachment forms of selfBound). */
    private static boolean boundToAttached(forge.game.trigger.Trigger t) {
        for (String role : new String[]{"ValidCard", "ValidSource", "ValidTarget", "ValidBlocker", "ValidAttacker",
                "ValidBlocked"}) {
            final String v = t.getParam(role);
            if (v != null && (v.contains("EnchantedBy") || v.contains("EquippedBy") || v.contains("AttachedBy"))) {
                return true;
            }
        }
        return false;
    }

    /** The overlay-carried results of the triggers this outcome fires on this card (none need the engine). */
    private static List<TriggerClass.Result> carriedTriggers(Card c, boolean attacking, boolean dies, boolean canHitPlayer) {
        return carriedTriggers(c, attacking, dies, canHitPlayer, false);
    }

    private static List<TriggerClass.Result> carriedTriggers(Card c, boolean attacking, boolean dies, boolean canHitPlayer,
                                                             boolean attacksDone) {
        final List<TriggerClass.Result> out = new ArrayList<>();
        final List<forge.game.trigger.Trigger> fired = firedTriggers(c, attacking, dies, canHitPlayer, attacksDone);
        for (forge.game.trigger.Trigger t : fired == null ? List.<forge.game.trigger.Trigger>of() : fired) {
            out.add(TriggerClass.classify(c, t));
        }
        return out;
    }

    private static List<forge.game.trigger.Trigger> firedTriggers(Card c, boolean attacking, boolean dies,
                                                                  boolean canHitPlayer) {
        return firedTriggers(c, attacking, dies, canHitPlayer, false);
    }

    /**
     * The combat triggers this outcome can fire on this card, by its role in it; null when the card is unreadable.
     * {@code attacksDone}: the outcome is of a BLOCK declaration, so the attackers were declared and
     * their attack triggers resolved before it -- their effects are on the live board the overlay reads, and no
     * outcome of the blocks fires them again.
     */
    private static List<forge.game.trigger.Trigger> firedTriggers(Card c, boolean attacking, boolean dies,
                                                                  boolean canHitPlayer, boolean attacksDone) {
        final List<forge.game.trigger.Trigger> fired = new ArrayList<>();
        try {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                if (fires(c, t, attacking, dies, canHitPlayer, attacksDone)) {
                    fired.add(t);
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.firedTriggers", e);
            return null;
        }
        return fired;
    }

    /**
     * Can this outcome fire trigger {@code t} of card {@code host}, by the role of the card the trigger is about
     * ({@code attacking}, {@code dies}, {@code canHitPlayer}, {@code attacksDone} as {@link #firedTriggers} reads them)?
     */
    private static boolean fires(Card host, forge.game.trigger.Trigger t, boolean attacking, boolean dies,
                                 boolean canHitPlayer, boolean attacksDone) {
        if (!combatMode(t) || "True".equalsIgnoreCase(t.getParam("Alone"))) {
            return false;
        }
        if (!selfBound(t) && !boundToAttached(t)) {
            // *** A PARTICIPANT'S TRIGGER ABOUT OTHER CARDS IS A BOARD WATCHER'S. *** "Whenever another creature you
            // control dies" does not fire on its own card's role in the combat; the board watcher gate reads every
            // card on the battlefield, participants included, by the event itself (watchesOthersMask), and carries the
            // ones the overlay models (carryWatchers). Read here too, it sent every outcome its card took part in.
            return false;
        }
        final String m = t.getMode() == null ? "" : t.getMode().name();
        // *** COMBAT DAMAGE TO A PLAYER NEEDS A PATH TO THE PLAYER. *** A saboteur trigger (Scroll Thief)
        // fires only on its own combat damage to a player, which a blocker never deals and a blocked
        // attacker deals only with trample. Exact by the rules, so such an outcome needs no engine for it.
        // Life gained / lost is a PLAYER's event, not this card's: the board watcher gate (watchesOthersMask
        // admits every Life* trigger on the battlefield) already sends exactly the outcomes whose life totals
        // move the right way. Counted here too, it gated every outcome this card merely takes part in.
        if (m.startsWith("Life")) {
            return false;
        }
        if (m.startsWith("CounterAdded")) {
            // fired by the counters the outcome puts on its card, all known only after the carried effects
            // (carryTriggers' counter pass), not by the card's role in the combat
            return false;
        }
        if (!canHitPlayer && m.startsWith("DamageDone") && "True".equalsIgnoreCase(t.getParam("CombatDamage"))
                && playerOnly(t.getParam("ValidTarget")) && selfOnly(t.getParam("ValidSource"))) {
            return false;
        }
        if ("ChangesZone".equals(m) || "ChangesZoneAll".equals(m)) {
            return dies && Lethal.freeDrain(host, t) == null;   // a free death drain is in the outcome's life
        }
        if (m.startsWith("Attacks") || m.startsWith("AttackersDeclared")) {
            return attacking && !attacksDone;
        }
        if ("Blocks".equals(m) || m.startsWith("BlockersDeclared")) {
            return !attacking;
        }
        return true;
    }

    /**
     * *** EVERY OUTCOME'S LIFE TOTALS CARRY THE DEATH DRAINS. *** Left to an engine roll, a death outcome could be
     * skipped by the roll-forward's cap and value bounds and valued without its drains, so an attack into a Blood
     * Artist board at low life would look safe. Every free death drain on the battlefield (Lethal.freeDrain, either side, a dying one included -- it sees the deaths it dies
     * with) takes its life for every creature this outcome kills that it watches; such triggers then send nothing to
     * the engine (firedTriggers, watchesOthersMask), so none is counted twice.
     */

    /**
     * The battlefield's free death drains, {host, trigger, {loss, gain}, controller, opponent}, found once per
     * declaration: the real board does not change while one solver values its outcomes (they are overlays), and
     * scanning every trigger on the board for every outcome that kills something cost more than the outcome itself.
     */
    private List<Object[]> deathDrains;

    private List<Object[]> deathDrains() {
        if (deathDrains != null) {
            return deathDrains;
        }
        deathDrains = new ArrayList<>();
        for (Card host : me.getGame().getCardsIn(ZoneType.Battlefield)) {
            final List<forge.game.trigger.Trigger> ts;
            try {
                ts = new ArrayList<>(host.getTriggers());
            } catch (RuntimeException e) {
                Failures.fail("CombatSolver.deathDrains", e);
                continue;
            }
            for (forge.game.trigger.Trigger t : ts) {
                final int[] dr = Lethal.freeDrain(host, t);
                if (dr == null) {
                    continue;
                }
                final Player ctl = host.getController();
                Player opp = null;
                for (Player p : me.getGame().getPlayers()) {
                    if (!p.equals(ctl)) {
                        opp = p;
                    }
                }
                if (opp != null) {
                    deathDrains.add(new Object[]{host, t, dr, ctl, opp});
                }
            }
        }
        return deathDrains;
    }

    private void applyDeathDrains(CombatOverlay o) {
        if (o.gone.isEmpty()) {
            return;
        }
        final List<Object[]> drains = deathDrains();
        if (drains.isEmpty()) {
            return;
        }
        final java.util.Collection<Card> dead = o.goneCards();
        for (Object[] d : drains) {
            final forge.game.trigger.Trigger t = (forge.game.trigger.Trigger) d[1];
            final int[] dr = (int[]) d[2];
            final Player ctl = (Player) d[3];
            final Player opp = (Player) d[4];
            for (Card x : dead) {
                boolean fires;
                try {
                    fires = t.matchesValidParam("ValidCard", x);
                } catch (RuntimeException e) {
                    Failures.fail("CombatSolver.applyDeathDrains", e);
                    fires = false;
                }
                if (!fires) {
                    continue;
                }
                o.life.put(opp, o.life.getOrDefault(opp, opp.getLife()) - dr[0]);
                if (dr[1] != 0) {
                    o.life.put(ctl, o.life.getOrDefault(ctl, ctl.getLife()) + dr[1]);
                }
                SolverStats.DEATH_DRAIN_LIFE.addAndGet(dr[0]);
            }
        }
    }

    /** Every alternative of a ValidTarget is a player ("Player", "Opponent", "Player.Opponent", ...). */
    private static boolean playerOnly(String valid) {
        if (valid == null || valid.isEmpty()) {
            return false;
        }
        for (String alt : valid.split(",")) {
            final String a = alt.trim();
            if (!(a.startsWith("Player") || a.startsWith("Opponent") || a.equals("You"))) {
                return false;
            }
        }
        return true;
    }

    /** The trigger is about this card's own damage (ValidSource Card.Self), not any source's. */
    private static boolean selfOnly(String valid) {
        return valid != null && valid.trim().equals("Card.Self");
    }

    /**
     * *** A TRIGGER THAT NAMES ITS OWN CARD IN ANY ROLE FIRES ONLY WHEN THAT CARD TAKES PART. *** "Whenever this
     * blocks" (ValidBlocker$ Card.Self), "whenever this is dealt damage" (ValidTarget$ Card.Self), "whenever this
     * attacks or deals damage" (ValidCard / ValidSource): the card is one of the event's objects, so the trigger can fire
     * only in an outcome where it is an attacker, a blocker or dealt/dealing damage -- which the participant gate
     * already judges, an attachment's trigger about its creature among them ({@link #attachedFires}). Reading only
     * ValidCard and ValidSource would count the others as watchers of the whole board.
     */
    private static boolean selfBound(forge.game.trigger.Trigger t) {
        for (String role : new String[]{"ValidCard", "ValidSource", "ValidTarget", "ValidBlocker", "ValidAttacker",
                "ValidBlocked"}) {
            final String v = t.getParam(role);
            if (v != null && (v.contains("Self") || v.contains("EnchantedBy") || v.contains("EquippedBy")
                    || v.contains("AttachedBy") || v.contains("DamagedBy"))) {
                return true;
            }
        }
        return false;
    }

    /** A combat-fireable trigger on this card about OTHER cards (no "Self" in whose event it is). */
    private static boolean watchesOthers(Card c) {
        try {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                if (!combatMode(t) || "True".equalsIgnoreCase(t.getParam("Alone"))) {
                    continue;                                // exalted-style: see watchesAlone
                }
                // Keyed on a PLAYER, not a card (Sanguine Bond: whenever you gain life): combat life changes fire it.
                if (t.getMode() != null && t.getMode().name().startsWith("Life")) {
                    return true;
                }
                // Bound to this card in some role (selfBound): only a participant, which engineTrigger covers. No card
                // filter at all (Path of Bravery: whenever creatures you control attack) watches the whole combat.
                if (!selfBound(t)) {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.watchesOthers", e);
            return true;
        }
        return false;
    }

    /**
     * Its leaving the battlefield ends an effect on another card, which the overlay cannot show: an effect "for as long as"
     * it is on the battlefield (Awakener Druid's animated Forest: Forge registers its end as a leaves-play command), or a
     * card exiled until it leaves (Banisher Priest's). An outcome killing it goes to the engine, as a dying lord's does.
     */
    private static boolean endsEffectsOnLeaving(Card c) {
        return !c.getLeavesPlayCommands().isEmpty() || !c.getUntilLeavesBattlefield().isEmpty();
    }

    /**
     * An effect card's clean-up trigger (Forge's ExileOnMoved: "when the card this effect remembers leaves, exile this
     * effect"): its only effect is the effect card leaving the command zone, which changes no card the board shows.
     */
    private static boolean exilesOwnEffect(Card c, forge.game.trigger.Trigger t) {
        if (c.getZone() == null || !c.getZone().is(ZoneType.Command)) {
            return false;
        }
        try {
            forge.game.spellability.SpellAbility sa = t.getOverridingAbility();
            if (sa == null && t.hasParam("Execute")) {
                sa = forge.game.ability.AbilityFactory.getAbility(c.getSVar(t.getParam("Execute")), c);
            }
            if (sa == null) {
                return false;
            }
            // every link of its chain is the effect card's own bookkeeping: exiling itself from the command zone, or
            // forgetting the card it remembered (a condition on either only decides whether the bookkeeping happens)
            for (forge.game.spellability.SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                final boolean exileSelf = x.getApi() == forge.game.ability.ApiType.ChangeZone
                        && "Self".equals(x.getParam("Defined")) && "Command".equals(x.getParam("Origin"))
                        && "Exile".equals(x.getParam("Destination"));
                final boolean forget = x.getApi() == forge.game.ability.ApiType.Pump && x.hasParam("ForgetObjects")
                        && !x.hasParam("NumAtt") && !x.hasParam("NumDef") && !x.hasParam("KW") && !x.hasParam("Defined");
                if (!exileSelf && !forget) {
                    return false;
                }
            }
            return true;
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.exilesOwnEffect", e);
            return false;
        }
    }

    /** A trigger's effect as script text: its Execute SVar, or its overriding ability's (an effect card's). */
    private static String effectText(Card c, forge.game.trigger.Trigger t) {
        try {
            final forge.game.spellability.SpellAbility over = t.getOverridingAbility();
            if (over != null) {
                final StringBuilder b = new StringBuilder("DB$ ").append(over.getApi() == null ? "?" : over.getApi().name());
                over.getMapParams().forEach((k, v) -> {
                    if (!"DB".equals(k) && !"AB".equals(k) && !"SP".equals(k)) {
                        b.append(" | ").append(k).append("$ ").append(v);
                    }
                });
                if (over.getSubAbility() != null) {
                    b.append(" | SubAbility$ ?");
                }
                return b.toString();
            }
            final String sv = t.hasParam("Execute") ? c.getSVar(t.getParam("Execute")) : null;
            return sv == null ? "" : sv;
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.effectText", e);
            return "";
        }
    }

    /** Params of a continuous static that change a card in ways other than its power and toughness. */
    private static final Set<String> NON_PT_PARAMS = Set.of("AddKeyword", "AddHiddenKeyword", "AddAbility",
            "AddTrigger", "AddStaticAbility", "AddReplacementEffects", "AddSVar", "RemoveKeyword", "RemoveAllAbilities",
            "SetPower", "SetToughness", "AddType", "RemoveType", "RemoveCardTypes", "RemoveSubTypes", "AddColor",
            "SetColor", "GainControl", "CharacteristicDefining", "MayPlay", "GainTextOf", "AddAllCreatureTypes",
            "RemoveCreatureTypes", "CantBlockBy", "AffectedDefined", "Goad", "IsCommander", "SetMaxHandSize",
            "AddMaxHandSize", "RaiseMaxHandSize");

    /**
     * *** A DEAD LORD'S SURVIVORS LOSE WHAT IT GAVE THEM. *** The board after combat no longer has {@code lord}'s
     * continuous statics. Each surviving card one of them affects loses its fixed power and toughness bonus
     * ({@link CombatOverlay#lordLoss}) and every keyword whose only grant was that static ({@link CombatOverlay#lostKw},
     * read through Forge's own record of which static granted a keyword, so a static not in force now -- "during your
     * turn" -- took nothing). A survivor whose marked damage the lower toughness makes lethal dies ({@code killed}),
     * as the state-based action would. The lord gave its bonus through the whole combat unless first-strike damage
     * killed it, which is checked. Null when carried; otherwise why the engine must resolve it: a static giving
     * anything else (an ability, a type, a hidden keyword, a variable bonus), a lord dead before the regular damage
     * step, a token dying to the loss.
     */
    private String lordLoss(CombatOverlay o, Card lord, Combat combat, List<Card> attackers, List<Card[]> plan,
                            List<Card> killed, Set<Integer> fsBuilt, Map<Card, int[]> between,
                            Map<Card, List<String>> kwBetween) {
        final Map<Integer, int[]> add = new HashMap<>();
        final Map<Integer, Set<forge.game.keyword.Keyword>> kwLost = new HashMap<>();
        final Map<Integer, Card> byId = new HashMap<>();
        // what it gave the creatures of this combat, those this outcome kills included: a lord dead in the first-strike
        // step takes it from them for the regular step
        final Set<Integer> parts = new HashSet<>();
        for (Card c : participants(combat, plan)) {
            parts.add(c.getId());
        }
        final Map<Card, int[]> fight = new HashMap<>();
        final Map<Integer, Set<forge.game.keyword.Keyword>> fightKw = new HashMap<>();
        try {
            for (forge.game.staticability.StaticAbility st : lord.getStaticAbilities()) {
                if (!"Continuous".equals(st.getParam("Mode"))) {
                    continue;
                }
                final String zone = st.getParam("AffectedZone");
                if (zone != null && !zone.contains("Battlefield")) {
                    continue;
                }
                final String aff = st.getParam("Affected");
                if (aff == null || aff.contains("Self") || aff.contains("EnchantedBy") || aff.contains("EquippedBy")
                        || aff.contains("AttachedBy")) {
                    continue;
                }
                boolean other = false;
                for (String k : NON_PT_PARAMS) {
                    other |= !"AddKeyword".equals(k) && st.hasParam(k);
                }
                final Integer dp = st.hasParam("AddPower") ? fixedPt(st.getParam("AddPower")) : Integer.valueOf(0);
                final Integer dt = st.hasParam("AddToughness") ? fixedPt(st.getParam("AddToughness")) : Integer.valueOf(0);
                // the cards the static's effect is applied to now: the game's maintained record (StaticEffects), the
                // same one every card's power and toughness come from, so a survivor loses exactly what it was given.
                // Never re-test the filter here: a card the last sweep did not give the bonus (a token this outcome
                // made, a filter's condition false) has nothing to lose.
                final forge.game.StaticEffect applied = me.getGame().getStaticEffects().azPeek(st);
                if (applied == null) {
                    continue;
                }
                for (Card x : applied.getAffectedCards()) {
                    if (x.getId() == lord.getId()) {
                        continue;
                    }
                    if (parts.contains(x.getId()) && !other && dp != null && dt != null) {
                        if (dp != 0 || dt != 0) {
                            fight.merge(x, new int[]{dp, dt}, (a, b) -> new int[]{a[0] + b[0], a[1] + b[1]});
                        }
                        if (st.hasParam("AddKeyword")) {
                            final String why = keywordsLost(o, x, st, fightKw);
                            if (why != null) {
                                return why;
                            }
                        }
                    }
                    if (o.gone.contains(x.getId()) || o.bounced.contains(x.getId())
                            || o.exiledFromPlay.contains(x.getId())) {
                        continue;
                    }
                    if (other) {
                        return "gives " + x.getName() + " more than power, toughness and keywords";
                    }
                    if (dp == null || dt == null) {
                        return "a variable bonus";
                    }
                    byId.put(x.getId(), x);
                    if (dp != 0 || dt != 0) {
                        add.merge(x.getId(), new int[]{dp, dt}, (a, b) -> new int[]{a[0] + b[0], a[1] + b[1]});
                    }
                    if (st.hasParam("AddKeyword")) {
                        final String why = keywordsLost(o, x, st, kwLost);
                        if (why != null) {
                            return why;
                        }
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.lordLoss", e);
            return "unreadable";
        }
        if (add.isEmpty() && kwLost.isEmpty() && fight.isEmpty() && fightKw.isEmpty()) {
            return null;
        }
        if (!fsBuilt.contains(lord.getId()) && (!fight.isEmpty() || !fightKw.isEmpty())) {
            final String fs = diesToFirstStrike(combat, lord, attackers, plan);
            if (fs != null && !FS_LORD.equals(fs)) {
                return fs;
            }
            if (fs != null) {
                for (Map.Entry<Card, int[]> e : fight.entrySet()) {
                    between.merge(e.getKey(), new int[]{-e.getValue()[0], -e.getValue()[1]},
                            (a, b) -> new int[]{a[0] + b[0], a[1] + b[1]});
                }
                for (Map.Entry<Integer, Set<forge.game.keyword.Keyword>> e : fightKw.entrySet()) {
                    final Card x = me.getGame().findById(e.getKey());
                    if (x == null) {
                        return "gives a keyword to a card not on the board";
                    }
                    for (forge.game.keyword.Keyword k : e.getValue()) {
                        kwBetween.computeIfAbsent(x, z -> new ArrayList<>()).add(k.toString());
                    }
                }
                fsBuilt.add(lord.getId());
                return FS_REBUILD;
            }
        }
        final List<Card> die = new ArrayList<>();
        for (Map.Entry<Integer, int[]> e : add.entrySet()) {
            final Card x = byId.get(e.getKey());
            if (!x.isCreature()) {
                continue;
            }
            final int[] had = o.lordLoss.getOrDefault(e.getKey(), new int[2]);
            final int tough = x.getNetToughness() + o.counters.getOrDefault(x.getId(), 0) - had[1] - e.getValue()[1];
            final int dmg = o.damage.getOrDefault(x.getId(), x.getDamage());
            if (tough <= 0 || (dmg > 0 && dmg >= tough && !x.hasKeyword(Keyword.INDESTRUCTIBLE))) {
                if (me.getGame().findById(x.getId()) == null) {
                    return x.getName() + " (a token the overlay made) dies to the loss";
                }
                die.add(x);
            }
        }
        for (Map.Entry<Integer, int[]> e : add.entrySet()) {
            o.lordLoss.merge(e.getKey(), e.getValue(), (a, b) -> new int[]{a[0] + b[0], a[1] + b[1]});
            o.carryTag += "L" + e.getKey() + ":" + e.getValue()[0] + "/" + e.getValue()[1] + ",";
        }
        for (Map.Entry<Integer, Set<forge.game.keyword.Keyword>> e : kwLost.entrySet()) {
            o.lostKw.computeIfAbsent(e.getKey(), k -> new HashSet<>()).addAll(e.getValue());
            o.carryTag += "K" + e.getKey() + ":" + new java.util.TreeSet<>(e.getValue()) + ",";
        }
        for (Card x : die) {
            o.kill(x);
            killed.add(x);
            o.carryTag += "D" + x.getId() + ",";
        }
        return null;
    }

    /**
     * The keywords {@code x} holds only through static {@code st} (Forge records the static behind each granted
     * keyword), added to {@code lost}; a keyword it also holds otherwise -- printed, or granted by a static whose card
     * is still on the board -- stays. Null when read; why not, for a keyword with a parameter (ward's cost,
     * protection's quality) or none at all.
     */
    private static String keywordsLost(CombatOverlay o, Card x, forge.game.staticability.StaticAbility st,
                                       Map<Integer, Set<forge.game.keyword.Keyword>> lost) {
        final List<forge.game.keyword.KeywordInterface> ks = new ArrayList<>(x.getKeywords());
        for (forge.game.keyword.KeywordInterface k : ks) {
            if (k.getStatic() != st) {
                continue;
            }
            final forge.game.keyword.Keyword kw = k.getKeyword();
            if (kw == null || (k.getOriginal() != null && k.getOriginal().contains(":"))) {
                return "gives " + x.getName() + " a keyword with a parameter";
            }
            boolean kept = false;
            for (forge.game.keyword.KeywordInterface k2 : ks) {
                if (k2 == k || k2.getKeyword() != kw) {
                    continue;
                }
                final forge.game.staticability.StaticAbility s2 = k2.getStatic();
                kept |= s2 == null || s2.getHostCard() == null || !o.gone.contains(s2.getHostCard().getId());
            }
            if (!kept) {
                lost.computeIfAbsent(x.getId(), z -> new HashSet<>()).add(kw);
            }
        }
        return null;
    }

    /**
     * Whether {@code lord} dies to first-strike damage alone, before the regular damage step (which is then dealt
     * without its bonus): null when it does not (it gave its bonus through the whole combat), why otherwise -- or
     * when the split of an attacker's first-strike damage among several blockers is not read here.
     */
    private static final String FS_LORD = "dies to first-strike damage";
    /** lordLoss's answer when the lord's first-strike death is to be built into the board as two damage steps. */
    private static final String FS_REBUILD = "the regular damage step without it";

    private String diesToFirstStrike(Combat combat, Card lord, List<Card> attackers, List<Card[]> plan) {
        final int left = Math.max(0, lord.getNetToughness() - lord.getDamage());
        if (attackers.contains(lord)) {
            int dmg = 0;
            boolean dt = false;
            for (Card[] pr : plan) {
                if (pr[0].getId() == lord.getId() && (pr[1].hasFirstStrike() || pr[1].hasDoubleStrike())) {
                    dmg += CardStats.damage(pr[1]);
                    dt |= pr[1].hasKeyword(Keyword.DEATHTOUCH) && CardStats.damage(pr[1]) > 0;
                }
            }
            return dmg > 0 && !lord.hasKeyword(Keyword.INDESTRUCTIBLE) && (dt || dmg >= left)
                    ? FS_LORD : null;
        }
        for (Card[] pr : plan) {
            if (pr[1].getId() != lord.getId() || !(pr[0].hasFirstStrike() || pr[0].hasDoubleStrike())) {
                continue;
            }
            if (blockersOf(plan, pr[0]).size() > 1) {
                return "a first striker's damage split among blockers";
            }
            final int dmg = CardStats.damage(pr[0]);
            return dmg > 0 && !lord.hasKeyword(Keyword.INDESTRUCTIBLE)
                    && (pr[0].hasKeyword(Keyword.DEATHTOUCH) || dmg >= left) ? FS_LORD : null;
        }
        return null;
    }

    /** A static's AddPower / AddToughness as a fixed number ("+1", "1", "-2"), or null when it is a variable. */
    private static Integer fixedPt(String v) {
        try {
            return Integer.valueOf(v.trim().startsWith("+") ? v.trim().substring(1) : v.trim());
        } catch (NumberFormatException e) {
            return null;
        }
    }

    /** A continuous static ability of this card that affects cards other than itself and what it is attached to. */
    private static boolean affectsOthers(Card c) {
        try {
            for (forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
                if (!"Continuous".equals(st.getParam("Mode"))) {
                    continue;
                }
                // a static that works only off the battlefield (on the library, spells on the stack, cards in hand) changes
                // nothing a lookahead encodes: no creature in combat, and what a seat knows of a library's top is read
                // from the live game for every copy (ZoneEncode.TopKnown)
                final String zone = st.getParam("AffectedZone");
                if (zone != null && !zone.contains("Battlefield")) {
                    continue;
                }
                final String aff = st.getParam("Affected");
                if (aff != null && !aff.contains("Self") && !aff.contains("EnchantedBy")
                        && !aff.contains("EquippedBy") && !aff.contains("AttachedBy")) {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.affectsOthers", e);
            return true;
        }
        return false;
    }

    /**
     * An attacker's combat damage, once per COMBAT STATE (cleared per attack option). outcomeOf ran for every plan
     * (up to 600 per attack option, 128 options) and called getNetCombatDamage for every attacker each time -- a
     * battlefield scan for AssignNoCombatDamage / CombatDamageToughness statics, a fresh card collection per call --
     * though it only matters for lifelink. A long token stall spent a large share of its time in it.
     */
    private final IntObjMap<Integer> powerMemo = new IntObjMap<>();
    /**
     * The combat's attackers and each one's defender, once per COMBAT STATE. outcomeOf runs per plan (thousands per
     * attack declaration) and called combat.getAttackers() -- a fresh collection -- and getDefenderByAttacker for
     * every attacker, which scans the attacking bands with a list contains: a large share of a stalled game once the
     * lure memo was in. Cleared wherever powerMemo is. Unboxed int maps: no boxed key or capturing lambda per call.
     */
    private List<Card> attackersCache;
    private final IntObjMap<Object> defenderCache = new IntObjMap<>();

    private List<Card> attackersNow(Combat combat) {
        if (attackersCache == null) {
            attackersCache = new ArrayList<>(combat.getAttackers());
        }
        return attackersCache;
    }

    private GameEntity defenderOf(Combat combat, Card a) {
        // NO_DEFENDER marks "computed: not attacking"
        final Object v = defenderCache.get(a.getId());
        if (v != null) {
            return v == NO_DEFENDER ? null : (GameEntity) v;
        }
        final GameEntity d = combat.getDefenderByAttacker(a);
        defenderCache.put(a.getId(), d == null ? NO_DEFENDER : d);
        return d;
    }

    private static final Object NO_DEFENDER = new Object();

    private void combatChanged() {
        incDrop();
        attackPumpMemo.clear();
        powerMemo.clear();
        attackersCache = null;
        defenderCache.clear();
    }

    private int power(Card a) {
        final Integer v = powerMemo.get(a.getId());
        if (v != null) {
            return v;
        }
        final int p = Math.max(0, CardStats.damage(a));
        powerMemo.put(a.getId(), p);
        return p;
    }

    /** Shared by every overlay of one declaration: the live canBlock answer per card. */
    private final Map<Integer, Boolean> canBlockMemo;  // from the Live group (searchRoot)

    private static int trampleThrough(Card a, List<Card> blockers) {
        if (!a.hasKeyword(Keyword.TRAMPLE)) {
            return 0;
        }
        final boolean dt = a.hasKeyword(Keyword.DEATHTOUCH);
        int lethal = 0;
        for (Card b : blockers) {
            lethal += dt ? 1 : Math.max(0, b.getLethalDamage());
        }
        return Math.max(0, CardStats.damage(a) - lethal);
    }

    // ================================================================== valuation

    /**
     * Values for every overlay, each DISTINCT post-combat state valued once. Plans that end in the
     * same state (same deaths, taps, damage and life) are common -- most leave an attacker
     * unblocked or bounce -- and the value net cannot tell them apart anyway.
     */
    private float[] value(List<CombatOverlay> outs) {
        final float[] v = overlayValues(outs);
        // Outcomes the overlay cannot be trusted with: the engine's value replaces the overlay's, which stays as the
        // fallback when a rollout cannot run. Taken best-predicted first, so the per-declaration cap is spent on the
        // candidates most likely to be chosen rather than on whichever were enumerated first.
        final Integer[] ord = new Integer[v.length];
        for (int i = 0; i < ord.length; i++) {
            ord[i] = i;
        }
        final float[] ov = v.clone();
        java.util.Arrays.sort(ord, (x, y) -> Float.compare(ov[y], ov[x]));
        final List<Integer> ks = new ArrayList<>();
        for (int i : ord) {
            if (outs.get(i).rollKey != null) {
                ks.add(i);
            }
        }
        rolledBatch(outs, ks, ov);
        for (int i : ks) {
            final CombatOverlay o = outs.get(i);
            final Float r = rollMemo.get(o.rollKey);
            if (r != null && !o.rollControl) {
                v[i] = r;
            }
        }
        return v;
    }

    /**
     * *** APPROXIMATE PRUNING OF THE ROLL-FORWARD. ***
     * Assumes a rolled value lies within B of its overlay prediction, and skips every rollout that no value in that
     * range could turn into a different pick: an attack option whose lowest gated response is held at or below the
     * best confirmed value even at overlay + B is cut unrolled; a response that could not become its option's
     * minimum even at overlay - B is not rolled; a block plan that could not beat the best known value even at
     * overlay + B is not rolled. Unlike the exact pruning this CAN change a pick, whenever a rollout lands further
     * than B above its prediction. So B is read off the measured tail of rolled - overlay (the report's q99/q999),
     * and -Daz.combatrollaudit=1 counts the picks that come out worse than rolling everything, and by how much.
     *
     * *** ONE BOUND PER GATE REASON AND DIRECTION (REASON_BOUNDS). ***
     * The error is a property of what the overlay cannot model, so its tail differs by reason by orders of magnitude:
     * a dying lord's outcome is nearly exact, a combat trigger's can be off by most of the value range. And it is
     * one-sided: an opposing pump (which the rollout reads as badly for us as possible) only ever pushes the value
     * DOWN. UP bounds rolled - overlay from above and licenses the cuts that assume a rollout cannot come out higher
     * (an option cut unrolled, a block plan skipped); DOWN bounds overlay - rolled and licenses skipping a response
     * that could not become the minimum. A reason given no bound here gets no approximation at
     * all (an infinite bound: it is always rolled), so a gate reason added later is exact until it is measured.
     */
    private static final Map<String, float[]> REASON_BOUNDS = parseBounds(
            "lord=0.01/0.02,pump=0.02/0.50,watcher=0.40/0.50,trigger=1.25/0.35");
    static final boolean APPROX = !REASON_BOUNDS.isEmpty();

    private static Map<String, float[]> parseBounds(String spec) {
        final Map<String, float[]> m = new java.util.TreeMap<>();
        for (String part : spec.split(",")) {
            final String t = part.trim();
            if (t.isEmpty()) {
                continue;
            }
            final String[] kv = t.split("=");
            final String[] ud = kv.length == 2 ? kv[1].split("/") : new String[0];
            if (ud.length != 2) {
                throw new IllegalArgumentException("az.combatrollbounds: want reason=UP/DOWN, got '" + t + "'");
            }
            m.put(kv[0].trim(), new float[]{Float.parseFloat(ud[0]), Float.parseFloat(ud[1])});
        }
        return m;
    }

    /** The bound on rolled - overlay (dir 0, UP) or overlay - rolled (dir 1, DOWN) for this outcome's gate reason. */
    private static float bound(CombatOverlay o, int dir) {
        final float[] b = o.rollReason == null ? null : REASON_BOUNDS.get(o.rollReason);
        if (b != null) {
            return b[dir];
        }
        return Float.POSITIVE_INFINITY;
    }

    /** The resolved bounds, for the report: every gate reason, including the ones left at B or exact. */
    static String boundsInfo() {
        final StringBuilder sb = new StringBuilder();
        for (String r : new String[]{"lord", "pump", "watcher", "trigger", "tax", "walker", "class", "multiblock"}) {
            final float[] b = REASON_BOUNDS.get(r);
            final float u = b != null ? b[0] : Float.POSITIVE_INFINITY;
            final float dn = b != null ? b[1] : Float.POSITIVE_INFINITY;
            sb.append(sb.length() == 0 ? "" : ", ").append(r).append(' ')
                    .append(Float.isInfinite(u) ? "exact" : String.format("+%.3f", u)).append('/')
                    .append(Float.isInfinite(dn) ? "exact" : String.format("-%.3f", dn));
        }
        for (String r : REASON_BOUNDS.keySet()) {
            if (!java.util.List.of("lord", "pump", "watcher", "trigger", "tax", "walker", "multiblock").contains(r)) {
                sb.append(", UNKNOWN REASON ").append(r);
            }
        }
        return sb.toString();
    }
    /** -Daz.combatrollaudit=1: every pruned attack pick is re-checked against rolling EVERY gated outcome. */
    static final boolean ROLL_AUDIT = AzFlags.on("combatrollaudit");
    /**
     * Name the card behind every gated outcome and record rolled - overlay per cause: a MEASUREMENT (the audit, the
     * control run, the noise run, or -Daz.combatrollcauses=1). Off in production, where it would build a label
     * for every gated outcome the solver enumerates.
     */
    static final boolean CAUSES = ROLL_AUDIT || CombatRollout.CONTROL || CombatRollout.NOISE
            || AzFlags.on("combatrollcauses");

    /**
     * *** EXACT PRUNING OF THE ROLL-FORWARD. *** The pick is the one rolling every gated outcome would make; only the
     * rollouts that cannot change it are skipped. An attack option is worth its WORST response, so any one response's
     * true value bounds it from above: a response the overlay is trusted with (not gated) is exact for free, and a
     * rolled one is exact once rolled. Options go in order of their strongest response's overlay value. An option
     * whose strongest response is trusted and already at or below the best confirmed value is cut before any of its
     * other responses is scored; otherwise it is scored, cut if a trusted response reaches that value, and else rolls
     * its gated responses worst-predicted first, stopping the moment its minimum falls to the best confirmed value.
     * The overlay only ORDERS the work; every comparison that cuts is against a true value, so a wrong prediction
     * costs scoring and rollouts, never the pick. Cut options keep their bound in {@code conf} (the runner-up needs a number, as before).
     * Rollouts are deterministic per candidate (seeded from its key), so skipping one never changes another.
     */
    private int prunedAttack(List<CombatOverlay> outs, List<int[]> span, float[] ub, float[] conf, int hint,
                             List<Integer> cands, List<List<Card>> legal, Combat combat, Player opp) {
        final int n = span.size();
        readPick = null;
        if (crackLazy && !cands.isEmpty()) {
            final List<Integer> live = new ArrayList<>(cands.size());
            for (int c : cands) {
                if (openNow(c)) {
                    conf[c] = Float.NEGATIVE_INFINITY;
                } else {
                    live.add(c);
                }
            }
            cands = live;
        }
        boolean confirmed = false;
        final Set<Integer> spotSet = new HashSet<>(cands);
        // Overlay values are scored LAZILY, like the rollouts: an option cut by a response already known is never
        // scored further. NaN = not scored yet. The firsts (ub) are scored by the caller.
        float[] ov = new float[outs.size()];
        java.util.Arrays.fill(ov, Float.NaN);
        for (int oi = 0; oi < n; oi++) {
            ov[span.get(oi)[0]] = ub[oi];
        }
        final boolean[] scored = new boolean[n];
        if (CombatRollout.CONTROL) {
            // The control arm compares every plain response, inside the search (it is no diagnostic: see lazyTricks).
            final float[] all = overlayValues(outs);
            System.arraycopy(all, 0, ov, 0, all.length);
            java.util.Arrays.fill(scored, true);
            if (CombatRollout.CONTROL) {
                for (int k = 0; k < outs.size(); k++) {
                    if (outs.get(k).rollControl) {
                        rolled(outs.get(k), ov[k]);
                    }
                }
            }
        }
        final Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        java.util.Arrays.sort(order, (x, y) -> Float.compare(ub[y], ub[x]));
        if (hint >= 0) {
            // see attackHint: last turn's attack goes first, the rest keep their bound order
            int at = 0;
            while (order[at] != hint) {
                at++;
            }
            System.arraycopy(order, 0, order, 1, at);
            order[0] = hint;
        }
        int best = order[0];
        // a child of the pre-combat node starts from the bar its siblings set (searchRoot): an option that cannot beat
        // it is cut by the same exact tests as one that cannot beat a better option of its own
        float bestV = seedBar;
        for (int r = 0; r < n; r++) {
            if (bestV >= stopAt) {
                SolverStats.ROOT_STOPPED.incrementAndGet();    // their attack already beats our best sibling: this child is done
                break;
            }
            final int oi = order[r];
            if (spotSet.contains(oi)) {
                continue;                                  // a reading candidate: bounded, then valued, below
            }
            int[] sp = span.get(oi);
            // The strongest response is exact when the overlay is trusted with it: the option may be cut on it alone.
            SolverStats.RESP_N.addAndGet(sp[1]);
            SolverStats.RESP_OPTS.incrementAndGet();
            if (!gated(outs.get(sp[0])) && ub[oi] <= bestV) {
                notePos(1);
                for (int k = sp[0] + 1; k < sp[0] + sp[1]; k++) {
                    SolverStats.LEAVES_UNNEEDED_FIRST.addAndGet(outs.get(k).trickLeaves);
                }
                cut(outs, span, oi, ub[oi], conf, scored[oi]);
                continue;
            }
            if (openNow(oi)) {
                conf[oi] = Float.NEGATIVE_INFINITY;
                continue;
            }
            if (lazyOn && lazyOpts.containsKey(legal.get(oi))) {
                // *** A LAZY OPTION IS ENUMERATED WHEN IT IS REFINED, NOT AFTER IT LEADS. *** Its one response is a
                // shared bound. Gated, its roll may cut it exactly before its own responses are built; otherwise it
                // gets its own responses now, scored in this refine's pass, instead of leading on its bound and sending
                // the whole refine round again.
                if (gated(outs.get(sp[0]))) {
                    final Float rv = rolled(outs.get(sp[0]), ub[oi]);
                    if (rv != null && rv <= bestV) {
                        SolverStats.LAZY_SITE.incrementAndGet(6);
                        cut(outs, span, oi, rv, conf, true);
                        continue;
                    }
                }
                final List<int[]> was = new ArrayList<>(span.size());
                for (int[] x : span) {
                    was.add(x.clone());
                }
                SolverStats.LAZY_SITE.incrementAndGet(7);
                materialize(combat, opp, outs, span, legal, oi);
                final float[] nov = new float[outs.size()];
                java.util.Arrays.fill(nov, Float.NaN);
                for (int oj = 0; oj < n; oj++) {
                    if (oj != oi) {
                        System.arraycopy(ov, was.get(oj)[0], nov, span.get(oj)[0], was.get(oj)[1]);
                    }
                }
                ov = nov;
                scored[oi] = false;
                sp = span.get(oi);
            }
            if (!scored[oi]) {
                // One batch for this option and the next few still alive: a batch streams the weights once however
                // many states it holds, so one option per batch would pay that per option.
                final List<Integer> wave = new ArrayList<>();
                wave.add(oi);
                for (int r2 = r + 1; r2 < n && wave.size() < ROLL_WAVE; r2++) {
                    final int oj = order[r2];
                    if (!scored[oj] && (gated(outs.get(span.get(oj)[0])) || ub[oj] > bestV) && !openNow(oj)) {
                        wave.add(oj);
                    }
                }
                if (lazyTricks) {
                    final List<int[]> ws = new ArrayList<>(wave.size());
                    for (int oj : wave) {
                        ws.add(span.get(oj));
                    }
                    resolveSpans(outs, ws);                // these options are scored now: their trick games with them
                }
                final List<CombatOverlay> batch = new ArrayList<>();
                for (int oj : wave) {
                    final int[] sj = span.get(oj);
                    batch.addAll(outs.subList(sj[0], sj[0] + sj[1]));
                }
                final float[] vv = overlayValues(batch);
                int at = 0;
                for (int oj : wave) {
                    final int[] sj = span.get(oj);
                    System.arraycopy(vv, at, ov, sj[0], sj[1]);
                    at += sj[1];
                    scored[oj] = true;
                }
            }
            float free = Float.POSITIVE_INFINITY;              // min over responses the overlay is exact for
            final List<Integer> g = new ArrayList<>();
            for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
                if (gated(outs.get(k))) {
                    g.add(k);
                } else {
                    free = Math.min(free, ov[k]);
                }
            }
            if (free <= bestV) {
                for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
                    if (!gated(outs.get(k)) && ov[k] <= bestV) {
                        notePos(k - sp[0] + 1);
                        for (int k2 = k + 1; k2 < sp[0] + sp[1]; k2++) {
                            SolverStats.LEAVES_UNNEEDED_AFTER.addAndGet(outs.get(k2).trickLeaves);
                        }
                        break;
                    }
                }
                cut(outs, span, oi, free, conf, true);
                continue;
            }
            final float[] ovNow = ov;
            g.sort((x, y) -> Float.compare(ovNow[x], ovNow[y]));
            float top = Float.POSITIVE_INFINITY;           // the option's value is at most its lowest response's top
            if (APPROX) {
                for (int k : g) {
                    top = Math.min(top, ov[k] + bound(outs.get(k), 0));
                }
            }
            if (APPROX && !g.isEmpty() && top <= bestV) {
                SolverStats.APPROX_CUT.incrementAndGet();
                for (int k : g) {
                    if (!rollMemo.containsKey(outs.get(k).rollKey)) {
                        SolverStats.APPROX_SKIP.incrementAndGet();
                    }
                }
                cut(outs, span, oi, Math.min(free, ov[g.get(0)]), conf, true);
                continue;
            }
            float m = free;
            int done = 0;
            for (int k : g) {
                if (m <= bestV) {
                    break;
                }
                if (done == 1) {
                    // *** THE REST IN GROWING WAVES, THE CUT TESTED AFTER EACH. *** One that survives its first roll
                    // still needs every other response only if it is never cut: rolled all at once, an option with a
                    // hundred gated responses spent the declaration's whole roll budget before the cut its third roll
                    // held could show, and every option after it was left to the overlay. A wave is still one trunk
                    // pass, worst-predicted first; the cut is the same true value against the same bar, so the pick is
                    // the one rolling every response would make.
                    List<Integer> rest = g.subList(1, g.size());
                    if (APPROX) {
                        final List<Integer> keep = new ArrayList<>(rest.size());
                        for (int kk : rest) {
                            if (ov[kk] - bound(outs.get(kk), 1) < m) {
                                keep.add(kk);
                            } else if (!rollMemo.containsKey(outs.get(kk).rollKey)) {
                                SolverStats.APPROX_SKIP.incrementAndGet();
                            }
                        }
                        rest = keep;
                    }
                    int at = 0;
                    int wave = ROLL_FIRST_WAVE;
                    while (at < rest.size() && m > bestV) {
                        final List<Integer> w = rest.subList(at, Math.min(rest.size(), at + wave));
                        rolledBatch(outs, w, ov);
                        for (int kk : w) {
                            final Float rv = rollMemo.get(outs.get(kk).rollKey);
                            m = Math.min(m, rv != null ? rv : ov[kk]);
                        }
                        at += w.size();
                        wave *= 2;
                    }
                    if (at < rest.size()) {
                        SolverStats.WAVE_SAVED.addAndGet(rest.size() - at);
                    }
                    done = g.size();
                    if (m <= bestV) {
                        SolverStats.ROLL_CUT.incrementAndGet(1);
                    }
                    break;
                }
                final Float rv = rolled(outs.get(k), ov[k]);
                m = Math.min(m, rv != null ? rv : ov[k]);
                done++;
                if (m <= bestV) {
                    SolverStats.ROLL_CUT.incrementAndGet(Math.min(done, 4) - 1);
                }
            }
            if (!g.isEmpty() && m > bestV) {
                SolverStats.ROLL_CUT.incrementAndGet(5);
            }
            for (int jj = done; jj < g.size(); jj++) {
                if (!rollMemo.containsKey(outs.get(g.get(jj)).rollKey)) {
                    SolverStats.PRUNED_ROLLS.incrementAndGet();
                }
            }
            if (Float.isInfinite(m)) {
                m = minOverlay(ov, span.get(oi));            // every kept response ruled out: no rolled answer
            }
            if (m > bestV) {
                m = attackReadValue(oi, m, bestV, outs, span, legal, combat, opp);   // their hidden tricks: at most m
            }
            conf[oi] = m;
            confirmed = true;
            if (m > bestV) {
                bestV = m;
                best = oi;
            }
        }
        if (crackLazy && !confirmed) {
            // nothing confirmed: the first option of the order not open, as the order without open ones began
            if (allOpenNow()) {
                return -1;
            }
            for (int oi : order) {
                if (!openNow(oi)) {
                    best = oi;
                    break;
                }
            }
        }
        if (!cands.isEmpty()) {
            final int[] bb = readValue(outs, span, conf, cands, legal, best, bestV, combat, opp);
            best = bb[0];
            bestV = conf[best];
        }
        if (ROLL_AUDIT) {
            final Beside bs = besideBegin();
            try {
                rollAudit(outs, span, best, bestV);
            } catch (RuntimeException e) {
                besideFailed("combatrollaudit", e);
            } finally {
                besideEnd(bs);
            }
        }
        return best;
    }

    /**
     * -Daz.combatrollaudit, attack side: the unpruned answer -- every trick game resolved, every response valued, every
     * gated outcome rolled -- against the pruned pick. Beside the search (besideBegin), so its rollouts neither fill the
     * search's memo nor spend its cap. Meaningful only with a cap no declaration reaches, or the
     * two answers roll different sets.
     */
    private void rollAudit(List<CombatOverlay> outs0, List<int[]> span, int best, float bestV) {
        final List<CombatOverlay> outs = resolvedCopy(outs0);
        final float[] ov = overlayValues(outs);
        float fullBest = Float.NEGATIVE_INFINITY;
        float fullOfPick = Float.NaN;
        for (int oi = 0; oi < span.size(); oi++) {
            final int[] sp = span.get(oi);
            float m = Float.POSITIVE_INFINITY;
            for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
                float t = ov[k];
                if (gated(outs.get(k))) {
                    final Float r = rolled(outs.get(k), ov[k]);
                    t = r != null ? r : ov[k];
                }
                m = Math.min(m, t);
            }
            if (Float.isInfinite(m)) {
                m = minOverlay(ov, sp);
            }
            fullBest = Math.max(fullBest, m);
            if (oi == best) {
                fullOfPick = m;
            }
        }
        SolverStats.AUDIT_DECLS.incrementAndGet();
        if (!(fullOfPick >= fullBest - 1e-6f) || Math.abs(fullOfPick - bestV) > 1e-6f) {
            SolverStats.AUDIT_MISMATCH.incrementAndGet();
        }
        if (!(fullOfPick >= fullBest - 1e-6f)) {
            SolverStats.AUDIT_PICK_WORSE.incrementAndGet();
            SolverStats.AUDIT_LOSS_E6.addAndGet((long) ((fullBest - fullOfPick) * 1e6));
        }
    }

    /**
     * {@link #value} for a decision that takes the MAXIMUM (our block), with the UP bounds: a gated plan is rolled only
     * if the top of its plausible range can beat the best value already known -- an ungated plan's overlay value (exact)
     * or a rolled one. Best-predicted first: the first is rolled alone to set the bar, the survivors together. A skipped
     * plan keeps its overlay value, which lies below the bar, so it cannot be the pick.
     */
    private float[] valueMax(List<CombatOverlay> outs) {
        final float[] v = overlayValues(outs);
        final float[] ov = v.clone();
        float known = Float.NEGATIVE_INFINITY;
        final List<Integer> ks = new ArrayList<>();
        for (int i = 0; i < v.length; i++) {
            if (outs.get(i).rollKey != null) {
                ks.add(i);
            } else {
                known = Math.max(known, ov[i]);
            }
        }
        ks.sort((x, y) -> Float.compare(ov[y], ov[x]));
        final List<Integer> rolledKs = new ArrayList<>();
        if (!ks.isEmpty() && ov[ks.get(0)] + bound(outs.get(ks.get(0)), 0) > known) {
            rolledBatch(outs, List.of(ks.get(0)), ov);
            rolledKs.add(ks.get(0));
            final Float r = rollMemo.get(outs.get(ks.get(0)).rollKey);
            known = Math.max(known, r != null ? r : ov[ks.get(0)]);
        }
        final List<Integer> rest = new ArrayList<>();
        for (int j = rolledKs.isEmpty() ? 0 : 1; j < ks.size(); j++) {
            final int k = ks.get(j);
            if (ov[k] + bound(outs.get(k), 0) > known) {
                rest.add(k);
            } else if (!rollMemo.containsKey(outs.get(k).rollKey)) {
                SolverStats.BLOCK_SKIP.incrementAndGet();
            }
        }
        rolledBatch(outs, rest, ov);
        rolledKs.addAll(rest);
        for (int i : rolledKs) {
            final CombatOverlay o = outs.get(i);
            final Float r = rollMemo.get(o.rollKey);
            if (r != null && !o.rollControl) {
                v[i] = r;
            }
        }
        if (ROLL_AUDIT) {
            // beside the search (besideBegin): the skipped ones roll here, and neither fill its memo nor spend its cap
            final Beside bs = besideBegin();
            try {
                rolledBatch(outs, ks, ov);
                final float[] full = ov.clone();
                for (int i : ks) {
                    final Float r = rollMemo.get(outs.get(i).rollKey);
                    if (r != null && !outs.get(i).rollControl) {
                        full[i] = r;
                    }
                }
                int pick = 0;
                int fb = 0;
                for (int i = 1; i < v.length; i++) {
                    if (v[i] > v[pick]) {
                        pick = i;
                    }
                    if (full[i] > full[fb]) {
                        fb = i;
                    }
                }
                SolverStats.BLOCK_AUDIT_DECLS.incrementAndGet();
                if (full[pick] < full[fb] - 1e-6f) {
                    SolverStats.BLOCK_AUDIT_WORSE.incrementAndGet();
                    SolverStats.BLOCK_AUDIT_LOSS_E6.addAndGet((long) ((full[fb] - full[pick]) * 1e6));
                }
            } catch (RuntimeException e) {
                besideFailed("combatrollaudit", e);
            } finally {
                besideEnd(bs);
            }
        }
        return v;
    }


    private boolean inOptionLoop;

    private static void notePos(int pos1) {
        SolverStats.CUT_POS.incrementAndGet(pos1 <= 1 ? 0 : pos1 == 2 ? 1 : pos1 <= 4 ? 2 : pos1 <= 8 ? 3 : pos1 <= 16 ? 4 : 5);
    }
    /** Options per overlay batch in prunedAttack: the next options still alive are scored together. */
    static final int ROLL_WAVE = 4;

    /** An option cut at {@code bound}: its rollouts and (if not yet scored) its overlay values are never computed. */
    private void cut(List<CombatOverlay> outs, List<int[]> span, int oi, float bound, float[] conf, boolean scored) {
        conf[oi] = bound;
        SolverStats.PRUNED_OPTIONS.incrementAndGet();
        SolverStats.CUTOFFS.incrementAndGet();
        SolverStats.PRUNED_ROLLS.addAndGet(unrolledGated(outs, span.get(oi)));
        if (!scored) {
            SolverStats.UNSCORED.addAndGet(span.get(oi)[1] - 1);
        }
    }

    /**
     * Is this attack option open to a lethal crack-back after ANY of its kept responses? A response the overlay cannot
     * model is judged on the board the engine resolved it on, and rolled now if the valuation pruned it before it was
     * rolled; the others on the overlay, which is exact for them. A response ruled out on the copy is not a response.
     */
    private boolean optionUnsafe(List<CombatOverlay> outs, int[] sp, Player me, Player opp) {
        if (Ablation.off(Ablation.Part.CRACKBACK, ctl.seatIndex())) {
            return false;
        }
        final long t0 = System.nanoTime();
        dCrackCalls++;
        try {
            return optionUnsafe0(outs, sp, me, opp);
        } finally {
            dCrack += System.nanoTime() - t0;
        }
    }

    private boolean optionUnsafe0(List<CombatOverlay> outs, int[] sp, Player me, Player opp) {
        resolveSpans(outs, List.of(sp));
        for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
            final CombatOverlay o = outs.get(k);
            if (gated(o)) {
                resolveByProbe(o);
                rollIntoMemo(o, true);
                final Float v = rollMemo.get(o.rollKey);
                if (v != null && Float.isInfinite(v)) {
                    continue;
                }
                final Boolean rolledFlag = crackMemo.get(o.rollKey);
                if (rolledFlag != null) {
                    if (rolledFlag) {
                        return true;
                    }
                    continue;
                }
            }
            if (crackbackLethalMemo(o, opp)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Crack-back first: is this option open to a lethal crack-back after one of its responses the overlay is
     * trusted with? Gated responses are left to the loop; a response that wins the game outright is never open.
     */
    private boolean openOnTrusted(List<CombatOverlay> outs, int[] sp, Player opp) {
        for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
            CombatOverlay o = outs.get(k);
            if (gated(o) || o.pumpLethal) {
                continue;
            }
            if (lazyTricks && pending.containsKey(o)) {
                // the verdict of whichever leaf the valuation would pick: free when they all agree, else value this game
                final Boolean agreed = agreedCrackback(o, opp);
                if (agreed != null) {
                    SolverStats.LAZY_CRACK_AGREED.incrementAndGet();
                    if (agreed) {
                        return true;
                    }
                    continue;
                }
                SolverStats.LAZY_CRACK_RESOLVED.incrementAndGet();
                resolveAt(outs, List.of(k));
                o = outs.get(k);
            }
            if (crackbackLethalMemo(o, opp)) {
                return true;
            }
        }
        return false;
    }

    private static boolean gated(CombatOverlay o) {
        return o.rollKey != null && !o.rollControl;
    }

    /**
     * An outcome the gate sent to the engine that the per-declaration rollout cap leaves unrolled: it keeps the
     * overlay's value. Every roll site counts it here, so the cap's reach is one number whichever path met it.
     */
    private static void rollCapped() {
        CombatRollout.CAPPED.incrementAndGet();
        // expected: the per-declaration rollout budget is a design cap; past it the overlay's value stands
        Failures.expected("CombatSolver.rollCap", "past the per-declaration rollout cap: the overlay's value stands");
    }

    private int unrolledGated(List<CombatOverlay> outs, int[] sp) {
        int c = 0;
        for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
            if (gated(outs.get(k)) && !rollMemo.containsKey(outs.get(k).rollKey)) {
                c++;
            }
        }
        return c;
    }

    /**
     * The engine's value for an outcome the gate sent to it, memoised by candidate (attackers + blocks: two candidates
     * sharing an overlay key can still fire different triggers). Null when it cannot be rolled: over the
     * per-declaration cap, or the rollout failed -- the caller keeps the overlay's value.
     */
    private Float rolled(CombatOverlay o, float overlayV) {
        resolveByProbe(o);
        if (rollIntoMemo(o, declaringAttack)) {
            recordRoll(o, overlayV, rollMemo.get(o.rollKey));
        }
        return rollMemo.get(o.rollKey);
    }

    /*
     * *** ONE ROLL SITE. *** Every engine roll of an outcome goes through engineRoll (the defender and the attack
     * targets it is rolled against); a roll the search spends goes through countedRoll (the per-declaration cap's count,
     * the roll counters, the crack-back verdict the copy resolved), and one valued on its own and memoised through
     * rollIntoMemo, which also counts a roll the cap refuses. Only the noise diagnostic's second roll bypasses the
     * count, as it spends nothing.
     */

    /**
     * The memoised engine value of gated outcome {@code o}: rolled and valued now unless its key is memoised, or the
     * per-declaration cap is spent (counted, and the overlay's value stands). True when it was rolled by this call.
     */
    private boolean rollIntoMemo(CombatOverlay o, boolean attack) {
        if (rollMemo.containsKey(o.rollKey)) {
            return false;
        }
        if (rollsThisDecl >= CombatRollout.MAX_PER_DECL) {
            rollCapped();
            return false;
        }
        rollMemo.put(o.rollKey, valueNow(countedRoll(o, attack)));
        return true;
    }

    /** A roll the search spends: counted against the cap and by side, its copy's crack-back verdict kept. */
    private Object countedRoll(CombatOverlay o, boolean attack) {
        rollsThisDecl++;
        (attack ? SolverStats.ROLLS_ATTACK : SolverStats.ROLLS_BLOCK).incrementAndGet();
        final Object r = engineRoll(o, attack);
        if (o.rolledCrackback != null) {
            crackMemo.put(o.rollKey, o.rolledCrackback);
        }
        if (o.rolledBoard != null) {
            boardMemo.put(o.rollKey, o.rolledBoard);
        }
        return r;
    }

    /** {@link CombatRollout#roll} of {@code o}: against the defending player in an attack, none in a block. */
    private Object engineRoll(CombatOverlay o, boolean attack) {
        return CombatRollout.roll(ctl, agent, me, attack, o.rollAttackers, attack ? defendingPlayerCached : null,
                o.rollPlan, o.rollKey, o, rollTargets.get(o.rollKey));
    }

    /** A roll's value on its own, as {@link CombatRollout#value} gives it: a copy to encode is valued alone. */
    private Float valueNow(Object r) {
        if (r instanceof Valuer.EncodedState) {
            final long tv = System.nanoTime();
            final float v = agent.valuer().valuesOfEncoded(List.of((Valuer.EncodedState) r))[0];
            CombatRollout.VALUE_NANOS.addAndGet(System.nanoTime() - tv);
            return v;
        }
        return (Float) r;
    }

    /**
     * An attack option's overlay minimum: its value when every kept response was ruled out on the copy (the
     * responses that would remain were pruned before valuation), so the option neither wins on +infinity nor
     * vanishes. It is the pre-rollout answer for that option.
     */
    private static float minOverlay(float[] ov, int[] sp) {
        float m = Float.POSITIVE_INFINITY;
        for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
            m = Math.min(m, ov[k]);
        }
        SolverStats.ILLEGAL_ALL.incrementAndGet();
        // expected: every kept response ruled out on the copy; the option keeps its pre-rollout answer by design
        Failures.expected("CombatSolver.minOverlay", "every kept response was ruled out on the copy");
        return m;
    }

    private void recordRoll(CombatOverlay o, float overlayV, Float r) {
        if (r == null || CombatRollout.LAST_ILLEGAL.get()[0] || besideRun) {
            return;                                          // failed, or a response ruled out (not a value)
        }
        final float diff = Math.abs(r - overlayV);
        final long d = (long) (diff * 1e6);
        if (o.rollControl) {
            CombatRollout.CTRL_N.incrementAndGet();
            CombatRollout.CTRL_DIFF_E6.addAndGet(d);
            CombatRollout.recordControl(r, overlayV, o.rollKey);
        } else {
            CombatRollout.ABS_DIFF_E6.addAndGet(d);
            CombatRollout.recordGatedError(diff);
            CombatRollout.recordSigned(o.rollReason, declaringAttack, r - overlayV);
            if (CAUSES) {
                CombatRollout.recordCause(o.rollReason + ": " + o.rollCause, declaringAttack, r - overlayV);
            }
            if (CombatRollout.NOISE) {
                final long[] salt = CombatRollout.SALT.get();
                salt[0] = 1;
                final Float r2;
                try {
                    r2 = valueNow(engineRoll(o, declaringAttack));
                } finally {
                    salt[0] = 0;
                }
                if (r2 != null) {
                    CombatRollout.recordNoise(o.rollReason + ": " + o.rollCause, declaringAttack, r2 - r);
                }
            }
        }
    }


    /**
     * Rolls these outcomes (indices into {@code outs}, in the order given, until the per-declaration cap) and values
     * every copy that needs the net in ONE trunk pass, filling {@link #rollMemo}. The same values {@link #rolled} would
     * give, up to float rounding: each copy's rollout is seeded from its own key, so resolving them together changes
     * nothing but the net's batch. Only for outcomes that are all needed anyway -- a batch gives up the cutoff
     * between one rollout and the next.
     */
    /** The first wave of an option's responses after its first roll; each next wave is twice the last. */
    private static final int ROLL_FIRST_WAVE = 2;

    private void rolledBatch(List<CombatOverlay> outs, List<Integer> ks, float[] ov) {
        final List<Integer> pendingK = new ArrayList<>();
        final List<Valuer.EncodedState> pending = new ArrayList<>();
        final Set<Object> seen = new HashSet<>();
        for (int k : ks) {
            final CombatOverlay o = outs.get(k);
            resolveByProbe(o);
            if (rollMemo.containsKey(o.rollKey) || !seen.add(o.rollKey)) {
                continue;
            }
            if (rollsThisDecl >= CombatRollout.MAX_PER_DECL) {
                rollCapped();
                continue;
            }
            final Object r = countedRoll(o, declaringAttack);
            if (r instanceof Valuer.EncodedState) {
                pendingK.add(k);
                pending.add((Valuer.EncodedState) r);
            } else {
                rollMemo.put(o.rollKey, (Float) r);
                recordRoll(o, ov[k], (Float) r);
            }
        }
        if (!pending.isEmpty()) {
            final long tv = System.nanoTime();
            final float[] v = agent.valuer().valuesOfEncoded(pending);
            CombatRollout.VALUE_NANOS.addAndGet(System.nanoTime() - tv);
            SolverStats.BATCHES.incrementAndGet();
            SolverStats.BATCHED.addAndGet(pending.size());
            for (int j = 0; j < v.length; j++) {
                final CombatOverlay o = outs.get(pendingK.get(j));
                rollMemo.put(o.rollKey, v[j]);
                recordRoll(o, ov[pendingK.get(j)], v[j]);
            }
        }
    }

    /** Overlay values for every outcome, each DISTINCT post-combat state valued once, batched; no rollouts. */
    private float[] overlayValues(List<CombatOverlay> outs) {
        final long t0 = System.nanoTime();
        try {
            return overlayValues0(outs);
        } finally {
            dNet += System.nanoTime() - t0;
            if (inTypeStage) {
                TS_OVERLAY_NS.addAndGet(System.nanoTime() - t0);
                TS_OVERLAY_STATES.addAndGet(outs.size());
            }
        }
    }

    private float[] overlayValues0(List<CombatOverlay> outs0) {
        // *** AN OUTCOME'S DIVISIONS ARE VALUED IN ITS BATCH, AND IT BECOMES THE ATTACKER'S BEST (divisionChoices). ***
        // The alternatives go behind the outcomes in one list; an outcome listed twice is chosen once.
        List<CombatOverlay> outs = outs0;
        java.util.IdentityHashMap<CombatOverlay, int[]> altAt = null;
        for (CombatOverlay o : outs0) {
            if (o.divisions != null && !o.divisions.isEmpty()) {
                if (altAt == null) {
                    altAt = new java.util.IdentityHashMap<>();
                    outs = new ArrayList<>(outs0);
                }
                if (!altAt.containsKey(o)) {
                    altAt.put(o, new int[]{outs.size(), o.divisions.size()});
                    outs.addAll(o.divisions);
                }
            }
        }
        final float[] all = overlayValues1(outs);
        if (altAt == null) {
            return all;
        }
        final float[] v = java.util.Arrays.copyOf(all, outs0.size());
        final java.util.IdentityHashMap<CombatOverlay, Float> chosen = new java.util.IdentityHashMap<>();
        for (int i = 0; i < v.length; i++) {
            final CombatOverlay o = outs0.get(i);
            final int[] at = altAt.get(o);
            if (at == null) {
                continue;
            }
            final Float done = chosen.get(o);
            if (done != null) {
                v[i] = done;
                continue;
            }
            float best = v[i];
            CombatOverlay pick = null;
            for (int j = 0; j < at[1]; j++) {
                final CombatOverlay alt = outs.get(at[0] + j);
                if (alt.rollReason != null) {
                    SolverStats.DIV_ALT_GATED.incrementAndGet();
                    continue;                              // the overlay's value of a board the engine must resolve
                }
                final float va = all[at[0] + j];
                if (o.divisionMax ? va > best : va < best) {
                    best = va;
                    pick = alt;
                }
            }
            if (pick != null) {
                o.copyBoardFrom(pick);
                o.pumpLethal = pick.pumpLethal;
                o.theirPumpLethal = pick.theirPumpLethal;
                SolverStats.DIV_CHANGED.incrementAndGet();
            }
            o.divisions = null;
            v[i] = best;
            chosen.put(o, best);
        }
        return v;
    }

    private float[] overlayValues1(List<CombatOverlay> outs) {
        final Map<Object, Integer> uniq = new HashMap<>();
        final List<CombatOverlay> distinct = new ArrayList<>();
        final Object[] keys = new Object[outs.size()];
        for (int i = 0; i < outs.size(); i++) {
            // The heuristic reads loyalty lost (walkerDamage), which the overlay's state does not hold; the value net
            // reads the state alone, so for it the suffix would only value one encoding twice.
            final Object k = outKey(outs.get(i), false);
            keys[i] = k;
            if (!valueMemo.containsKey(k) && !uniq.containsKey(k)) {
                uniq.put(k, distinct.size());
                distinct.add(outs.get(i));
            }
        }
        if (!distinct.isEmpty()) {
            final float[] dv;
            dv = PreCombat.withoutEot(() -> pcv(distinct));
            for (Map.Entry<Object, Integer> e : uniq.entrySet()) {
                valueMemo.put(e.getKey(), dv[e.getValue()]);
            }
            SolverStats.VALUED.addAndGet(dv.length);
            declValued += dv.length;
            SolverStats.MAX_VALUED.accumulateAndGet(declValued, Math::max);
        }
        SolverStats.DEDUPED.addAndGet(outs.size() - distinct.size());
        final float[] v = new float[outs.size()];
        for (int i = 0; i < v.length; i++) {
            v[i] = valueMemo.get(keys[i]);
        }
        return v;
    }

    /** Per declaration: engine-resolved values by candidate, null for one that failed. */
    private final Map<String, Float> rollMemo = new HashMap<>();
    /** Per declaration: the crackback answer on each rolled candidate's resolved board ({@link CrackBack#crackbackOnBoard}). */
    private final Map<String, Boolean> crackMemo = new HashMap<>();
    /** Per declaration: the board each rolled candidate's copy resolved to ({@link CombatOverlay.Rolled}). */
    private final Map<String, CombatOverlay.Rolled> boardMemo = new HashMap<>();

    /**
     * *** A ROLLED OUTCOME IS JUDGED ON THE BOARD ITS ROLL RESOLVED TO. *** The race clocks, the throw and the forced
     * chump read facts off an outcome's board. A gated outcome's overlay is the board the gate did not trust (an
     * attacker an Aura destroys as it taps still attacks there), and its value was taken on the copy: those rules read
     * the copy's board too, or they replace a pick for a race the engine never runs. A gated outcome not rolled (the
     * per-declaration cap) is returned as it is, and stays one the throw and chump rules do not judge.
     */
    private CombatOverlay judged(CombatOverlay o) {
        if (!gated(o)) {
            return o;
        }
        final CombatOverlay.Rolled r = boardMemo.get(o.rollKey);
        return r == null ? o : CombatOverlay.judging(o, r, me.getGame());
    }
    private int rollsThisDecl;
    /** The player this declaration attacks (set in declareAttacks, for rollouts). */
    private Player defendingPlayerCached;

    /** Every state valued in this declaration, by overlay key: nothing is valued twice. */
    private final Map<Object, Float> valueMemo = new HashMap<>();
    private int declValued;

    /**
     * Keep the {@code k} plans a cheap material/life score says are best for the DEFENDER
     * (worst for the attacker when {@code defenderIsOpponent}). Only used past the value budget.
     */
    private List<List<Card[]>> pruneForDefender(Combat combat, List<List<Card[]>> plans, int k,
                                                boolean defenderIsOpponent) {
        return pruneForDefender(combat, plans, k, defenderIsOpponent, null, null, null);
    }

    /**
     * As above; when {@code restPlans} is given, the distinct responses past the first {@code k}, in rank order, are
     * appended to it and their outcomes to {@code restOuts} (for deepening).
     */
    private List<List<Card[]>> pruneForDefender(Combat combat, List<List<Card[]>> plans, int k,
                                                boolean defenderIsOpponent, List<List<Card[]>> restPlans,
                                                List<CombatOverlay> restOuts, Map<List<Card[]>, CombatOverlay> builtOut) {
        SolverStats.PRUNED.addAndGet(Math.max(0, plans.size() - k));
        // One plan per DISTINCT outcome (class-level key): the rest end in the same state.
        final List<Integer> distinct = new ArrayList<>();
        final List<Double> sc = new ArrayList<>();
        final Set<Object> seen = new HashSet<>();
        final Map<Integer, CombatOverlay> outOf = new HashMap<>();
        for (int i = 0; i < plans.size(); i++) {
            // ranked, deduplicated and stored for deepening, never valued: no divisions (deepening rebuilds what it values)
            final CombatOverlay o = outcomeOf0(combat, plans.get(i));
            // a plan a trick could change is its own response: two blocks that end alike as declared can end apart once
            // a pump or removal resolves (a double and a triple block on a creature we can Titanic Growth)
            final Object dk = trickable(plans.get(i)) ? "P|" + plans.get(i).stream()
                    .map(pr -> pr[0].getId() + ">" + pr[1].getId()).sorted().reduce("", (x, y) -> x + y + ",")
                    : outKey(o, true);
            if (seen.add(dk)) {
                distinct.add(i);
                sc.add(heuristicForMe(o));
                outOf.put(i, o);
                if (builtOut != null) {
                    builtOut.put(plans.get(i), o);
                }
            }
        }
        if (JudgeTable.ON && distinct.size() > 1) {
            countJudgeTable(combat, plans, distinct, sc, k, defenderIsOpponent);
        }
        if (defenderIsOpponent && distinct.size() > 1) {
            final long t0 = System.nanoTime();
            final int before = distinct.size();
            dropDominated(combat, plans, distinct, sc, outOf);
            SolverStats.DOMF_CALLS.incrementAndGet();
            SolverStats.DOMF_DISTINCT.addAndGet(before);
            SolverStats.DOMF_DROPPED.addAndGet(before - distinct.size());
            if (distinct.size() > k) {
                SolverStats.DOMF_CUTS.incrementAndGet();
                SolverStats.DOMF_CUT_FRONT.addAndGet(distinct.size() - k);
            }
            SolverStats.DOMF_NS.addAndGet(System.nanoTime() - t0);
            dDom += System.nanoTime() - t0;
        }
        final double[] score = new double[plans.size()];
        for (int t = 0; t < distinct.size(); t++) {
            score[distinct.get(t)] = sc.get(t);
        }
        final Integer[] idx = distinct.toArray(new Integer[0]);
        // Defender = opponent: keep plans with the LOWEST score for me. Defender = me: highest.
        java.util.Arrays.sort(idx, (x, y) -> defenderIsOpponent
                ? Double.compare(score[x], score[y]) : Double.compare(score[y], score[x]));
        final List<List<Card[]>> out = new ArrayList<>();
        for (int i = 0; i < Math.min(k, idx.length); i++) {
            out.add(plans.get(idx[i]));
        }
        // the score reads the plan as declared; a plan a trick could change is kept past the cut (up to k more), so a
        // chump a pump turns into an eat is valued with its trick rather than ranked without it
        final Set<Integer> kept = new HashSet<>();
        int extra = 0;
        for (int i = k; i < idx.length && extra < k; i++) {
            if (trickable(plans.get(idx[i]))) {
                out.add(plans.get(idx[i]));
                kept.add(idx[i]);
                extra++;
            }
        }
        if (restPlans != null) {
            for (int i = k; i < idx.length; i++) {
                if (!kept.contains(idx[i])) {
                    restPlans.add(plans.get(idx[i]));
                    restOuts.add(outOf.get(idx[i]));
                }
            }
        }
        return out;
    }

    /**
     * Deepening: the responses each attack option's budget cut left out, keyed by the option's attacker list
     * (identity: the list object is the option through every drop and renumbering).
     */
    private final Map<List<Card>, List<List<Card[]>>> restPlansByOpt = new java.util.IdentityHashMap<>();
    private final Map<List<Card>, List<CombatOverlay>> restOutsByOpt = new java.util.IdentityHashMap<>();

    /**
     * The highest bound among the options other than {@code lead} (-infinity when there is none). Deepening stops a
     * lead strictly below it: at a tie it is rolled through, or the same lead would be stopped again and again.
     */
    private static float runnerUp(float[] conf, int lead) {
        float r = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < conf.length; i++) {
            if (i != lead && conf[i] > r) {
                r = conf[i];
            }
        }
        return r;
    }

    /**
     * Deepening, after a bound-and-refine pass that picked {@code best}: returns the pick once the leading option
     * is exact and complete, or the best exact option when the extra budget runs out. {@code conf} is updated.
     */
    private int deepen(Combat combat, Player opp, List<CombatOverlay> outs, List<int[]> span, List<List<Card>> legal,
                       float[] conf, int best,
                       int chunk) {
        final long t0 = System.nanoTime();
        final int n = span.size();
        final boolean[] exact = new boolean[n];
        exact[best] = true;
        final int first = best;
        int added = 0;
        boolean any = false;
        try {
            while (true) {
                int lead = -1;
                for (int i = 0; i < n; i++) {
                    if (lead < 0 || conf[i] > conf[lead]) {
                        lead = i;
                    }
                }
                if (!exact[lead] && openNow(lead)) {
                    conf[lead] = Float.NEGATIVE_INFINITY;  // open to a crack-back: as if dropped before valuation
                    exact[lead] = true;
                    continue;
                }
                if (!exact[lead]) {
                    // measured against the runner-up's bound: once below it this option no longer leads, and a later
                    // turn as the leader resumes it (its rolls are memoised)
                    final float[] v = readExact(lead, outs, span, legal, combat, opp, Math.nextDown(liveRunnerUp(conf, lead)));
                    if (!Float.isInfinite(v[0])) {
                        conf[lead] = v[1] == 1 ? v[0] : Math.min(conf[lead], v[0]);
                    }
                    exact[lead] = v[1] == 1 || Float.isInfinite(v[0]);
                    continue;
                }
                List<List<Card[]>> rp = restPlansByOpt.get(legal.get(lead));
                List<CombatOverlay> ro = restOutsByOpt.get(legal.get(lead));
                if ((rp == null || rp.isEmpty()) && regrowCap.containsKey(legal.get(lead))
                        && added < DEEP_BUDGET) {
                    regrow(combat, opp, legal.get(lead), outs, span.get(lead));
                    rp = restPlansByOpt.get(legal.get(lead));
                    ro = restOutsByOpt.get(legal.get(lead));
                }
                if (rp == null || rp.isEmpty()) {
                    SolverStats.DEEP_CERTIFIED.incrementAndGet();
                    return lead;
                }
                if (added >= DEEP_BUDGET) {
                    SolverStats.DEEP_OUT_OF_BUDGET.incrementAndGet();
                    int b = -1;
                    for (int i = 0; i < n; i++) {
                        if (exact[i] && (b < 0 || conf[i] > conf[b])) {
                            b = i;
                        }
                    }
                    return b;
                }
                final int take = Math.min(chunk, rp.size());
                final List<List<Card[]>> addPlans = new ArrayList<>(rp.subList(0, take));
                // the ranking's own outcomes of these plans, composed under this option's declaration: their divisions
                // and trick games are added now, as for a kept response
                final List<CombatOverlay> addBuilt = ro != null && ro.size() >= take ? new ArrayList<>(ro.subList(0, take)) : null;
                final List<CombatOverlay> addOuts = outcomesFor(combat, opp, legal.get(lead), addPlans, addBuilt);
                rp.subList(0, take).clear();
                if (ro != null) {
                    ro.subList(0, take).clear();
                }
                extendOption(outs, span, lead, addOuts);
                if (opts.stPlans != null && opts.stPlans.size() == n) {
                    final List<List<Card[]>> grown = new ArrayList<>(opts.stPlans.get(lead));
                    grown.addAll(addPlans);
                    opts.stPlans.set(lead, grown);
                }
                added += take;
                any = true;
                final float[] v = readExact(lead, outs, span, legal, combat, opp, Math.nextDown(liveRunnerUp(conf, lead)));
                if (!Float.isInfinite(v[0])) {
                    conf[lead] = Math.min(conf[lead], v[0]);
                }
                exact[lead] = v[1] == 1 || Float.isInfinite(v[0]);
            }
        } finally {
            if (any) {
                SolverStats.DEEP_DECLS.incrementAndGet();
                SolverStats.DEEP_ADDED.addAndGet(added);
            }
            SolverStats.DEEP_NS.addAndGet(System.nanoTime() - t0);
            dDeep += System.nanoTime() - t0;
            dDeepCalls++;
            dDeepAdded += added;
        }
    }

    /** Files an option's rest (the walk's list) for deepening. */
    private void keepRest(List<Card> atk, Ranked rk) {
        if (rk.restP() == null) {
            return;
        }
        if (!rk.restP().isEmpty()) {
            restPlansByOpt.put(atk, rk.restP());
            restOutsByOpt.put(atk, rk.restO());
        }
    }

    /** Plan regrow: options whose plan search stopped at its cap, with that cap and the blockers searched. */
    private final Map<List<Card>, Integer> regrowCap = new java.util.IdentityHashMap<>();
    private final Map<List<Card>, List<Card>> regrowBlockers = new java.util.IdentityHashMap<>();

    /**
     * Plan regrow: runs option {@code atk}'s plan search again with four times its cap, and queues the
     * responses it did not have (ranked as the budget cut ranks them, dominated ones dropped) for deepening.
     */
    private void regrow(Combat combat, Player opp, List<Card> atk, List<CombatOverlay> outs, int[] sp) {
        resolveSpans(outs, List.of(sp));                   // the new responses are told apart from these as resolved
        final int cap = Math.min(REGROW_MAX, regrowCap.get(atk) * 4);
        final List<Card> blockers = regrowBlockers.get(atk);
        SolverStats.REGROWS.incrementAndGet();
        try {
            declareOption(combat, atk, opp);
            combatChanged();
            LureMemo.begin();
            final List<List<Card[]>> plans;
            nodeCall = true;
            try {
                plans = blockPlansCapped(combat, atk, blockers, cap);
            } finally {
                nodeCall = false;
            }
            if (plans.size() < cap || cap >= REGROW_MAX) {
                regrowCap.remove(atk);                     // the search is complete, or as large as it may grow
            } else {
                regrowCap.put(atk, cap);
            }
            final Set<Object> have = new HashSet<>();
            for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
                final CombatOverlay o = outs.get(k);
                have.add(outKey(o, true));
            }
            final List<List<Card[]>> restP = new ArrayList<>();
            final List<CombatOverlay> restO = new ArrayList<>();
            pruneForDefender(combat, plans, 0, true, restP, restO, null);
            final List<List<Card[]>> keepP = new ArrayList<>();
            final List<CombatOverlay> keepO = new ArrayList<>();
            for (int i = 0; i < restP.size(); i++) {
                final CombatOverlay o = restO.get(i);
                if (have.add(outKey(o, true))) {
                    keepP.add(restP.get(i));
                    keepO.add(o);
                }
            }
            SolverStats.REGROW_ADDED.addAndGet(keepP.size());
            restPlansByOpt.put(atk, keepP);
            restOutsByOpt.put(atk, keepO);
        } finally {
            LureMemo.end();
            for (Card a : atk) {
                combat.removeFromCombat(a);
            }
            combatChanged();
        }
    }

    /**
     * The generated attack options, or null to enumerate every combination up to the cap (too many combinations to
     * visit).
     */
    private List<List<Card>> generateAttacks(Combat combat, List<Card> eligible, Player opp) {
        SolverStats.GEN_DECLS.incrementAndGet();
        race(opp);                                         // the race board reads the board before any attacker is declared
        // creatures Forge requires to attack, and creatures with nothing to lose, attack in every option
        final List<Card> fixedIn = new ArrayList<>(forcedAttackers(combat, eligible));
        SolverStats.FORCED_ATTACKERS.addAndGet(fixedIn.size());
        if (!taxBoard()) {
            boolean aloneMatters = false;
            for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
                aloneMatters |= watchesAlone(c);
            }
            if (!aloneMatters) {
                for (Card c : eligible) {
                    if (nothingToLose(c, opp) && !fixedIn.contains(c)) {
                        fixedIn.add(c);
                    }
                }
            }
        }
        // creatures the defender eats for free whatever else attacks stay home in every option
        final List<Card> fixedOut = new ArrayList<>();
        {
            final List<Card> oppBlockers = new ArrayList<>();
            try {
                for (Card a : eligible) {
                    combat.addAttacker(a, opp);
                }
                combatChanged();
                for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
                    if (c.isCreature() && !outOfCombat(c) && CombatUtil.canBlock(c, combat)) {
                        oppBlockers.add(c);
                    }
                }
                for (Card a : eligible) {
                    if (fixedIn.contains(a) || !a.getTriggers().isEmpty() || oppBlockers.isEmpty() || mayTrick(a)) {
                        continue;
                    }
                    final List<List<Card>> groups = freeEatGroups(combat, a, oppBlockers);
                    if (groups.isEmpty()) {
                        continue;
                    }
                    int claim = 0;
                    for (Card x : eligible) {
                        if (x.equals(a) || fixedOut.contains(x)) {
                            continue;
                        }
                        boolean can = false;
                        for (List<Card> g : groups) {
                            for (Card b : g) {
                                can |= canBlockNow(x, b, combat);
                            }
                        }
                        claim += can ? 1 : 0;
                    }
                    if (groups.size() > claim) {
                        fixedOut.add(a);
                    }
                }
            } finally {
                for (Card a : eligible) {
                    combat.removeFromCombat(a);
                }
                combatChanged();
            }
        }
        SolverStats.GEN_FIXED_IN.addAndGet(fixedIn.size());
        SolverStats.GEN_FIXED_OUT.addAndGet(fixedOut.size());
        final List<Card> free = new ArrayList<>();
        for (Card c : eligible) {
            if (!fixedIn.contains(c) && !fixedOut.contains(c)) {
                free.add(c);
            }
        }
        final List<List<Card>> classes = structuralClasses(free);
        long combos = 1;
        for (List<Card> cls : classes) {
            combos *= attackCounts(cls.size()).length;
            if (combos > GEN_MAX) {
                SolverStats.GEN_TOO_MANY.incrementAndGet();
                return null;
            }
        }
        // every combination, then a fixed order that favours no class; "no attack beyond the fixed ones" first
        List<List<Card>> all = new ArrayList<>();
        all.add(new ArrayList<>(fixedIn));
        final boolean taxes = taxBoard();
        for (List<Card> cls : classes) {
            final List<List<Card>> next = new ArrayList<>();
            for (List<Card> base : all) {
                for (int k : attackCounts(cls.size())) {
                    final List<Card> o = new ArrayList<>(base);
                    o.addAll(cls.subList(0, k));
                    if (taxes && k > 0 && !attackTaxPayable(o, opp)) {
                        // a larger attack only adds tax: nothing built on an unaffordable one is affordable
                        SolverStats.GEN_UNAFFORDABLE.incrementAndGet();
                        break;
                    }
                    next.add(o);
                }
            }
            all = next;
        }
        final List<Card> first = all.get(0);
        final List<List<Card>> rest = new ArrayList<>(all.subList(1, all.size()));
        rest.sort(Comparator.comparingLong(CombatSolver::optionHash));
        all = new ArrayList<>();
        all.add(first);
        all.addAll(rest);
        SolverStats.GEN_CANDIDATES.addAndGet(all.size());
        // legal ones not open to a crack-back after "no blocks", up to the cap
        final List<List<Card>> kept = new ArrayList<>();
        final List<List<Card>> legalAll = new ArrayList<>();
        for (List<Card> atk : all) {
            if (kept.size() >= MAX_ATTACKS) {
                SolverStats.GEN_TRUNCATED.incrementAndGet();
                break;
            }
            boolean legalHere = false;
            boolean open = false;
            try {
                for (Card a : atk) {
                    combat.addAttacker(a, opp);
                }
                combatChanged();
                if (CombatUtil.validateAttackers(combat) && attackTaxPayable(atk, opp)) {
                    legalHere = true;
                    final CombatOverlay o = outcomeOf(combat, List.of());
                    open = !gated(o) && !o.pumpLethal && crackbackLethalMemo(o, opp)
                            && !Ablation.off(Ablation.Part.CRACKBACK, ctl.seatIndex());
                }
            } finally {
                for (Card a : atk) {
                    combat.removeFromCombat(a);
                }
            }
            if (!legalHere) {
                continue;
            }
            if (legalAll.size() < MAX_ATTACKS) {
                legalAll.add(atk);
            }
            if (open) {
                SolverStats.GEN_OPEN.incrementAndGet();
            } else {
                kept.add(atk);
            }
        }
        combatChanged();
        if (kept.isEmpty()) {
            // every option open, "no attack" included: the solver's own pick among them stands, as before
            SolverStats.GEN_ALL_OPEN.incrementAndGet();
            return legalAll.isEmpty() ? null : legalAll;
        }
        return kept;
    }

    /** The eligible creatures Forge requires to attack this combat (what must attack, attacks). */
    private static List<Card> forcedAttackers(Combat combat, List<Card> eligible) {
        final List<Card> out = new ArrayList<>();
        try {
            final forge.game.combat.AttackConstraints ac = combat.getAttackConstraints();
            if (ac == null) {
                return out;
            }
            for (Map.Entry<Card, forge.game.combat.AttackRequirement> e : ac.getRequirements().entrySet()) {
                if (e.getValue() != null && e.getValue().hasRequirement() && eligible.contains(e.getKey())) {
                    out.add(e.getKey());
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatSolver.forcedAttackers", ignored);
            // no constraints to read: nothing is forced
        }
        out.sort(Comparator.comparingInt(Card::getId));
        return out;
    }

    private static List<int[]> pairIds(List<Card[]> plan) {
        final List<int[]> out = new ArrayList<>(plan.size());
        for (Card[] pr : plan) {
            out.add(new int[]{pr[0].getId(), pr[1].getId()});
        }
        return out;
    }

    /** A plan stored by card id back on this board's cards, or null if a card is gone. */
    private static List<Card[]> planOf(List<int[]> ids, Map<Integer, Card> byId) {
        final List<Card[]> out = new ArrayList<>(ids.size());
        for (int[] pr : ids) {
            final Card a = byId.get(pr[0]);
            final Card b = byId.get(pr[1]);
            if (a == null || b == null) {
                return null;
            }
            out.add(new Card[]{a, b});
        }
        return out;
    }

    /**
     * Deepening: the outcomes of {@code plans} of option {@code atk}, with their divisions and trick games; from
     * {@code built} (the ranking's outcomes of the same plans, in order) when given, so no response is composed twice.
     */
    private List<CombatOverlay> outcomesFor(Combat combat, Player opp, List<Card> atk, List<List<Card[]>> plans,
                                            List<CombatOverlay> built) {
        final List<CombatOverlay> out = new ArrayList<>(plans.size());
        try {
            declareOption(combat, atk, opp);
            combatChanged();
            LureMemo.begin();
            for (int i = 0; i < plans.size(); i++) {
                out.add(outcomeOfT(combat, plans.get(i), built == null ? null : built.get(i)));
            }
            resolvePending(out);
        } finally {
            LureMemo.end();
            for (Card a : atk) {
                combat.removeFromCombat(a);
            }
            combatChanged();
        }
        return out;
    }

    /** A fixed pseudo-random order of attack options: a hash of their attackers' ids. */
    private static long optionHash(List<Card> atk) {
        long h = 0x9E3779B97F4A7C15L;
        final int[] ids = new int[atk.size()];
        for (int i = 0; i < ids.length; i++) {
            ids[i] = atk.get(i).getId();
        }
        java.util.Arrays.sort(ids);
        for (int id : ids) {
            h ^= id;
            h *= 0xBF58476D1CE4E5B9L;
            h ^= h >>> 31;
        }
        return h;
    }

    /**
     * *** AN ATTACK OPTION IS CUT ON ONE TRUE ANSWER (LAZY ENUMERATION). *** Enumerating every option in full -- the
     * defender's plan search, the budget cut, an outcome board per kept plan -- before anything is valued is wasted on
     * most options, which are then cut on their first response. Each controller remembers, per option (its attackers),
     * the defender's response that gave it its lowest known true value. On a later declaration an option whose
     * remembered response is still one the plan search would emit (the same legality, must-block, block-tax, gang-block
     * and throw rules) gets that one outcome only. Its value is a true value of a real response, so an upper bound on
     * the option, and the exact pruning cuts against it as it cuts against any response. An option is enumerated in
     * full when it leads after bound-and-refine or after deepening (the search then runs again), and before a race rule
     * values alternatives exactly. The pick is then the one full enumeration makes, up to ties, the approximate roll
     * bounds and which responses a capped search happened to reach.
     */
    private boolean lazyOn;
    private int lazyNOptions;
    private int lazyPerOption;
    /** Options holding only their remembered response, by the option list's identity. */
    private final Map<List<Card>, Boolean> lazyOpts = new java.util.IdentityHashMap<>();
    /** Options enumerated in full after all, with their responses, for the crack-back loop's restore. */
    private final Map<List<Card>, List<CombatOverlay>> lazyFull = new java.util.IdentityHashMap<>();

    private static Set<Integer> idSet(List<Card> cards) {
        final Set<Integer> ids = new HashSet<>();
        for (Card c : cards) {
            ids.add(c.getId());
        }
        return ids;
    }

    /** The defender's creatures that can block in this combat. */
    private List<Card> blockersOf(Combat combat, Player opp) {
        final List<Card> out = new ArrayList<>();
        for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature() && !outOfCombat(c) && CombatUtil.canBlock(c, combat)) {
                out.add(c);
            }
        }
        return out;
    }

    /**
     * The free-eat rule's eaters of each attacker of {@code atk}: the blockers that kill it for free, when they outnumber
     * the other attackers they could block (one is spare whatever the defender does with the rest of the attack).
     */
    private Map<Card, Set<Integer>> eatersOf(Combat combat, List<Card> atk, List<Card> oppBlockers) {
        final Map<Card, Set<Integer>> eat = new HashMap<>();
        for (Card a : atk) {
            if (!a.getTriggers().isEmpty() || mayTrick(a)) {
                continue;                  // triggers make attacking matter; a trick may save it
            }
            final List<List<Card>> groups = freeEatGroups(combat, a, oppBlockers);
            if (groups.isEmpty()) {
                continue;
            }
            final List<Card> eaters = new ArrayList<>();
            for (List<Card> g : groups) {
                eaters.addAll(g);
            }
            int claim = 0;
            for (Card x : atk) {
                if (x.equals(a)) {
                    continue;
                }
                for (Card b : eaters) {
                    if (canBlockNow(x, b, combat)) {
                        claim++;
                        break;
                    }
                }
            }
            if (groups.size() > claim) {
                final Set<Integer> e = new HashSet<>();
                for (Card b : eaters) {
                    e.add(b.getId());
                }
                eat.put(a, e);
            }
        }
        return eat;
    }

    /**
     * Lazy enumeration: option {@code atk}'s remembered worst response, if the plan search would still emit it with
     * these attackers declared; else null. A response outside the search's set would bound the option by an answer the
     * full search never gives the defender.
     */
    private List<Card[]> lazyWitness(Combat combat, List<Card> atk, Player opp, Map<Integer, Card> byId) {
        if (!plain(atk)) {
            SolverStats.LAZY_NOT.incrementAndGet(1);
            SolverStats.lazyKind(declKind(), 2);
            return null;
        }
        final Set<Integer> key = idSet(atk);
        boolean had = false;
        // its own: this decision's root first (nothing's strongest answers), then the seat's pool
        for (int src = 0; src < 2; src++) {
            final List<List<int[]>> rs = src == 0 ? rootWitness.get(key) : ctl.solverMemo.worstResp.get(key);
            if (rs == null) {
                continue;
            }
            for (List<int[]> ids : rs) {
                had = true;
                final List<Card[]> plan = planOf(ids, byId);
                if (plan != null && lazyLegal(combat, atk, plan, opp)) {
                    SolverStats.LAZY_FROM.incrementAndGet(src);
                    return plan;
                }
            }
        }
        // *** A NEIGHBOUR'S RESPONSE, COMPLETED. *** Nothing of its own is legal: an attack one creature smaller whose
        // response, plus the defender's best single block on the newcomer from the creatures it leaves free, answers
        // this attack; or one creature larger, with the blocks on the extra attacker dropped. Each is a response to
        // THIS attack, checked as its own search's would be (lazyLegal) and valued on this board, so an upper bound on
        // its value like any other.
        final List<Card[]> n = neighbourWitness(combat, atk, opp, byId);
        if (n != null) {
            return n;
        }
        if (had) {
            SolverStats.LAZY_REJECTED.incrementAndGet();
            SolverStats.lazyKind(declKind(), 1);
        } else {
            SolverStats.LAZY_NOT.incrementAndGet(2);
            SolverStats.lazyKind(declKind(), 3);
        }
        return null;
    }

    /** Our creatures in any of this declaration's options: the attackers a neighbouring attack may add. */
    private List<Card> lazyAttackers = List.of();
    /** Candidate neighbour responses one option checks at most: each costs a legality check. */
    private static final int NEIGHBOUR_TRIES = 12;

    private List<Card[]> neighbourWitness(Combat combat, List<Card> atk, Player opp, Map<Integer, Card> byId) {
        int tries = 0;
        final List<Card> blockers = blockersOf(combat, opp);
        for (Card a : atk) {
            final Set<Integer> sub = new HashSet<>(idSet(atk));
            sub.remove(a.getId());
            if (sub.isEmpty()) {
                continue;
            }
            for (List<List<int[]>> rs : java.util.Arrays.asList(rootWitness.get(sub), ctl.solverMemo.worstResp.get(sub))) {
                if (rs == null) {
                    continue;
                }
                for (List<int[]> ids : rs) {
                    if (++tries > NEIGHBOUR_TRIES) {
                        return null;
                    }
                    final List<Card[]> base = planOf(ids, byId);
                    if (base == null) {
                        continue;
                    }
                    final List<Card[]> plan = new ArrayList<>(base);
                    final Card b = bestSingleBlock(combat, a, blockers, base);
                    if (b != null) {
                        plan.add(new Card[]{a, b});
                    }
                    if (lazyLegal(combat, atk, plan, opp)) {
                        SolverStats.LAZY_FROM.incrementAndGet(2);
                        return plan;
                    }
                }
            }
        }
        final Set<Integer> mine = idSet(atk);
        for (Card x : lazyAttackers) {
            if (mine.contains(x.getId())) {
                continue;
            }
            final Set<Integer> sup = new HashSet<>(mine);
            sup.add(x.getId());
            for (List<List<int[]>> rs : java.util.Arrays.asList(rootWitness.get(sup), ctl.solverMemo.worstResp.get(sup))) {
                if (rs == null) {
                    continue;
                }
                for (List<int[]> ids : rs) {
                    if (++tries > NEIGHBOUR_TRIES) {
                        return null;
                    }
                    final List<int[]> kept = new ArrayList<>(ids.size());
                    for (int[] pr : ids) {
                        if (pr[0] != x.getId()) {
                            kept.add(pr);
                        }
                    }
                    final List<Card[]> plan = planOf(kept, byId);
                    if (plan != null && lazyLegal(combat, atk, plan, opp)) {
                        SolverStats.LAZY_FROM.incrementAndGet(3);
                        return plan;
                    }
                }
            }
        }
        return null;
    }

    /**
     * The defender's best single block on {@code a} from the creatures {@code taken} leaves free, by the band alone: one
     * that kills it and survives, else one that trades, else none (it goes unblocked). Which completion is tried decides
     * only how tight the bound is; its value is the search's.
     */
    private Card bestSingleBlock(Combat combat, Card a, List<Card> blockers, List<Card[]> taken) {
        final Set<Card> used = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        for (Card[] pr : taken) {
            used.add(pr[1]);
        }
        Card trade = null;
        for (Card b : blockers) {
            if (used.contains(b) || !canBlockNow(a, b, combat)) {
                continue;
            }
            final Band bd = band(combat, a, List.of(b));
            if (bd.aDies() && bd.deadBlockers().isEmpty()) {
                return b;
            }
            if (bd.aDies() && trade == null) {
                trade = b;
            }
        }
        return trade;
    }

    private boolean lazyLegal(Combat combat, List<Card> atk, List<Card[]> plan, Player opp) {
        final Map<Card, List<Card>> by = new HashMap<>();
        final Set<Card> used = new HashSet<>();
        for (Card[] pr : plan) {
            if (!atk.contains(pr[0]) || !opp.equals(pr[1].getController()) || !pr[1].isCreature() || outOfCombat(pr[1])
                    || !used.add(pr[1]) || !canBlockNow(pr[0], pr[1], combat)) {
                return false;          // one attacker per blocker; a multi-block witness is enumerated in full
            }
            by.computeIfAbsent(pr[0], k -> new ArrayList<>()).add(pr[1]);
        }
        final List<Card> blockers = blockersOf(combat, opp);
        for (Map.Entry<Card, List<Card>> e : by.entrySet()) {
            final Card a = e.getKey();
            final int n = e.getValue().size();
            if (n > 2 || !blockableWith(a, n, combat)) {
                return false;
            }
            if (n == 2 && !a.hasKeyword(Keyword.TRAMPLE)
                    && blockableWith(a, 1, combat)) {
                for (Card b : blockers) {          // the search's gang-block rule: only when no single block eats it
                    if (canBlockNow(a, b, combat)) {
                        final Band bd1 = band(combat, a, List.of(b));
                        if (bd1.aDies() && bd1.deadBlockers().isEmpty()) {
                            return false;
                        }
                    }
                }
            }
        }
        for (Card b : blockers) {
            if (!used.contains(b)
                    && LureMemo.mustBlock(b, combat, () -> CombatUtil.mustBlockAnAttacker(b, combat, null))) {
                return false;
            }
        }
        if (!groupLegal(plan) || !blockTaxPayable(plan)) {
            return false;
        }
        return plan.isEmpty() || Ablation.off(Ablation.Part.THROWPRUNE, ctl.seatIndex())
                || !pointlessThrow(combat, plan, opp);
    }

    /** Lazy enumeration: option {@code i}'s responses as the per-option loop builds them, replacing the one it held. */
    /**
     * The defender's responses with a token activation made (DefenderTokens): per activation set, the block plans from
     * their blockers less what it taps plus its tokens, kept only where every token blocks, the best {@code k} for them,
     * each outcome starting from the board the activation leaves. Appended to {@code resp}, after the plain responses,
     * so the option's first response -- its bound -- is unchanged. Their rest is not kept for deepening: a deepened plan
     * is built outside this activation's board.
     *
     * <p>The walk gives an attacker at most two blockers, and tokens swarm: so each attacker the tokens can kill only
     * together is also met by the fewest that kill it ({@link #swarmPlans}). The plans are this activation's own walk,
     * never a pre-combat root's shared one: that walk is built from the live board, which holds none of the tokens.
     */
    private void addDefActResponses(Combat combat, List<Card> atk, Player opp, List<Card> oppBlockers, int cap, int k,
                                    List<CombatOverlay> resp) {
        if (defActs.isEmpty() || atk.isEmpty()) {
            return;
        }
        for (DefenderTokens.Act act : defActs) {
            if (outOfCombat(act.host())) {
                continue;                                  // the pre-combat set took its host out (killed, tapped)
            }
            final List<Card> blockers = new ArrayList<>();
            for (Card b : oppBlockers) {
                if (!act.tapped().contains(b.getId())) {
                    blockers.add(b);
                }
            }
            blockers.addAll(act.protos());
            final CombatOverlay base = newOutcome();
            for (int id : act.tapped()) {
                base.tapped.put(id, true);
            }
            base.fieldAdds.computeIfAbsent(opp, x -> new ArrayList<>()).addAll(act.protos());
            base.defAct = act.sel();
            base.defProtos = act.protos();
            actBase = base;
            actTapped = act.tapped();
            actKey = act.key();
            try {
                final List<List<Card[]>> plans0 = new ArrayList<>(blockPlansCapped(combat, atk, blockers, cap));
                plans0.addAll(swarmPlans(combat, atk, act.protos()));
                List<List<Card[]>> plans = plans0;
                plans.removeIf(pl -> !DefenderTokens.allBlock(pl, act.protos()));
                if (plans.size() > k) {
                    plans = pruneForDefender(combat, plans, k, true);
                }
                for (List<Card[]> pl : plans) {
                    resp.add(outcomeOfT(combat, pl));
                }
                DefenderTokens.RESPONSES.addAndGet(plans.size());
            } finally {
                actBase = null;
                actTapped = Set.of();
                actKey = null;
            }
        }
    }

    /**
     * *** TOKENS SWARM. *** Per attacker the tokens can block: the fewest of {@code protos} that kill it together (three
     * or more: one and two are the walk's own), Forge's prediction deciding, and every token left over chumping the
     * other attackers, the most dangerous first, and past them joining the swarm. Not every split of the tokens: a
     * swarm that kills, and the chumps beside it, are the blocks that matter.
     */
    private List<List<Card[]>> swarmPlans(Combat combat, List<Card> atk, List<Card> protos) {
        final List<List<Card[]>> out = new ArrayList<>();
        final int n = protos.size();
        if (n < 3) {
            return out;
        }
        final List<Card> byThreat = new ArrayList<>(atk);
        byThreat.sort((x, y) -> Integer.compare(CardStats.damage(y) * 4 + y.getCMC(), CardStats.damage(x) * 4 + x.getCMC()));
        for (Card a : atk) {
            if (!canBlockNow(a, protos.get(0), combat)) {
                continue;
            }
            int k = -1;
            for (int j = 3; j <= n && k < 0; j++) {
                if (band(combat, a, protos.subList(0, j)).aDies()) {
                    k = j;
                }
            }
            if (k < 0) {
                continue;
            }
            final List<Card[]> plan = new ArrayList<>();
            for (int j = 0; j < k; j++) {
                plan.add(new Card[]{a, protos.get(j)});
            }
            int next = k;
            for (Card o : byThreat) {
                if (next < n && o != a && canBlockNow(o, protos.get(next), combat)) {
                    plan.add(new Card[]{o, protos.get(next++)});
                }
            }
            while (next < n) {
                plan.add(new Card[]{a, protos.get(next++)});
            }
            out.add(plan);
            DefenderTokens.SWARMS.incrementAndGet();
        }
        return out;
    }

    /**
     * *** AN OPTION'S LATER RESPONSES GET THEIR TRICK GAMES WHEN THE OPTION IS REFINED. *** The option loop builds the
     * game of each option's first response only -- its bound -- and leaves the rest of its kept responses as composed
     * outcomes, here, until something reads their games: the refine scoring the option, a crack-back verdict, a rule
     * valuing it exactly. Nearly every option is cut on its first response, and the games of the rest were built for
     * nothing. A deferred outcome is never valued: whatever resolves trick games ({@link #resolveAt},
     * {@link #resolveSpans}) builds them first, re-declaring the option as the loop had it.
     */
    private final Map<CombatOverlay, Deferred> deferred = new java.util.IdentityHashMap<>();

    /** One option's responses whose trick games wait: the option, its outcomes and their plans, in order. */
    private record Deferred(Combat combat, Player opp, List<Card> atk, List<CombatOverlay> outs,
                            List<List<Card[]>> plans) {
    }

    private void buildDeferred(Deferred d) {
        for (CombatOverlay o : d.outs()) {
            deferred.remove(o);
        }
        final Combat c = d.combat();
        for (Card x : c.getAttackers()) {
            if (me.equals(x.getController())) {
                throw new IllegalStateException("a deferred trick game built while an attack option is declared");
            }
        }
        SolverStats.TRICKS_DEFERRED_BUILT.addAndGet(d.outs().size());
        try {
            declareOption(c, d.atk(), d.opp());
            combatChanged();
            LureMemo.begin();
            for (int k = 0; k < d.outs().size(); k++) {
                buildTricks(c, d.plans().get(k), d.outs().get(k));
            }
        } finally {
            LureMemo.end();
            for (Card a : d.atk()) {
                c.removeFromCombat(a);
            }
            combatChanged();
        }
    }

    /** The deferred trick games of the outcomes at {@code positions} of {@code outs}, built now. */
    private void ensureBuilt(List<CombatOverlay> outs, Iterable<Integer> positions) {
        if (deferred.isEmpty()) {
            return;
        }
        for (int k : positions) {
            final Deferred d = deferred.get(outs.get(k));
            if (d != null) {
                buildDeferred(d);
            }
        }
    }

    private void ensureBuilt(List<CombatOverlay> outs, int[] sp) {
        if (deferred.isEmpty()) {
            return;
        }
        for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
            final Deferred d = deferred.get(outs.get(k));
            if (d != null) {
                buildDeferred(d);
            }
        }
    }

    /**
     * *** AN OPTION OPEN TO A LETHAL CRACK-BACK IS DROPPED WHEN IT IS FIRST COMPARED. *** Open (openOnTrusted) needs
     * every response's trick game, so it is decided for an option the first time the search compares it -- refining it,
     * naming it runner-up, deepening it, taking it as an alternative -- and never for an option every comparison passes
     * by. An open option leaves the comparison as one dropped before valuation did; if every option is open, none is
     * dropped ({@link #crackAllOpen}).
     */
    private boolean crackLazy;
    private boolean crackAllOpen;
    private Player crackOpp;
    private final Set<List<Card>> crackChecked = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    private final Set<List<Card>> crackOpen = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());

    private boolean openNow(int i) {
        if (!crackLazy) {
            return false;
        }
        final List<Card> atk = opts.legal.get(i);
        if (crackChecked.contains(atk)) {
            return crackOpen.contains(atk);
        }
        final long tc = System.nanoTime();
        ensureBuilt(opts.outs, opts.span.get(i));
        final boolean open = openOnTrusted(opts.outs, opts.span.get(i), crackOpp);
        crackChecked.add(atk);
        if (open) {
            crackOpen.add(atk);
            SolverStats.CRACK_FIRST_DROPPED.incrementAndGet();
        }
        dCrack += System.nanoTime() - tc;
        return open;
    }

    /** Every option open to a crack-back: none is dropped, and the leader is not checked again (CRACK_FIRST_ALL). */
    private void crackAllNowOpen() {
        SolverStats.CRACK_FIRST_DROPPED.addAndGet(-crackOpen.size());   // none was dropped after all
        crackLazy = false;
        crackAllOpen = true;
        crackOpen.clear();
        crackChecked.clear();
        SolverStats.CRACK_FIRST_ALL.incrementAndGet();
    }

    /** Is there an option besides {@code best} not open to a crack-back (what legal.size() > 1 read once open ones were dropped)? */
    private boolean anotherLive(int best) {
        final int n = opts.legal.size();
        for (int i = 0; i < n; i++) {
            if (i != best && !openNow(i)) {
                return true;
            }
        }
        return false;
    }

    /** Every option open to a crack-back (each checked). */
    private boolean allOpenNow() {
        for (int i = 0; i < opts.legal.size(); i++) {
            if (!openNow(i)) {
                return false;
            }
        }
        return true;
    }

    /** {@link #runnerUp} over options not open to a crack-back: an open one met on the way is dropped from {@code conf}. */
    private float liveRunnerUp(float[] conf, int lead) {
        while (true) {
            int r = -1;
            for (int i = 0; i < conf.length; i++) {
                if (i != lead && (r < 0 || conf[i] > conf[r])) {
                    r = i;
                }
            }
            if (r < 0 || conf[r] == Float.NEGATIVE_INFINITY) {
                return Float.NEGATIVE_INFINITY;
            }
            if (openNow(r)) {
                conf[r] = Float.NEGATIVE_INFINITY;
                continue;
            }
            return conf[r];
        }
    }

    private void materialize(Combat combat, Player opp, List<CombatOverlay> outs, List<int[]> span,
                             List<List<Card>> legal, int i) {
        final List<Card> atk = legal.get(i);
        SolverStats.LAZY_MATERIALIZED.incrementAndGet();
        lazyOpts.remove(atk);
        final List<CombatOverlay> resp = new ArrayList<>();
        final List<List<Card[]>> keptPlans = new ArrayList<>();
        int generated = 1;
        int capHere = 0;
        int nPlans = 1;
        try {
            declareOption(combat, atk, opp);
            combatChanged();
            LureMemo.begin();
            final List<Card> oppBlockers = blockersOf(combat, opp);
            capHere = Math.min(MAX_PLANS, Math.max(40, TOTAL_PLANS / Math.max(1, lazyNOptions)));
            final Ranked rk = oppBlockers.isEmpty()
                    ? new Ranked(List.of(List.of()), 1, false, null, null, null)
                    : rankForOption(combat, atk, oppBlockers, capHere, lazyPerOption);
            final List<List<Card[]>> plans = rk.kept();
            generated = rk.generated();
            if (rk.cut() && !oppBlockers.isEmpty()) {
                regrowCap.put(atk, capHere);
                regrowBlockers.put(atk, oppBlockers);
            }
            keepRest(atk, rk);
            nPlans = plans.size();
            final List<CombatOverlay> all = new ArrayList<>(plans.size());
            for (List<Card[]> p : plans) {
                all.add(outcomeOfT(combat, p, rk.builtOf(p)));
            }
            addDefActResponses(combat, atk, opp, oppBlockers, capHere, lazyPerOption, all);
            resolvePending(all);
            for (int k = 0; k < all.size(); k++) {
                resp.add(all.get(k));
                if (k < plans.size()) {
                    keptPlans.add(plans.get(k));
                }
            }
        } finally {
            LureMemo.end();
            for (Card a : atk) {
                combat.removeFromCombat(a);
            }
            combatChanged();
        }
        replaceOption(outs, span, i, resp);
        lazyFull.put(atk, resp);
        if (opts.stPlans != null && opts.stPlans.size() == legal.size()) {
            opts.stPlans.set(i, keptPlans);
            opts.stOpt.set(i, new int[]{generated, capHere, nPlans, keptPlans.size()});
        }
    }

    /**
     * Lazy enumeration: option {@code i} enumerated if it still holds one response, before a rule values it exactly.
     * It moves the responses in {@code outs}: an index into it taken before is stale after.
     */
    private void lazyEnsure(Combat combat, Player opp, List<CombatOverlay> outs, List<int[]> span,
                            List<List<Card>> legal, int i, int site) {
        if (lazyOn && lazyOpts.containsKey(legal.get(i))) {
            SolverStats.LAZY_SITE.incrementAndGet(site);
            materialize(combat, opp, outs, span, legal, i);
        }
    }

    /**
     * Lazy enumeration: each option's responses with the lowest TRUE values this search knows -- an ungated one's
     * overlay value, a gated one's rolled value -- the strongest few, into the seat's pool for every later search,
     * dry or declared, here or on a copy, and kept as this search's own for a root's siblings.
     */
    private void recordWorst(List<CombatOverlay> outs, List<int[]> span, List<List<Card>> legal) {
        for (int i = 0; i < legal.size(); i++) {
            final List<Card> atk = legal.get(i);
            if (atk.isEmpty() || !plain(atk) || crackOpen.contains(atk)) {
                continue;
            }
            final int[] sp = span.get(i);
            final List<Object[]> valued = new ArrayList<>();
            for (int k = sp[0]; k < sp[0] + sp[1]; k++) {
                final CombatOverlay o = outs.get(k);
                if (deferred.containsKey(o) || (lazyTricks && pending.containsKey(o))) {
                    continue;                                  // never valued: its as-declared key's value is not its own
                }
                final Float v = gated(o) ? rollMemo.get(o.rollKey)
                        : valueMemo.get(outKey(o, false));
                if (v != null && !Float.isInfinite(v) && !Float.isNaN(v) && o.plan != null) {
                    valued.add(new Object[]{v, o});
                }
            }
            if (valued.isEmpty()) {
                continue;
            }
            valued.sort((x, y) -> Float.compare((Float) x[0], (Float) y[0]));
            final List<List<int[]>> found = new ArrayList<>(KEPT_RESPONSES);
            for (Object[] x : valued) {
                final List<int[]> r = pairIds(((CombatOverlay) x[1]).plan);
                if (found.size() < KEPT_RESPONSES && found.stream().noneMatch(y -> samePlan(y, r))) {
                    found.add(r);
                }
            }
            final Set<Integer> key = idSet(atk);
            ctl.solverMemo.remember(key, found);
            deferredWorst.put(key, found);
        }
    }

    /** Replaces option {@code oi}'s responses, keeping every option's responses contiguous in {@code outs}. */
    private static void replaceOption(List<CombatOverlay> outs, List<int[]> span, int oi, List<CombatOverlay> with) {
        final List<CombatOverlay> o2 = new ArrayList<>(outs.size() + with.size());
        for (int i = 0; i < span.size(); i++) {
            final int[] sp = span.get(i);
            final int at = o2.size();
            if (i == oi) {
                o2.addAll(with);
            } else {
                o2.addAll(outs.subList(sp[0], sp[0] + sp[1]));
            }
            span.set(i, new int[]{at, o2.size() - at});
        }
        outs.clear();
        outs.addAll(o2);
    }

    /** Appends responses to option {@code oi}, keeping every option's responses contiguous in {@code outs}. */
    private static void extendOption(List<CombatOverlay> outs, List<int[]> span, int oi, List<CombatOverlay> more) {
        final List<CombatOverlay> o2 = new ArrayList<>(outs.size() + more.size());
        for (int i = 0; i < span.size(); i++) {
            final int[] sp = span.get(i);
            final int at = o2.size();
            o2.addAll(outs.subList(sp[0], sp[0] + sp[1]));
            if (i == oi) {
                o2.addAll(more);
            }
            span.set(i, new int[]{at, o2.size() - at});
        }
        outs.clear();
        outs.addAll(o2);
    }

    /**
     * Dominance first: removes from {@code distinct} (and its scores {@code sc}, my material/life view) every plan
     * whose outcome the opponent, choosing, finds dominated by another's. Walked best-for-the-opponent first, so a
     * dominator is met before what it dominates and each outcome is tested only against the undominated ones kept so
     * far (dominance is transitive). Gated outcomes are kept and never used to drop another.
     */
    private void dropDominated(Combat combat, List<List<Card[]>> plans, List<Integer> distinct, List<Double> sc,
                               Map<Integer, CombatOverlay> built) {
        Player chooser = null;                             // the blockers' controller: the opponent, defending
        for (int t = 0; t < distinct.size() && chooser == null; t++) {
            final List<Card[]> p = plans.get(distinct.get(t));
            if (!p.isEmpty()) {
                chooser = p.get(0)[1].getController();
            }
        }
        if (chooser == null) {
            return;
        }
        final Integer[] ord = new Integer[distinct.size()];
        for (int t = 0; t < ord.length; t++) {
            ord[t] = t;
        }
        java.util.Arrays.sort(ord, (x, y) -> Double.compare(sc.get(x), sc.get(y)));   // lowest for me = best for them
        final List<CombatOverlay> front = DOM_SIG_AUDIT ? new ArrayList<>() : null;   // the audit's overlays
        final DomIndex dx = new DomIndex(chooser);
        final List<DomSig> frontSig = new ArrayList<>();
        final boolean[] drop = new boolean[ord.length];
        for (int t : ord) {
            if (trickable(plans.get(distinct.get(t)))) {
                continue;                                      // a trick may change it: never dropped as declared
            }
            final CombatOverlay built0 = built == null ? null : built.get(distinct.get(t));
            final CombatOverlay o = built0 != null ? built0 : outcomeOf0(combat, plans.get(distinct.get(t)));
            if (gated(o)) {
                continue;
            }
            boolean dominated = false;
            final DomSig so = dx.sig(o);
            for (int f = 0; f < frontSig.size(); f++) {
                final boolean d = dx.dominates(frontSig.get(f), so);
                if (DOM_SIG_AUDIT) {
                    SolverStats.DOM_SIG_AUDITED.incrementAndGet();
                    if (d != dominates(front.get(f), o, chooser) && SolverStats.DOM_SIG_MISMATCH.incrementAndGet() <= 20) {
                        System.out.println("[domsig] MISMATCH signature says " + d + " for "
                                + LogTag.where(me.getGame()));
                        System.out.flush();
                    }
                }
                if (d) {
                    dominated = true;
                    break;
                }
            }
            if (dominated) {
                drop[t] = true;
            } else {
                frontSig.add(so);
                if (front != null) {
                    front.add(o);
                }
            }
        }
        for (int t = ord.length - 1; t >= 0; t--) {
            if (drop[t]) {
                distinct.remove(t);
                sc.remove(t);
            }
        }
    }

    // ================================================================== judge-table cut (count only)


    private static double pearson(double[] a, double[] b) {
        double ma = 0, mb = 0;
        for (int i = 0; i < a.length; i++) {
            ma += a[i] / a.length;
            mb += b[i] / b.length;
        }
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < a.length; i++) {
            ab += (a[i] - ma) * (b[i] - mb);
            aa += (a[i] - ma) * (a[i] - ma);
            bb += (b[i] - mb) * (b[i] - mb);
        }
        return aa == 0 || bb == 0 ? 0 : ab / Math.sqrt(aa * bb);
    }

    private static double atanhJ(double v) {
        final double c = Math.max(-0.999, Math.min(0.999, v));
        return 0.5 * Math.log((1 + c) / (1 - c));
    }

    private void countJudgeTable(Combat combat, List<List<Card[]>> plans, List<Integer> distinct, List<Double> sc,
                                 int k, boolean defenderIsOpponent) {
        final String fmt = JudgeTable.format();
        if (fmt == null) {
            return;
        }
        final int n = distinct.size();
        final int ch = defenderIsOpponent ? 0 : 1;
        // chooser-oriented: the opponent picks what is worst for me, we pick what is best
        final double sgn = defenderIsOpponent ? -1 : 1;
        final List<CombatOverlay> outs = new ArrayList<>(n);
        final double[] tab = new double[n];
        int tBest = 0;
        for (int t = 0; t < n; t++) {
            final CombatOverlay o = outcomeOf0(combat, plans.get(distinct.get(t)));
            outs.add(o);
            tab[t] = sgn * JudgeTable.score(fmt, o, me);
            if (tab[t] > tab[tBest]) {
                tBest = t;
            }
        }
        // today's cut keeps the first k by the heuristic, chooser-oriented the same way
        final Integer[] hOrd = new Integer[n];
        for (int t = 0; t < n; t++) {
            hOrd[t] = t;
        }
        java.util.Arrays.sort(hOrd, (x, y) -> Double.compare(sgn * sc.get(y), sgn * sc.get(x)));
        final Set<Integer> hKept = new HashSet<>();
        for (int i = 0; i < Math.min(k, n); i++) {
            hKept.add(hOrd[i]);
        }
        final double top = tab[tBest];
        final long[] pruned = new long[SolverDiagnostics.JT_DELTAS.length];
        for (int t = 0; t < n; t++) {
            for (int d = 0; d < SolverDiagnostics.JT_DELTAS.length; d++) {
                if (top - tab[t] > SolverDiagnostics.JT_DELTAS[d]) {
                    pruned[d]++;
                }
            }
        }
        // the judge on a sample: all of a small list; else the two cut bests and a seeded random rest
        final List<Integer> sample = new ArrayList<>();
        if (n <= SolverDiagnostics.JT_SAMPLE) {
            for (int t = 0; t < n; t++) {
                sample.add(t);
            }
        } else {
            final Set<Integer> s = new java.util.LinkedHashSet<>(List.of(tBest, hOrd[0]));
            final java.util.Random rng = new java.util.Random(31L * n + combat.getAttackers().size());
            while (s.size() < SolverDiagnostics.JT_SAMPLE) {
                s.add(rng.nextInt(n));
            }
            sample.addAll(s);
        }
        final List<CombatOverlay> so = new ArrayList<>(sample.size());
        for (int t : sample) {
            so.add(outs.get(t));
        }
        final float[] v = PreCombat.withoutEot(() -> pcv(so));
        double jBest = Double.NEGATIVE_INFINITY;
        int jArg = -1;
        final double[] j = new double[sample.size()];
        for (int i = 0; i < j.length; i++) {
            j[i] = sgn * atanhJ(v[i]);
            if (j[i] > jBest) {
                jBest = j[i];
                jArg = sample.get(i);
            }
        }
        final double[] loss = new double[SolverDiagnostics.JT_DELTAS.length];
        for (int d = 0; d < SolverDiagnostics.JT_DELTAS.length; d++) {
            double keptBest = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < j.length; i++) {
                if (top - tab[sample.get(i)] <= SolverDiagnostics.JT_DELTAS[d]) {
                    keptBest = Math.max(keptBest, j[i]);
                }
            }
            loss[d] = jBest - keptBest;
        }
        double hKeptBest = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < j.length; i++) {
            if (hKept.contains(sample.get(i))) {
                hKeptBest = Math.max(hKeptBest, j[i]);
            }
        }
        final double hLoss = jBest - hKeptBest;
        final double bestGap = top - tab[jArg];
        // the table cut at a fixed size, like today's: its first k (today's size), 8 and 16 responses
        final Integer[] tOrd = new Integer[n];
        for (int t = 0; t < n; t++) {
            tOrd[t] = t;
        }
        java.util.Arrays.sort(tOrd, (x, y) -> Double.compare(tab[y], tab[x]));
        final int[] tRank = new int[n];
        for (int r = 0; r < n; r++) {
            tRank[tOrd[r]] = r;
        }
        final int[] sizes = {Math.min(k, n), 8, 16};
        final double[] topLoss = new double[sizes.length];
        for (int z = 0; z < sizes.length; z++) {
            double kb = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < j.length; i++) {
                if (tRank[sample.get(i)] < sizes[z]) {
                    kb = Math.max(kb, j[i]);
                }
            }
            topLoss[z] = jBest - kb;
        }
        // one line per list, flushed: a run stopped early still shows every list it measured
        // agreement over the valued sample, chooser-oriented: the judge against the table and against the heuristic
        final double[] tS = new double[j.length];
        final double[] hS = new double[j.length];
        for (int i = 0; i < j.length; i++) {
            tS[i] = tab[sample.get(i)];
            hS[i] = sgn * sc.get(sample.get(i));
        }
        final StringBuilder sb = new StringBuilder("  [jtcount] ").append(defenderIsOpponent ? "opp-defends" : "we-block")
                .append(String.format(" corr(judge,table) %+.3f corr(judge,heuristic) %+.3f", pearson(j, tS),
                        pearson(j, hS)))
                .append(" distinct ").append(n).append(" valued ").append(j.length).append(" heuristic-keeps ")
                .append(Math.min(k, n)).append(String.format(" judge-best table-gap %.3f heuristic-loss %.3f"
                                + " table-top-k-loss %.3f table-top8-loss %.3f table-top16-loss %.3f", bestGap, hLoss,
                        topLoss[0], topLoss[1], topLoss[2])).append(" | pruned/loss by delta");
        for (int d = 0; d < SolverDiagnostics.JT_DELTAS.length; d++) {
            sb.append(String.format(" %.1f:%d/%.3f", SolverDiagnostics.JT_DELTAS[d], pruned[d], loss[d]));
        }
        System.out.println(sb.append(LogTag.where(me.getGame())));
        if (!defenderIsOpponent && bestGap > 0.5 && SolverDiagnostics.JT_TRACED.incrementAndGet() <= 12) {
            for (int[] w : new int[][]{{tBest, 0}, {jArg, 1}}) {
                final CombatOverlay o = outs.get(w[0]);
                final int si = sample.indexOf(w[0]);
                final StringBuilder g = new StringBuilder();
                for (Card c : o.goneCards()) {
                    g.append(c.getController().equals(me) ? " ours:" : " theirs:").append(c.getName()).append(' ')
                            .append(c.getNetPower()).append('/').append(c.getNetToughness());
                }
                final StringBuilder lf = new StringBuilder();
                for (Map.Entry<Player, Integer> e : o.life.entrySet()) {
                    lf.append(e.getKey().equals(me) ? " our life " : " their life ").append(e.getKey().getLife())
                            .append("->").append(e.getValue());
                }
                System.out.println(String.format("    [jttrace] %s table %+.3f judge %s |%s |%s | %s",
                        w[1] == 0 ? "TABLE-BEST" : "JUDGE-BEST", tab[w[0]], si < 0 ? "n/a" : String.format("%+.3f (raw %+.4f)",
                                j[si], v[si]), lf, g, describe(plans.get(distinct.get(w[0])), combat.getAttackers())));
            }
        }
        System.out.flush();
        synchronized (SolverDiagnostics.JT_LISTS) {
            SolverDiagnostics.JT_LISTS[ch]++;
            SolverDiagnostics.JT_DISTINCT[ch] += n;
            SolverDiagnostics.JT_VALUED[ch] += j.length;
            SolverDiagnostics.JT_HEUR_KEPT[ch] += Math.min(k, n);
            SolverDiagnostics.JT_HEUR_LOSS[ch] += hLoss;
            if (hLoss > 0) {
                SolverDiagnostics.JT_HEUR_BEST_CUT[ch]++;
            }
            for (int d = 0; d < SolverDiagnostics.JT_DELTAS.length; d++) {
                SolverDiagnostics.JT_PRUNED[ch][d] += pruned[d];
                SolverDiagnostics.JT_LOSS[ch][d] += loss[d];
                if (loss[d] > 0) {
                    SolverDiagnostics.JT_BEST_CUT[ch][d]++;
                }
            }
        }
    }


    /**
     * -Daz.deathprobe=1: DOES A VALUE NET SAY A CREATURE DYING IS GOOD FOR ITS OWN CONTROLLER? At each attack
     * declaration every creature on the battlefield is removed alone (its auras with it, nothing else changed), and
     * the board valued four ways: by the solver's value net and by the seat's policy net's value head, with the
     * creature in its owner's graveyard and with it gone from every zone. Each arm is compared with the SAME net's
     * value of the unchanged board, from the controller's side: positive = that net prefers the creature gone.
     * Bypasses the solver's value memo, which is keyed by state alone and must not mix two nets' values.
     */
    private void deathProbe() {
        final List<Card> cs = new ArrayList<>();
        for (Card c : me.getGame().getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature()) {
                cs.add(c);
            }
        }
        if (cs.isEmpty() || agent == null) {
            return;
        }
        final float[][] v = new float[SolverDiagnostics.PROBE_ARMS.length][];
        for (int arm = 0; arm < SolverDiagnostics.PROBE_ARMS.length; arm++) {
            final List<CombatOverlay> outs = new ArrayList<>(cs.size() + 1);
            outs.add(new CombatOverlay());
            for (Card c : cs) {
                final CombatOverlay o = new CombatOverlay();
                o.exileGone = arm % 2 == 1;
                o.kill(c);
                outs.add(o);
            }
            agent.valuer().probePolicyValue = arm >= 2;
            try {
                v[arm] = pcv(outs);
            } finally {
                agent.valuer().probePolicyValue = false;
            }
        }
        for (int i = 0; i < cs.size(); i++) {
            final Card c = cs.get(i);
            final boolean mine = me.equals(c.getController());
            final int pw = c.getNetPower();
            final String pb = pw <= 0 ? "power <=0" : pw == 1 ? "power 1" : pw == 2 ? "power 2" : pw <= 4 ? "power 3-4" : "power 5+";
            final double[] card = SolverDiagnostics.DEATH_BY.computeIfAbsent(c.getName(), k -> new double[1 + 2 * SolverDiagnostics.PROBE_ARMS.length]);
            final double[] pwr = SolverDiagnostics.DEATH_BY_POWER.computeIfAbsent(pb, k -> new double[1 + 2 * SolverDiagnostics.PROBE_ARMS.length]);
            for (double[] t : new double[][]{card, pwr}) {
                synchronized (t) {
                    t[0]++;
                    for (int arm = 0; arm < SolverDiagnostics.PROBE_ARMS.length; arm++) {
                        final double dlt = (mine ? 1 : -1) * (v[arm][i + 1] - v[arm][0]);
                        t[1 + 2 * arm] += dlt > 1e-4 ? 1 : 0;
                        t[2 + 2 * arm] += dlt;
                    }
                }
            }
            synchronized (SolverDiagnostics.DEATH_TOT) {
                for (int arm = 0; arm < SolverDiagnostics.PROBE_ARMS.length; arm++) {
                    final double dlt = (mine ? 1 : -1) * (v[arm][i + 1] - v[arm][0]);
                    final int o = 5 * arm;
                    SolverDiagnostics.DEATH_TOT[o]++;
                    SolverDiagnostics.DEATH_TOT[o + 1] += dlt > 1e-4 ? 1 : 0;
                    SolverDiagnostics.DEATH_TOT[o + 2] += dlt;
                    SolverDiagnostics.DEATH_TOT[o + 3] += mine ? 1 : 0;
                    SolverDiagnostics.DEATH_TOT[o + 4] += mine && dlt > 1e-4 ? 1 : 0;
                }
            }
        }
    }

    /**
     * The dominance filter's test: {@link #dominates} on each outcome's signature, built once per outcome per response
     * list instead of re-derived from its maps for every pair it is compared in: its tapped map and phase as an interned
     * id, its deaths as a bitmask over the list's cards, life per player, damage per card. The same tests, so the same
     * answers; -Daz.domsigaudit runs both on every pair and counts disagreements.
     */
    static final boolean DOM_SIG_AUDIT = AzFlags.on("domsigaudit");

    /** One outcome, as {@link DomIndex#dominates} reads it. */
    private static final class DomSig {
        int tapped;                 // the list's id for (tapped map, phase)
        long[] gone;                // over the list's card index: the outcome's gone ids (membership)
        long[] walk;                // its goneCards' ids (the cards dominates walks)
        int[] life;                 // per game player: its life after the outcome
        int[] dmg;                  // over the list's card index: damage, or -1 for no entry
    }

    /**
     * One response list's card index and interned tapped maps. A card's controller is read once: from the outcome's
     * dead Card for the death tests (as dominates reads goneCards), from the game for the damage test (as it reads
     * findById).
     */
    private final class DomIndex {
        final Player p;
        final List<Player> players;
        final Map<Integer, Integer> idx = new HashMap<>();
        final Map<java.util.List<Object>, Integer> tappedIds = new HashMap<>();
        long[] ownGone = new long[1];               // index's dead card is p's
        boolean[] dmgKnown = new boolean[64];       // findById found the card
        boolean[] dmgOwn = new boolean[64];         // and it is p's

        DomIndex(Player p) {
            this.p = p;
            this.players = new ArrayList<>(me.getGame().getPlayers());
        }

        private int index(int id) {
            Integer i = idx.get(id);
            if (i == null) {
                i = idx.size();
                idx.put(id, i);
                if ((i >> 6) >= ownGone.length) {
                    ownGone = java.util.Arrays.copyOf(ownGone, ownGone.length * 2);
                }
                if (i >= dmgKnown.length) {
                    dmgKnown = java.util.Arrays.copyOf(dmgKnown, dmgKnown.length * 2);
                    dmgOwn = java.util.Arrays.copyOf(dmgOwn, dmgOwn.length * 2);
                }
                final Card c = me.getGame().findById(id);
                dmgKnown[i] = c != null;
                dmgOwn[i] = c != null && p.equals(c.getController());
            }
            return i;
        }

        DomSig sig(CombatOverlay o) {
            final DomSig s = new DomSig();
            s.tapped = tappedIds.computeIfAbsent(java.util.List.of(o.tapped, String.valueOf(o.phase)), k -> tappedIds.size());
            final java.util.List<int[]> marks = new ArrayList<>();
            final java.util.List<int[]> ids = new ArrayList<>();
            for (int id : o.gone) {
                ids.add(new int[]{index(id)});
            }
            for (Card c : o.goneCards()) {
                final int i = index(c.getId());
                if ((i >> 6) >= ownGone.length) {
                    ownGone = java.util.Arrays.copyOf(ownGone, (i >> 6) + 1);
                }
                if (p.equals(c.getController())) {
                    ownGone[i >> 6] |= 1L << (i & 63);
                }
                marks.add(new int[]{i});
            }
            final java.util.List<int[]> dm = new ArrayList<>();
            for (Map.Entry<Integer, Integer> e : o.damage.entrySet()) {
                dm.add(new int[]{index(e.getKey()), e.getValue()});
            }
            final int n = idx.size();
            s.gone = new long[(n >> 6) + 1];
            s.walk = new long[(n >> 6) + 1];
            for (int[] m : ids) {
                s.gone[m[0] >> 6] |= 1L << (m[0] & 63);
            }
            for (int[] m : marks) {
                s.walk[m[0] >> 6] |= 1L << (m[0] & 63);
            }
            s.dmg = new int[n];
            java.util.Arrays.fill(s.dmg, -1);
            for (int[] d : dm) {
                s.dmg[d[0]] = d[1];
            }
            s.life = new int[players.size()];
            for (int q = 0; q < s.life.length; q++) {
                final Player pl = players.get(q);
                s.life[q] = o.life.getOrDefault(pl, pl.getLife());
            }
            return s;
        }

        private boolean bit(long[] m, int i) {
            return (i >> 6) < m.length && (m[i >> 6] & 1L << (i & 63)) != 0;
        }

        /** {@link #dominates}(a, b, p) on the two signatures. */
        boolean dominates(DomSig a, DomSig b) {
            if (a.tapped != b.tapped) {
                return false;
            }
            boolean differ = false;
            final int w = Math.max(a.gone.length, b.gone.length);
            for (int k = 0; k < w; k++) {
                final long ga = k < a.gone.length ? a.gone[k] : 0L;
                final long gb = k < b.gone.length ? b.gone[k] : 0L;
                final long wa = k < a.walk.length ? a.walk[k] : 0L;
                final long wb = k < b.walk.length ? b.walk[k] : 0L;
                final long own = k < ownGone.length ? ownGone[k] : 0L;
                final long onlyA = wa & ~gb;                 // deaths only A has: must be the opponent's
                final long onlyB = wb & ~ga;                 // deaths only B has: must be p's own
                if ((onlyA & own) != 0 || (onlyB & ~own) != 0) {
                    return false;
                }
                differ |= (onlyA | onlyB) != 0;
            }
            for (int q = 0; q < a.life.length; q++) {
                if (a.life[q] != b.life[q]) {
                    if (p.equals(players.get(q)) ? a.life[q] < b.life[q] : a.life[q] > b.life[q]) {
                        return false;
                    }
                    differ = true;
                }
            }
            final int n = Math.max(a.dmg.length, b.dmg.length);
            for (int i = 0; i < n; i++) {
                final int da = i < a.dmg.length ? a.dmg[i] : -1;
                final int db = i < b.dmg.length ? b.dmg[i] : -1;
                if (da == db || bit(a.gone, i) || bit(b.gone, i)) {
                    continue;                                // damage on a creature dead in either is not compared
                }
                if (!dmgKnown[i] || da < 0 || db < 0) {
                    return false;                            // a damage entry only one side has: not comparable
                }
                if (dmgOwn[i] ? da > db : da < db) {
                    return false;
                }
                differ = true;
            }
            return differ;
        }
    }

    /**
     * Is A at least as good as B for {@code p} in every recorded respect, and different? Every death A adds is an
     * opponent's creature, every death A avoids is the chooser's, the chooser's life is no lower and the opponent's no
     * higher, the chooser's survivors carry no more damage and the opponent's no less, and taps and phase are the same.
     * Under a value that is monotone in those facts B is never the choice; the value net is not guaranteed monotone, so
     * this is an assumption about it.
     */
    private boolean dominates(CombatOverlay a, CombatOverlay b, Player p) {
        if (!a.tapped.equals(b.tapped) || !java.util.Objects.equals(a.phase, b.phase)) {
            return false;
        }
        boolean differ = false;
        for (Card c : a.goneCards()) {                       // deaths only A has: must be the opponent's
            if (!b.gone.contains(c.getId())) {
                if (p.equals(c.getController())) {
                    return false;
                }
                differ = true;
            }
        }
        for (Card c : b.goneCards()) {                       // deaths only B has: must be p's own
            if (!a.gone.contains(c.getId())) {
                if (!p.equals(c.getController())) {
                    return false;
                }
                differ = true;
            }
        }
        final java.util.Set<Player> players = new HashSet<>(a.life.keySet());
        players.addAll(b.life.keySet());
        for (Player q : players) {
            final int la = a.life.getOrDefault(q, q.getLife());
            final int lb = b.life.getOrDefault(q, q.getLife());
            if (la != lb) {
                if (p.equals(q) ? la < lb : la > lb) {
                    return false;
                }
                differ = true;
            }
        }
        final java.util.Set<Integer> ids = new HashSet<>(a.damage.keySet());
        ids.addAll(b.damage.keySet());
        for (int id : ids) {
            if (a.gone.contains(id) || b.gone.contains(id)) {
                continue;                                    // damage on a creature dead in either is not compared
            }
            final int da = a.damage.getOrDefault(id, -1);
            final int db = b.damage.getOrDefault(id, -1);
            if (da == db) {
                continue;
            }
            final Card c = me.getGame().findById(id);
            if (c == null || da < 0 || db < 0) {
                return false;                                // a damage entry only one side has: not comparable
            }
            if (p.equals(c.getController()) ? da > db : da < db) {
                return false;
            }
            differ = true;
        }
        return differ;
    }

    /** Material + life from my side: creature value lost by them minus by me, plus life swing. */
    private double heuristicForMe(CombatOverlay o) {
        double s = 0;
        for (Card c : o.goneCards()) {
            if (c.isCreature()) {
                s += (me.equals(c.getController()) ? -1 : 1) * cheap(c);
            }
        }
        for (Map.Entry<Player, Integer> e : o.life.entrySet()) {
            s += (e.getKey().equals(me) ? 1 : -1) * 15.0 * (e.getValue() - e.getKey().getLife());
        }
        // Loyalty lost counts like life lost; a planeswalker removed counts as well as a card, like a creature.
        final Map<Card, Integer> wd = walkerDamage.get(o);
        if (wd != null) {
            for (Map.Entry<Card, Integer> e : wd.entrySet()) {
                final Card w = e.getKey();
                final double sign = me.equals(w.getController()) ? -1 : 1;
                final int loyalty = w.isPlaneswalker() ? w.getCurrentLoyalty() : e.getValue();
                s += sign * 15.0 * Math.min(e.getValue(), loyalty);
                if (o.gone.contains(w.getId())) {
                    s += sign * WALKER_CARD_VALUE;
                }
            }
        }
        return s;
    }

    /** A removed planeswalker's worth as a card in {@link #heuristicForMe}, on the scale of Forge's creature values. */
    private static final double WALKER_CARD_VALUE = 150.0;

    private static String describe(List<Card[]> plan, List<Card> attackers) {
        final StringBuilder sb = new StringBuilder();
        for (Card a : attackers) {
            sb.append(a.getName()).append(' ').append(a.getNetPower()).append('/')
                    .append(a.getNetToughness()).append(" <- ");
            boolean any = false;
            for (Card[] pr : plan) {
                if (pr[0] == a) {
                    sb.append(any ? "+" : "").append(pr[1].getName()).append(' ')
                            .append(pr[1].getNetPower()).append('/').append(pr[1].getNetToughness());
                    any = true;
                }
            }
            sb.append(any ? "" : "unblocked").append(";  ");
        }
        return sb.toString();
    }

    private static float minOf(float[] v) {
        float m = Float.POSITIVE_INFINITY;
        for (float x : v) {
            m = Math.min(m, x);
        }
        return m;
    }

    // ================================================================== helpers

    /**
     * Forge's creature value, cached FOR THIS DECLARATION ONLY. It was in the cross-turn memo until the audit caught
     * a Runeclaw Bear valued differently memo vs fresh: evaluateCreature reads state the card
     * signature does not carry (combat participation among it). It is a cheap heuristic that never showed in a
     * profile, so it is not worth a key I cannot prove.
     */
    private int cheap(Card c) {
        return valueCache.computeIfAbsent(c.getId(), k -> ComputerUtilCard.evaluateCreature(c));
    }

    private final Comparator<Card> CHEAPEST = Comparator.comparingInt(this::cheap);

    /** Structurally identical creatures, grouped; dynamic creatures stand alone. Cheapest first. */
    private List<List<Card>> structuralClasses(List<Card> cards) {
        final Map<String, List<Card>> by = new LinkedHashMap<>();
        for (Card c : cards) {
            by.computeIfAbsent(structuralKey(c), k -> new ArrayList<>()).add(c);
        }
        final List<List<Card>> out = new ArrayList<>(by.values());
        for (List<Card> cls : out) {
            cls.sort(CHEAPEST);
        }
        return out;
    }

    private static final Keyword[] COMBAT_KW = {Keyword.FLYING, Keyword.REACH, Keyword.FIRST_STRIKE,
            Keyword.DOUBLE_STRIKE, Keyword.DEATHTOUCH, Keyword.TRAMPLE, Keyword.LIFELINK,
            Keyword.MENACE, Keyword.VIGILANCE, Keyword.INDESTRUCTIBLE, Keyword.DEFENDER};

    /** A card's interchangeability class: name + structural state (a card with abilities by its twin key). */
    private final Map<Integer, String> clsById;  // from the Live group (searchRoot)

    private String cls(int id) {
        if (clsById.isEmpty()) {
            for (Card c : me.getGame().getCardsIn(ZoneType.Battlefield)) {
                clsById.put(c.getId(), c.getName() + "/" + structuralKey(c) + "/c" + (c.getController() == null ? -1
                        : c.getController().getId()));
            }
        }
        return clsById.getOrDefault(id, "#" + id);
    }

    /** This declaration's interned class keys and texts: a one-to-one numbering, so keys built from it compare alike. */
    private final Map<String, Integer> keyIntern = new HashMap<>();

    private int intern(String s) {
        final Integer i = keyIntern.get(s);
        if (i != null) {
            return i;
        }
        final int n = keyIntern.size();
        keyIntern.put(s, n);
        return n;
    }

    /** An outcome's class-level key (gone, tapped, damage, life, phase) + {@code walker}, as interned numbers. */
    private static final class CompactKey {
        final long[] v;
        final int h;

        CompactKey(long[] v) {
            this.v = v;
            this.h = java.util.Arrays.hashCode(v);
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof CompactKey && ((CompactKey) o).h == h && java.util.Arrays.equals(((CompactKey) o).v, v);
        }

        @Override
        public int hashCode() {
            return h;
        }
    }

    /**
     * An outcome's identity for every set and memo of distinct outcomes in a declaration (the cut, deepening, the value
     * memo): {@link #canonKeyCompact}; {@code walker} appends its loyalty losses. One place, so no two of them can key
     * the same outcome differently.
     */
    private Object outKey(CombatOverlay o, boolean walker) {
        final String w = (walker ? walkerKey(o) : "") + (o.multiBlock == null ? "" : o.multiBlock);
        return canonKeyCompact(o, w);
    }

    /**
     * The post-combat state up to swapping IDENTICAL cards: "a Soldier Token died" whichever one it was. The value
     * net cannot tell those states apart in any way that matters, and id-keyed they were valued once each.
     */
    private CompactKey canonKeyCompact(CombatOverlay o, String walker) {
        final long[] g = new long[o.gone.size()];
        int k = 0;
        for (int id : o.gone) {
            g[k++] = intern(cls(id));
        }
        java.util.Arrays.sort(g);
        final long[] t = new long[o.tapped.size()];
        k = 0;
        for (Map.Entry<Integer, Boolean> e : o.tapped.entrySet()) {
            t[k++] = intern(cls(e.getKey())) * 2L + (e.getValue() ? 1 : 0);
        }
        java.util.Arrays.sort(t);
        final long[] d = new long[o.damage.size()];
        k = 0;
        for (Map.Entry<Integer, Integer> e : o.damage.entrySet()) {
            d[k++] = intern(cls(e.getKey()) + ':' + e.getValue());
        }
        java.util.Arrays.sort(d);
        final long[] l = new long[o.life.size()];
        k = 0;
        for (Map.Entry<Player, Integer> e : o.life.entrySet()) {
            l[k++] = ((long) e.getKey().getId() << 32) | (e.getValue() & 0xffffffffL);
        }
        java.util.Arrays.sort(l);
        final long[] v = new long[6 + g.length + t.length + d.length + l.length];
        k = 0;
        v[k++] = g.length;
        for (long x : g) {
            v[k++] = x;
        }
        v[k++] = t.length;
        for (long x : t) {
            v[k++] = x;
        }
        v[k++] = d.length;
        for (long x : d) {
            v[k++] = x;
        }
        v[k++] = l.length;
        for (long x : l) {
            v[k++] = x;
        }
        v[k++] = intern(String.valueOf(o.phase));
        v[k] = intern(walker);
        if (!o.carryTag.isEmpty()) {
            // a board watcher's carried draws, counters and loyalty are part of the state (carryWatchers)
            final long[] v2 = java.util.Arrays.copyOf(v, v.length + 1);
            v2[v.length] = intern(o.carryTag);
            return new CompactKey(v2);
        }
        return new CompactKey(v);
    }

    private String structuralKey(Card c) {
        final StringBuilder k = new StringBuilder();
        if (isDynamic(c)) {
            k.append('#').append(twinKey(c)).append('/');
        }
        k.append(c.getNetPower()).append('/').append(c.getNetToughness())
                .append('/').append(c.getDamage()).append(c.isTapped() ? 'T' : 'u');
        for (Keyword kw : COMBAT_KW) {
            if (c.hasKeyword(kw)) {
                k.append('+').append(kw.name());
            }
        }
        return k.toString();
    }

    /** A dynamic creature's identity in a class key: its twin key. */
    private String dynId(Card c) {
        return twinKey(c);
    }

    /**
     * *** TWO COPIES OF A CARD IN THE SAME STATE ARE ONE CREATURE TO COMBAT. *** Were a creature with a trigger or an
     * activated ability its own class, by id, a ramp board of Voyaging Satyrs, Coursers and Eidolons would offer every
     * subset of them as a different attack and every one as a different blocker, and fill the plan caps with symmetric
     * duplicates. Copies of one card have the same abilities; what can still tell two apart is their own
     * state, and all of it is in the key: controller, sickness, entering this turn, counters, attachments, every keyword,
     * every ability's text and its activations this turn, face-down, monstrous, chosen colour and type, remembered,
     * imprinted and paired cards, shields. The live stats (power, toughness, damage, tapped) are not here: the callers
     * read them fresh, because a pump on the board for a prediction changes them. Computed once per card per
     * declaration, which never changes the rest during its search.
     */
    private String twinKey(Card c) {
        return twinKeys.computeIfAbsent(c.getId(), id -> twinKey0(c, false));
    }

    private final Map<Integer, String> twinKeys;  // from the Live group (searchRoot)

    /** {@code g}: without ids or player objects (FightTable); "!" when the card links to cards it cannot name by content. */
    private static String twinKey0(Card c, boolean global) {
        try {
            if (global && (c.getRemembered().iterator().hasNext() || !c.getImprintedCards().isEmpty() || c.getPairedWith() != null)) {
                return "!";
            }
            final StringBuilder k = new StringBuilder(160).append(c.getName()).append("|c")
                    .append(c.getController() == null ? -1 : global ? seatOf(c.getController()) : c.getController().getId())
                    .append(c.hasSickness() ? "|S" : "|r");
            final Game g = c.getGame();
            if (g != null && c.getTurnInZone() == g.getPhaseHandler().getTurn()) {
                k.append("|new");
            }
            if (c.isFaceDown()) {
                k.append("|fd");
            }
            if (c.isMonstrous()) {
                k.append("|mon");
            }
            final List<String> cnt = new ArrayList<>();
            for (var e : c.getCounters().entrySet()) {
                cnt.add(e.getElement() + "=" + e.getCount());
            }
            java.util.Collections.sort(cnt);
            k.append("|n").append(cnt);
            if (global) {
                final List<String> attG = new ArrayList<>();
                for (Card x : c.getAttachedCards()) {
                    attG.add(x.getName() + "@" + x.getCurrentState().getStateName() + "/s" + seatOf(x.getController()));
                }
                java.util.Collections.sort(attG);
                k.append("|a").append(attG);
            } else {
                final List<Integer> att = new ArrayList<>();
                for (Card x : c.getAttachedCards()) {
                    att.add(x.getId());
                }
                java.util.Collections.sort(att);
                k.append("|a").append(att);
            }
            final List<String> kws = new ArrayList<>();
            for (var kw : c.getKeywords()) {
                kws.add(kw.getOriginal());
            }
            java.util.Collections.sort(kws);
            k.append("|k").append(kws);
            for (var sa : c.getSpellAbilities()) {
                k.append("|A").append(sa.getDescription()).append('#').append(sa.getActivationsThisTurn());
            }
            for (var t : c.getTriggers()) {
                k.append("|T").append(t);
            }
            for (var st : c.getStaticAbilities()) {
                k.append("|St").append(st);
            }
            k.append("|col").append(c.getChosenColors()).append("|ty").append(c.getChosenType());
            final List<Integer> rem = new ArrayList<>();
            for (Object o : c.getRemembered()) {
                rem.add(o instanceof Card x ? x.getId() : o == null ? 0 : o.hashCode());
            }
            k.append("|rem").append(rem);
            for (Card x : c.getImprintedCards()) {
                k.append("|imp").append(x.getId());
            }
            if (c.getPairedWith() != null) {
                k.append("|pair").append(c.getPairedWith().getId());
            }
            k.append("|sh").append(c.getShieldCount()).append('p').append(c.getPreventNextDamageTotalShields())
                    .append(c.hasBeenDealtDeathtouchDamage() ? 'X' : '-');
            return k.toString();
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.twinKey", e);
            return global ? "!" : "!" + c.getId();           // a state this cannot read keeps the card to itself
        }
    }

    /**
     * Has an ability beyond stats + keywords that could matter in combat: any trigger, or any
     * non-mana activated ability. Conservative -- such a creature is never merged with another.
     */
    private static boolean isDynamic(Card c) {
        try {
            if (!c.getTriggers().isEmpty()) {
                return true;
            }
            for (var sa : c.getSpellAbilities()) {
                if (sa != null && sa.isActivatedAbility() && !sa.isManaAbility()) {
                    return true;
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatSolver.isDynamic", ignored);
            return true;
        }
        return false;
    }

    private static List<Card> attackersAgainst(Combat combat, Player defender) {
        final List<Card> out = new ArrayList<>();
        for (Card a : combat.getAttackers()) {
            final Player p = combat.getDefenderPlayerByAttacker(a);
            if (defender.equals(p)) {
                out.add(a);
            }
        }
        return out;
    }

    private Player defendingPlayer(Combat combat) {
        for (GameEntity d : combat.getDefenders()) {
            if (d instanceof Player && !d.equals(me)) {
                return (Player) d;
            }
        }
        return null;
    }

    private static void apply(Combat combat, List<Card[]> plan) {
        for (Card[] pr : plan) {
            combat.addBlocker(pr[0], pr[1]);
        }
    }

    private static void unapply(Combat combat, List<Card[]> plan) {
        for (Card[] pr : plan) {
            combat.removeBlockAssignment(pr[0], pr[1]);
        }
    }

    private void clearMyBlocks(Combat combat) {
        try {
            for (Card a : new CardCollection(combat.getAttackers())) {
                for (Card b : new CardCollection(combat.getBlockers(a))) {
                    if (me.equals(b.getController())) {
                        combat.removeBlockAssignment(a, b);
                    }
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatSolver.clearMyBlocks", ignored);
        }
    }
}
