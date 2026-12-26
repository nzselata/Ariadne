package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.CombatUtil;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * The swing back: would the defender have lethal on board against us next turn, on the board a combat outcome leaves
 * ({@link #crackbackLethal}), and the per-card reads the next-turn race shares with it -- who can attack next turn, who
 * can block whom, who survives lethal damage, what a side's mana pumps, its board removal and its hand answers do.
 * Static and pure over the board it is given; the combat solver asks it per outcome, the race board per card.
 */
final class CrackBack {

    private CrackBack() {
    }

    static boolean lethalTo(Card src, Card dst) {
        final int p = Math.max(0, CardStats.damage(src));
        return p > 0 && (src.hasKeyword(Keyword.DEATHTOUCH) || p >= dst.getNetToughness() - dst.getDamage());
    }

    static boolean survivesDeath(Card c) {
        return c.hasKeyword(Keyword.INDESTRUCTIBLE) || regenerates(c);
    }

    /**
     * Can this creature regenerate on any turn of a race: a shield already up, or its own regeneration costing no
     * more than its controller's lands (every land untaps each turn, so the question is the land count, not the mana
     * open now).
     */
    private static boolean regenerates(Card c) {
        try {
            if (!LiveMemo.get(c, LiveMemo.SHIELDABLE, c::canBeShielded)) {
                return false;
            }
            if (c.getShieldCount() > 0) {
                return true;
            }
            final Player ctl = c.getController();
            int lands = 0;
            for (Card l : ctl.getCardsIn(ZoneType.Battlefield)) {
                if (l.isLand()) {
                    lands++;
                }
            }
            for (forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
                if (sa.isActivatedAbility() && sa.getApi() == forge.game.ability.ApiType.Regenerate
                        && sa.getPayCosts() != null && sa.getPayCosts().getTotalMana() != null
                        && sa.getPayCosts().getTotalMana().getCMC() <= lands) {
                    return true;
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatSolver.regenerates", ignored);
            // an unusual card: treated as mortal
        }
        return false;
    }

    /**
     * Would {@code opp} have lethal on board against {@code me} next turn, on the board {@code o} predicts after this
     * combat? Their creatures that survive and can attack next turn, each blocked (biggest first) by one of our
     * creatures left UNTAPPED and able to block it; trample carries the excess over the blocker's toughness; a menace
     * attacker is treated as unblockable by a single blocker.
     */
    static boolean crackbackLethal(CombatOverlay o, Player me, Player opp) {
        return crackbackLethal(o, me, opp, sideOf(o, me), null);
    }

    /** As above, our side counting {@code side}'s hand and mana; {@code uses}, when non-null, collects what it spent. */
    static boolean crackbackLethal(CombatOverlay o, Player me, Player opp, Side side, Uses uses) {
        if (CombatSolver.lifeGuarded(me, o.gone)) {
            return false;                                  // nothing the swing back does can end our game
        }
        return PreCombat.withoutEot(() -> crackbackLethal0(o, me, opp, side, uses));
    }

    private static boolean crackbackLethal0(CombatOverlay o, Player me, Player opp, Side side, Uses uses) {
        final int myLife = o.life.getOrDefault(me, me.getLife());
        final int oppLife = o.life.getOrDefault(opp, opp.getLife());
        if (oppLife <= 0) {
            return false;                              // this combat wins: nothing comes back
        }
        final List<Card> theirs = new ArrayList<>();
        for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature() && !CombatSolver.offBoard(o, c.getId()) && attacksNextTurn(c, me)) {
                theirs.add(c);
            }
        }
        final List<Card> ours = new ArrayList<>();
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            final boolean tappedAfter = o.tapped.getOrDefault(c.getId(), c.isTapped());
            if (c.isCreature() && !CombatSolver.offBoard(o, c.getId()) && !tappedAfter) {
                ours.add(c);
            }
        }
        final boolean lethal = lethalBack(myLife, theirs, ours, me, opp, side, uses, o.gone);
        if (TRACE_TURN == opp.getGame().getPhaseHandler().getTurn() && TRACE_LEFT.getAndDecrement() > 0) {
            final StringBuilder sb = new StringBuilder("CRACKTRACE turn ").append(TRACE_TURN).append(": our life ")
                    .append(myLife).append(", theirs ").append(oppLife).append(" -> ").append(lethal ? "LETHAL" : "safe")
                    .append(" | they swing:");
            for (Card c : theirs) {
                sb.append(' ').append(c.getName()).append('#').append(c.getId()).append(' ').append(c.getNetPower())
                        .append('/').append(c.getNetToughness()).append(c.hasKeyword("Trample") ? " trample" : "")
                        .append(';');
            }
            sb.append(" | our untapped blockers:");
            for (Card c : ours) {
                sb.append(' ').append(c.getName()).append('#').append(c.getId()).append(';');
            }
            sb.append(" | our hand:");
            for (Card c : side.hand()) {
                sb.append(' ').append(c.getName()).append('#').append(c.getId()).append(';');
            }
            sb.append(" | our mana ").append(side.mana()).append(" | outcome plan ")
                    .append(o.plan == null ? "-" : CombatSolver.plansText(o.plan)).append(" | our tricks ")
                    .append(o.trickOurs == null ? "-" : o.trickOurs.describe()).append(" | their tricks ")
                    .append(o.trickTheirs == null ? "-" : o.trickTheirs.describe());
            System.out.println(sb);
        }
        return lethal;
    }

    /**
     * -Daz.trace=cracktrace (diagnostic, off by default): every crack-back verdict on that game turn printed, cards by
     * name: our life and theirs on the outcome, the creatures that swing back, our untapped blockers, the hand and mana
     * the verdict counted, the outcome's trick plan. At most the first 60 verdicts of the run.
     */
    static final int TRACE_TURN = AzFlags.on("cracktrace") ? AzFlags.traceTurn("cracktrace") : -1;
    private static final java.util.concurrent.atomic.AtomicInteger TRACE_LEFT = new java.util.concurrent.atomic.AtomicInteger(60);

    /** What our side brings to the swing back beyond its creatures: the cards in hand and the lands that pay. */
    record Side(List<Card> hand, int mana) {
    }

    /** What a crack-back verdict spent from the hand: the creatures cast as blockers, the answers with their targets. */
    static final class Uses {
        final List<Card> blockers = new ArrayList<>();
        /** {answer, the attacker it is aimed at, or null for a Fog or a sweep} */
        final List<Card[]> answers = new ArrayList<>();
    }

    /**
     * The crack-back counts the hand and the untapped lands the OUTCOME leaves. An outcome played out with our combat
     * tricks has spent the trick's card and tapped the lands that paid for it ({@code o.hand}, {@code o.tapped}); read
     * off the live board instead, the same card and mana would be counted a second time as an answer to the swing back
     * or as a blocker cast afterwards, and an attack open to lethal would pass.
     */
    static Side sideOf(CombatOverlay o, Player me) {
        final List<Card> h = o.hand.get(me);
        int mana = 0;
        for (Card c : CombatSolver.landsOf(me)) {
            if (!o.tapped.getOrDefault(c.getId(), c.isTapped())) {
                mana++;
            }
        }
        return new Side(h != null ? h : new ArrayList<>(me.getCardsIn(ZoneType.Hand)), mana);
    }

    /**
     * The hand cards a SAFE outcome's crack-back verdict rests on: null when the outcome is open to lethal anyway, or
     * safe with no card from hand. Otherwise a smallest set found by dropping each card while the verdict holds, with
     * what that set is spent on.
     */
    static Uses reliance(CombatOverlay o, Player me, Player opp) {
        final Side side = sideOf(o, me);
        if (side.hand().isEmpty() || crackbackLethal(o, me, opp, side, null)
                || !crackbackLethal(o, me, opp, new Side(List.of(), side.mana()), null)) {
            return null;
        }
        List<Card> need = new ArrayList<>(side.hand());
        for (Card c : side.hand()) {
            final List<Card> trial = new ArrayList<>(need);
            trial.remove(c);
            if (!crackbackLethal(o, me, opp, new Side(trial, side.mana()), null)) {
                need = trial;
            }
        }
        final Uses u = new Uses();
        crackbackLethal(o, me, opp, new Side(need, side.mana()), u);
        return u;
    }

    /**
     * {@link #crackbackLethal} on a RESOLVED board -- a rollout's copy after its combat, where every trigger, death
     * and life change has already happened, so the board is read as it stands.
     */
    static boolean crackbackOnBoard(Player me, Player opp) {
        if (opp.getLife() <= 0 || opp.hasLost()) {
            return false;                              // this combat wins: nothing comes back
        }
        final List<Card> theirs = new ArrayList<>();
        for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature() && attacksNextTurn(c, me)) {
                theirs.add(c);
            }
        }
        final List<Card> ours = new ArrayList<>();
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature() && !c.isTapped()) {
                ours.add(c);
            }
        }
        return lethalBack(me.getLife(), theirs, ours, me, opp,
                new Side(new ArrayList<>(me.getCardsIn(ZoneType.Hand)), CombatSolver.untappedLands(me)), null, Set.of());
    }

    /**
     * *** THE SWING BACK INCLUDES WHAT THEIR MANA BUYS. *** Every permanent untaps for their turn, so an attacker with
     * a repeatable mana pump (firebreathing, a shade) hits for its power plus what all their mana sources pay for.
     * They pump after blocks, into whichever attacker got through, and one pool pays for every pump: so only the
     * largest single pump is added, on the attacker that can take it, and our blocks are chosen knowing that (a
     * blocker on the pumper stops the pump with it). Counting printed power alone called a board safe that a
     * firebreathing Hellhound on six Mountains killed.
     */
    /** {@code gone}: what this combat kills, which their sacrifice outlets cannot feed on (their pumps). */
    private static boolean lethalBack(int myLife, List<Card> theirs, List<Card> ours, Player me, Player opp,
                                      Side side, Uses uses, Set<Integer> gone) {
        if (theirs.isEmpty()) {
            return false;
        }
        theirs.sort((x, y) -> Integer.compare(CardStats.damage(y), CardStats.damage(x)));
        final int[] mana = {side.mana()};
        final Map<Card, Integer> shrink = new HashMap<>();
        if (answersFromHand(me, side.hand(), theirs, shrink, mana, uses)) {
            return false;                              // a Fog we can pay for: nothing gets through
        }
        removeWithBoard(me, theirs, ours, mana);
        ours = new ArrayList<>(ours);
        final List<Card> cast = castableBlockers(me, side.hand(), mana[0]);
        ours.addAll(cast);
        if (uses != null) {
            uses.blockers.addAll(cast);
        }
        if (theirs.isEmpty()) {
            return false;
        }
        final Lethal.Repeats reps = opp != null ? Lethal.nextTurnRepeats(opp) : null;
        Card pumper = null;
        int bonus = 0;
        for (Card a : theirs) {
            int p = reps == null ? 0 : pumpPT(a, reps)[0];
            if (reps != null && Lethal.canPump(a)) {
                // their sacrifice outlets feed on their creatures that do not swing back
                p = Math.max(p, Lethal.pumpTotal(a, opp, new java.util.HashSet<>(theirs), gone, reps));
            }
            if (p > bonus) {
                bonus = p;
                pumper = a;
            }
        }
        int total = bonus;
        for (Card a : theirs) {
            total += Math.max(0, CardStats.damage(a) - shrink.getOrDefault(a, 0));
        }
        return total - bestPrevented(theirs, ours, pumper, bonus, shrink) >= myLife;
    }

    /**
     * The race's board removal in the crack-back: each of our board removal abilities that can act on their turn -- its
     * host untapped after this combat ({@code ours}, for a creature) and not summoning-sick, its mana within
     * {@code mana} -- kills the attacker of {@code theirs} (hardest hitter first) it can aim at and kill, as an attacker
     * is tapped unless vigilant. A sacrifice ability counts once, like any other: the check is one turn.
     */
    private static void removeWithBoard(Player me, List<Card> theirs, List<Card> ours, int[] mana) {
        for (CombatTricks.Removal r : boardRemovalNow(me)) {
            if (theirs.isEmpty()) {
                return;
            }
            final Card h = r.host();
            if (h.isCreature() ? !ours.contains(h) : r.tapsHost() && h.isTapped()) {
                continue;                              // tapped by this combat, or gone
            }
            int mv = 0;
            for (int x : r.cost()) {
                mv += x;
            }
            if (mv > mana[0]) {
                continue;
            }
            for (Card a : theirs) {
                if (r.kills(a.getNetToughness(), survivesDeath(a)) && r.canAimAtAttacker(a, me)) {
                    theirs.remove(a);
                    mana[0] -= mv;
                    SolverStats.CRACK_REMOVED.incrementAndGet();
                    break;
                }
            }
        }
    }

    /** Per live board: {game, player id, board stamp, removal}; the board does not change within a declaration. */
    private static final ThreadLocal<Object[]> BOARD_REMOVAL = new ThreadLocal<>();

    /** {@link CombatTricks#boardRemoval} of {@code me} as it can act now, kept while the battlefield is unchanged. */
    @SuppressWarnings("unchecked")
    private static List<CombatTricks.Removal> boardRemovalNow(Player me) {
        final StringBuilder k = new StringBuilder().append(me.getGame().getPhaseHandler().getTurn()).append('|');
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            k.append(c.getId()).append(c.isTapped() ? 't' : '.').append(c.isSick() ? 's' : '.').append(',');
        }
        final String stamp = k.toString();
        final Object[] m = BOARD_REMOVAL.get();
        if (m != null && m[0] == me.getGame() && (Integer) m[1] == me.getId() && stamp.equals(m[2])) {
            return (List<CombatTricks.Removal>) m[3];
        }
        final List<CombatTricks.Removal> r = CombatTricks.boardRemoval(me, true, true);
        BOARD_REMOVAL.set(new Object[]{me.getGame(), me.getId(), stamp, r});
        return r;
    }

    /**
     * *** A CREATURE THAT CANNOT UNTAP DOES NOT SWING BACK. *** Forge's canAttackNextTurn does not look at the untap
     * step, so a creature held tapped by Claustrophobia, Sleep or a frost effect was counted as an attacker -- and
     * vetoed attacks against a board that could not punish them. canUntap is the engine's own answer (replacement
     * effects and hidden keywords both).
     */
    static boolean attacksNextTurn(Card c, Player me) {
        if (CardStats.damage(c) <= 0 || !CombatUtil.canAttackNextTurn(c, me)) {
            return false;
        }
        try {
            return !c.isTapped() || c.canUntap(c.getController(), true);
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.attacksNextTurn", e);
            return true;
        }
    }

    /**
     * *** OUR SECOND MAIN PHASE HAPPENS BEFORE THEIR ATTACK. *** The crack-back is judged on the board right after
     * combat, but a creature we cast afterwards is an untapped blocker on their turn: a veto that ignores it gives up
     * attacks the opponent then cannot punish. The creatures in our hand we can still pay for -- colour-checked by
     * Forge's own cost check, taken largest first within the mana we have now (a declaration comes before the second
     * main phase spends any) -- join the blockers. The hand and the mana do not change within a declaration and the
     * check is asked for every response, so the declaration's LIVE game keeps its answers until the next declaration
     * (canBlockMemoReset); the game is held by object, never by an identity hash, and any other game computes.
     */
    @SuppressWarnings("unchecked")
    static List<Card> castableBlockers(Player me, List<Card> hand, int budget) {
        final int mana = budget;
        if (mana <= 0) {
            return List.of();
        }
        final Object[] memo = CAN_BLOCK.get();
        final Map<String, List<Card>> m = memo != null && memo[0] == me.getGame() ? (Map<String, List<Card>>) memo[2] : null;
        String key = null;
        if (m != null) {
            final StringBuilder k = new StringBuilder().append(me.getId()).append('|').append(mana).append('|');
            for (Card c : hand) {
                k.append(c.getId()).append(',');
            }
            key = k.toString();
            final List<Card> hit = m.get(key);
            if (hit != null) {
                return hit;
            }
        }
        final List<Card> cands = new ArrayList<>();
        for (Card c : hand) {
            if (c.isCreature() && c.getCMC() <= mana) {
                cands.add(c);
            }
        }
        cands.sort((x, y) -> Integer.compare(y.getNetPower() + y.getNetToughness(), x.getNetPower() + x.getNetToughness()));
        final List<Card> out = new ArrayList<>();
        int left = mana;
        for (Card c : cands) {
            if (c.getCMC() > left) {
                continue;
            }
            try {
                final forge.game.spellability.SpellAbility sa = c.getFirstSpellAbility();
                if (sa == null) {
                    continue;
                }
                sa.setActivatingPlayer(me);
                if (!forge.ai.ComputerUtilMana.canPayManaCost(sa, me, 0, false)) {
                    continue;
                }
            } catch (RuntimeException e) {
                Failures.fail("CombatSolver.castableBlockers", e);
                continue;
            }
            out.add(c);
            left -= c.getCMC();
        }
        if (m != null) {
            m.put(key, out);
        }
        return out;
    }

    /**
     * Can {@code b} block {@code a} on their turn? Forge's check for a permanent; for a card still in hand (a
     * post-combat cast) the evasion rules alone, since Forge's check reads the battlefield.
     */
    /**
     * Per declaration: canBlockBack by (attacker, blocker) for a blocker off the battlefield, for the declaration's LIVE
     * game only. Who can block whom on the next turn does not change within a declaration, and crack-back checks and
     * race boards ask it of every pair, over and over. A battlefield blocker is Forge's check, which the state's
     * legality table (BlockLegal) already holds: no second memo of the same answer.
     *
     * <p>*** NEVER HOLD A LOOKAHEAD COPY. *** A rolled board's crack-back asks this of the copy's cards. Keyed by game
     * in a map cleared only at the next declaration, every rollout's whole game stayed reachable until then -- up to
     * the roll cap per declaration per thread -- and the heap paid for it everywhere. A card of any other game goes
     * straight to Forge.
     */
    private static final ThreadLocal<Object[]> CAN_BLOCK = new ThreadLocal<>();

    static void canBlockMemoReset(Game live) {
        CAN_BLOCK.set(new Object[]{live, new HashMap<Long, Boolean>(), new HashMap<String, List<Card>>()});
    }

    @SuppressWarnings("unchecked")
    static boolean canBlockBack(Card a, Card b) {
        if (b.isInZone(ZoneType.Battlefield)) {
            return CombatUtil.canBlock(a, b);
        }
        final Object[] memo = CAN_BLOCK.get();
        if (memo == null || memo[0] != a.getGame()) {
            return canBlockBack0(a, b);
        }
        final Map<Long, Boolean> m = (Map<Long, Boolean>) memo[1];
        final long k = ((long) a.getId() << 32) | (b.getId() & 0xffffffffL);
        final Boolean hit = m.get(k);
        if (hit != null) {
            return hit;
        }
        final boolean v = canBlockBack0(a, b);
        m.put(k, v);
        return v;
    }

    /** {@link #canBlockBack} for a card off the battlefield: the evasion rules alone. */
    private static boolean canBlockBack0(Card a, Card b) {
        if (b.hasKeyword("CARDNAME can't block.") || b.hasKeyword("CARDNAME can't block creatures.")) {
            return false;
        }
        if (a.hasKeyword(Keyword.FLYING) && !b.hasKeyword(Keyword.FLYING) && !b.hasKeyword(Keyword.REACH)) {
            return false;
        }
        if (a.hasKeyword(Keyword.FEAR) && !b.isArtifact() && !b.isBlack()) {
            return false;
        }
        if (a.hasKeyword(Keyword.INTIMIDATE) && !b.isArtifact() && !b.sharesColorWith(a)) {
            return false;
        }
        return a.hasKeyword(Keyword.SHADOW) == b.hasKeyword(Keyword.SHADOW);
    }


    /**
     * The {power, toughness} a creature can add to itself on a turn: its best repeatable, mana-only +N/+M activation,
     * activated as often as {@code reps} says that turn's mana pays (the planner: a Shade's {B} counts what makes black,
     * a Signet its net mana), amounts read by CombatTricks.num.
     */
    static int[] pumpPT(Card c, Lethal.Repeats reps) {
        int[] best = {0, 0};
        for (forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
            try {
                if (!sa.isActivatedAbility() || sa.isManaAbility() || sa.getApi() != forge.game.ability.ApiType.Pump
                        || sa.hasParam("SorcerySpeed") || sa.hasParam("ActivationPhases")
                        || sa.getPayCosts() == null || !sa.getPayCosts().isOnlyManaCost()
                        || sa.getPayCosts().getTotalMana() == null) {
                    continue;
                }
                final int pa = CombatTricks.num(sa, "NumAtt");
                final int pd = CombatTricks.num(sa, "NumDef");
                final int cost = sa.getPayCosts().getTotalMana().getCMC();
                if ((pa <= 0 && pd <= 0) || pa < 0 || pd < 0 || cost <= 0) {
                    continue;
                }
                final int acts = Math.max(0, reps.of(sa,
                        Math.max(0, Math.min(Lethal.MAX_REPEATS, CombatTricks.activationsLeft(sa)))));
                if (acts * (pa + pd) > best[0] + best[1]) {
                    best = new int[]{acts * pa, acts * pd};
                }
            } catch (RuntimeException ignored) {
                Failures.fail("CombatSolver.pumpPT", ignored);
                // a variable amount or an unusual cost: not counted
            }
        }
        return best;
    }

    /**
     * The most crackback damage our untapped creatures can stop, one blocker per attacker: a blocked attacker deals
     * nothing, a trampler only what exceeds the blocker's toughness, a menace attacker cannot be stopped by one.
     *
     * <p>*** EXACT, NOT GREEDY. *** Giving each attacker, biggest first, the first creature that can block it
     * spends a flyer or a reach creature on a ground attacker and then counts the flyer as unblockable -- a
     * lethal that is not there, which dropped attacks that were safe. A memoised search over which attackers are
     * already blocked finds the true optimum; limited boards are small, and past {@code MAX_EXACT} attackers the
     * weakest are left unblocked (they are the least worth a blocker).
     */
    static int bestPrevented(List<Card> theirs, List<Card> ours) {
        return bestPrevented(theirs, ours, null, 0, Map.of());
    }

    /**
     * As above, with {@code bonus} extra power on {@code pumped} (the pump its controller's mana buys) and each
     * attacker's power reduced by {@code shrink} (a -X/-0 we cast on it).
     */
    static int bestPrevented(List<Card> theirs, List<Card> ours, Card pumped, int bonus, Map<Card, Integer> shrink) {
        final int MAX_EXACT = 16;
        final List<Card> atk = theirs.size() > MAX_EXACT ? theirs.subList(0, MAX_EXACT) : theirs;
        final int n = atk.size();
        final int m = ours.size();
        final int[][] stop = new int[m][n];                 // damage blocker i prevents on attacker j, or -1
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                final Card a = atk.get(j);
                final Card b = ours.get(i);
                if (CardStats.menace(a) || !canBlockBack(a, b)) {
                    stop[i][j] = -1;
                } else {
                    final int p = Math.max(0, CardStats.damage(a) - shrink.getOrDefault(a, 0))
                            + (a == pumped ? bonus : 0);
                    stop[i][j] = CardStats.trample(a) ? Math.min(p, Math.max(0, CardStats.toughness(b))) : p;
                }
            }
        }
        return RaceBoard.maxPrevented(stop, m, n);
    }

    /** States past which {@link CombatSolver#raceClock} reads its assignment from {@link #assigned} instead of the memo search. */
    static final long PREVENTED_MEMO_MAX = 1L << 14;

    /** {@link #prevented}'s value, by the Hungarian method: the best assignment of blockers {@code i}.. to the
     *  attackers outside {@code used}. */
    static int assigned(int i, int used, int[][] stop, int m, int n) {
        if (i >= m) {
            return 0;
        }
        final int[][] sub = new int[m - i][n];
        for (int r = i; r < m; r++) {
            for (int j = 0; j < n; j++) {
                sub[r - i][j] = (used & (1 << j)) != 0 ? -1 : stop[r][j];
            }
        }
        return RaceBoard.maxPrevented(sub, m - i, n);
    }

    static int prevented(int i, int used, int[][] stop, int m, int n, Map<Long, Integer> memo) {
        if (i == m) {
            return 0;
        }
        final long key = ((long) i << 32) | (used & 0xffffffffL);
        final Integer hit = memo.get(key);
        if (hit != null) {
            return hit;
        }
        int best = prevented(i + 1, used, stop, m, n, memo);            // blocker i stays home
        for (int j = 0; j < n; j++) {
            if (stop[i][j] > 0 && (used & (1 << j)) == 0) {
                best = Math.max(best, stop[i][j] + prevented(i + 1, used | (1 << j), stop, m, n, memo));
            }
        }
        memo.put(key, best);
        return best;
    }

    /** {@link #answersFromHand} with its own mana, for callers that do not share the budget. */
    static boolean answersFromHand(Player me, List<Card> theirs) {
        return answersFromHand(me, new ArrayList<>(me.getCardsIn(ZoneType.Hand)), theirs, new HashMap<>(),
                new int[]{CombatSolver.untappedLands(me)}, null);
    }

    /**
     * Does this aura, cast on one of their creatures, stop it attacking next turn? Pacifism-style (a static that
     * forbids attacking) or Claustrophobia-style (it taps the creature and a replacement keeps it from untapping).
     */
    private static boolean auraStopsAttacks(Card aura) {
        for (forge.game.staticability.StaticAbility st : aura.getStaticAbilities()) {
            final String mode = st.getParam("Mode");
            if (mode != null && mode.contains("CantAttack")) {
                return true;
            }
            final String kw = st.getParam("AddHiddenKeyword");
            if (kw != null && kw.contains("can't attack")) {
                return true;
            }
        }
        for (forge.game.replacement.ReplacementEffect re : aura.getReplacementEffects()) {
            if ("Untap".equals(re.getParam("Event"))) {
                return true;
            }
        }
        return false;
    }

    /** Does this spell keep the creature it taps from untapping on their next untap step? */
    private static boolean tapLocks(forge.game.spellability.SpellAbility sa) {
        for (forge.game.spellability.SpellAbility sub = sa.getSubAbility(); sub != null; sub = sub.getSubAbility()) {
            final String kw = sub.getParam("KW");
            if (kw != null && kw.contains("untap")) {
                return true;
            }
        }
        return false;
    }

    /**
     * Can this answer be aimed at {@code t} at all? An answer is classified by what its effect
     * does; what it may target is a separate restriction ("destroy target artifact or enchantment" kills no creature).
     */
    private static boolean canAim(forge.game.spellability.SpellAbility sa, Card t, Player me) {
        if (sa == null) {
            return true;
        }
        try {
            for (forge.game.spellability.SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                if (x.usesTargeting()) {
                    x.setActivatingPlayer(me);
                    return x.canTarget(t);
                }
            }
            return true;
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.canAim", e);
            return true;
        }
    }

    /** Does this sweep's card filter take {@code t} ("destroy all artifacts" does not)? */
    private static boolean sweeps(forge.game.spellability.SpellAbility sa, Card t, Player me) {
        if (sa == null || !sa.hasParam("ValidCards")) {
            return true;
        }
        try {
            return t.isValid(sa.getParam("ValidCards").split(","), me, sa.getHostCard(), sa);
        } catch (RuntimeException e) {
            Failures.fail("CombatSolver.sweeps", e);
            return true;
        }
    }

    /**
     * *** OUR OWN ANSWERS COUNT. *** Between this combat and their attack we still have our second main phase (a
     * sorcery) and their turn (an instant), both paid from the lands we leave untapped -- ours do not untap before
     * their turn. So the cards in our hand that remove an attacker, sweep the board or fog the combat are spent,
     * greedily and within that mana, on {@code theirs} (sorted biggest first), which this REMOVES from. Returns true
     * if a Fog we can pay for stops the crackback outright.
     *
     * <p>Approximate by design and only ever in the lenient direction: mana is counted as untapped lands (colours
     * ignored), the opponent's responses are not modelled, and each spell's amount is its live value
     * ({@link CandidateFeatures#liveAmount}). It relaxes the crackback rule where we plausibly hold an answer; it
     * never forbids an attack the rule alone would allow.
     */
    static boolean answersFromHand(Player me, List<Card> hand, List<Card> theirs, Map<Card, Integer> shrink,
                                   int[] manaLeft, Uses uses) {
        int mana = manaLeft[0];
        if (mana == 0) {
            return false;
        }
        // (cmc, kind, amount, index in hand) per usable spell: kind 0 = fog, 1 = sweep, 2 = kill one, 3 = take one
        // power down by amt
        final List<int[]> answers = new ArrayList<>();
        final forge.game.spellability.SpellAbility[] saOf = new forge.game.spellability.SpellAbility[hand.size()];
        for (int hi = 0; hi < hand.size(); hi++) {
            final Card c = hand.get(hi);
            for (forge.game.spellability.SpellAbility sa : c.getSpells()) {
                final forge.game.ability.ApiType api = sa.getApi();
                if (api == null) {
                    continue;
                }
                final int cmc = sa.getPayCosts() != null && sa.getPayCosts().getTotalMana() != null
                        ? sa.getPayCosts().getTotalMana().getCMC() : c.getCMC();
                int kind = -1;
                int amt = 0;
                if (api == forge.game.ability.ApiType.Fog) {
                    kind = 0;
                } else if (api == forge.game.ability.ApiType.DestroyAll) {
                    kind = 1;
                    amt = Integer.MAX_VALUE;
                } else if (api == forge.game.ability.ApiType.DamageAll) {
                    kind = 1;
                    amt = CandidateFeatures.liveAmount(c, sa.getParam("NumDmg"), sa);
                } else if (api == forge.game.ability.ApiType.Destroy
                        || (api == forge.game.ability.ApiType.ChangeZone && sa.usesTargeting()
                            && !"Battlefield".equals(sa.getParam("Destination"))
                            && (sa.getParam("Origin") == null
                                || sa.getParam("Origin").contains("Battlefield")))) {
                    // only from the battlefield: exiling a creature CARD from a graveyard (Vile Rebirth) moves no
                    // attacker
                    kind = 2;
                    amt = Integer.MAX_VALUE;
                } else if (api == forge.game.ability.ApiType.DealDamage && sa.usesTargeting()) {
                    kind = 2;
                    amt = CandidateFeatures.liveAmount(c, sa.getParam("NumDmg"), sa);
                } else if (api == forge.game.ability.ApiType.Pump && sa.usesTargeting()) {
                    // -X/-X kills what it covers; -X/-0 takes an attacker's power down (Wring Flesh, Sparkspitter)
                    final int da = CandidateFeatures.liveAmount(c, sa.getParam("NumAtt"), sa);
                    final int dd = CandidateFeatures.liveAmount(c, sa.getParam("NumDef"), sa);
                    if (dd < 0) {
                        kind = 2;
                        amt = -dd;
                    } else if (da < 0) {
                        kind = 3;
                        amt = -da;
                    }
                } else if (api == forge.game.ability.ApiType.Attach && sa.usesTargeting()) {
                    // a curse aura: one that forbids attacking or locks the creature tapped removes it from the swing;
                    // one that shrinks it kills (toughness) or takes its power down, as a -X/-Y spell would
                    final int[] d = CandidateFeatures.attachDelta(sa);
                    if (auraStopsAttacks(c)) {
                        kind = 2;
                        amt = Integer.MAX_VALUE;
                    } else if (d[1] < 0) {
                        kind = 2;
                        amt = -d[1];
                    } else if (d[0] < 0) {
                        kind = 3;
                        amt = -d[0];
                    }
                } else if ((api == forge.game.ability.ApiType.Tap || api == forge.game.ability.ApiType.TapAll)
                        && (c.isInstant() || tapLocks(sa))) {
                    // an instant taps an attacker on their turn before it can attack; a sorcery must also lock it
                    kind = api == forge.game.ability.ApiType.TapAll ? 1 : 2;
                    amt = Integer.MAX_VALUE;
                }
                if (kind >= 0 && cmc <= mana && (kind == 0 || amt > 0)) {
                    answers.add(new int[]{cmc, kind, amt, hi});
                    saOf[hi] = sa;
                    break;                              // one use per card
                }
            }
        }
        answers.sort((x, y) -> x[1] != y[1] ? Integer.compare(x[1], y[1]) : Integer.compare(x[0], y[0]));
        for (int[] a : answers) {
            if (a[0] > mana) {
                continue;
            }
            if (a[1] == 0) {
                if (uses != null) {
                    uses.answers.add(new Card[]{hand.get(a[3]), null});
                }
                return true;
            }
            if (a[1] == 3) {
                for (Card t : theirs) {
                    if (!t.hasKeyword(Keyword.HEXPROOF) && !t.hasKeyword(Keyword.SHROUD)
                            && shrink.getOrDefault(t, 0) < CardStats.damage(t) && canAim(saOf[a[3]], t, me)) {
                        shrink.merge(t, a[2], Integer::sum);
                        mana -= a[0];
                        if (uses != null) {
                            uses.answers.add(new Card[]{hand.get(a[3]), t});
                        }
                        break;
                    }
                }
                continue;
            }
            if (a[1] == 1) {
                final int before = theirs.size();
                final forge.game.spellability.SpellAbility sw = saOf[a[3]];
                theirs.removeIf(t -> (a[2] == Integer.MAX_VALUE ? !t.hasKeyword(Keyword.INDESTRUCTIBLE)
                        : t.getNetToughness() <= a[2]) && sweeps(sw, t, me));
                if (theirs.size() < before) {
                    mana -= a[0];
                    if (uses != null) {
                        uses.answers.add(new Card[]{hand.get(a[3]), null});
                    }
                }
            } else {
                for (int i = 0; i < theirs.size(); i++) {
                    final Card t = theirs.get(i);
                    final boolean dies = a[2] == Integer.MAX_VALUE ? !t.hasKeyword(Keyword.INDESTRUCTIBLE)
                            : t.getNetToughness() <= a[2];
                    if (dies && !t.hasKeyword(Keyword.HEXPROOF) && !t.hasKeyword(Keyword.SHROUD) && canAim(saOf[a[3]], t, me)) {
                        theirs.remove(i);
                        mana -= a[0];
                        if (uses != null) {
                            uses.answers.add(new Card[]{hand.get(a[3]), t});
                        }
                        break;
                    }
                }
            }
        }
        manaLeft[0] = mana;
        return false;
    }
}
