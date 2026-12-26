package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * THE RACE, as four state scalars (mtg_az.encoding.RACE_SLOT_NAMES), from the side to act:
 * {@code race_my_clock_inv} 1/turns until the opponent's board kills it, {@code race_opp_clock_inv} 1/turns until its
 * board kills the opponent (0 = no clock), {@code race_i_win} who wins the race given whose attack comes next
 * (+1 / -1 / 0 when neither side has a clock), and {@code race_margin} the clock difference, clamped.
 *
 * <p>*** THE VALUE HEAD CANNOT DO THIS ARITHMETIC ITSELF. *** "Turns to kill" depends on which creature can block which
 * attacker, on chump blockers being used up and on regenerators persisting; the head rated a 2/1 chump at 20 life and a
 * 2/2 swung into an untapped 5/5 as sound because it reads a board, not a race. These inputs hand it the race directly,
 * computed exactly as the combat solver's race rule computes it.
 *
 * <p>*** READ THROUGH THE COMBAT OVERLAY, OR A HYPOTHETICAL BOARD GETS THE LIVE RACE. *** The solver values post-combat
 * boards that exist only as a {@link CombatOverlay}; every card, tap state, power, toughness and life total here comes
 * from its accessors, as {@link StateEncoder#aggregates} does. Seats resolve against the registered-player list, which
 * does not shrink when a player loses (the terminal rows).
 *
 * <p>A pure function of the encoded state: deterministic, so a rollout replay reproduces it bit for bit.
 */
final class RaceFeatures {

    private RaceFeatures() {
    }

    static final int NO_CLOCK = 99;
    /** Turns simulated before a race is called no clock. */
    private static final int TURNS = 12;
    /** The block search is exact up to this many attackers and blockers; beyond it, the largest are kept. */
    private static final int MAX_ATK = 10;
    private static final int MAX_BLK = 10;

    /**
     * *** ONE ENUMERATION SCOPE AROUND THE RACE. *** The race asks Forge whether each creature can block each other
     * (CombatUtil.canBlock), and Forge rescans every card's statics for every pair: on a board of many creatures that
     * made each encoding take seconds. Inside a scope the scope's memos answer them; the board does not change while
     * the encoder reads it, which is the scope's contract. Opened
     * only when none is open (EnumScope.open overwrites and close removes, so nesting would end an outer one early).
     */
    static void fill(Game g, int perspSeat, float[] s, int at) {
        fillScoped(g, perspSeat, s, at);   // the game's ambient scope (EnumScope) answers the block questions
    }

    private static void fillScoped(Game g, int perspSeat, float[] s, int at) {
        final List<Player> players = g.getPlayers();
        List<Player> seats = g.getRegisteredPlayers();
        if (seats == null || seats.size() < players.size()) {
            seats = players;
        }
        final Player me = perspSeat >= 0 && perspSeat < seats.size() ? seats.get(perspSeat) : null;
        final Player opp = (1 - perspSeat) >= 0 && (1 - perspSeat) < seats.size() ? seats.get(1 - perspSeat) : null;
        if (me == null || opp == null) {
            return;                                           // zeros: no race to describe
        }
        final var ph = g.getPhaseHandler();
        final int active = CombatOverlay.activeSeat(
                (ph == null || ph.getPlayerTurn() == null) ? -1 : players.indexOf(ph.getPlayerTurn()));
        final boolean preDamage = preDamage(StateEncoder.phaseName(g));
        final boolean meNext = (active == perspSeat) == preDamage;   // my attack comes before theirs

        final int[] coherent = coherent(me, opp, meNext);
        final int myClock;
        final int oppClock;
        if (coherent != null) {
            myClock = coherent[0];
            oppClock = coherent[1];
        } else {
            final List<Card> myAtk = new ArrayList<>();
            final List<Card> myBlk = new ArrayList<>();
            final List<Card> oppAtk = new ArrayList<>();
            final List<Card> oppBlk = new ArrayList<>();
            side(me, opp, myAtk, myBlk);
            side(opp, me, oppAtk, oppBlk);
            myClock = clock(oppAtk, myBlk, CombatOverlay.life(me));
            oppClock = clock(myAtk, oppBlk, CombatOverlay.life(opp));
        }

        s[at] = inv(myClock);
        s[at + 1] = inv(oppClock);
        final boolean myDies = myClock < NO_CLOCK;
        final boolean oppDies = oppClock < NO_CLOCK;
        if (!myDies && !oppDies) {
            s[at + 2] = 0f;
            s[at + 3] = 0f;
        } else if (!myDies) {
            s[at + 2] = 1f;
            s[at + 3] = 1f;
        } else if (!oppDies) {
            s[at + 2] = -1f;
            s[at + 3] = -1f;
        } else {
            final boolean iWin = meNext ? oppClock <= myClock : oppClock < myClock;
            s[at + 2] = iWin ? 1f : -1f;
            s[at + 3] = Math.max(-1f, Math.min(1f, (myClock - oppClock) / 5f));
        }
    }

    /**
     * {my clock, the opponent's clock} by the race the combat solver judges by ({@link RaceBoard#race}):
     * each side attacks with what the other would not eat, the rest stays home, walls stop what they can every turn,
     * and the defender blocks with everything only to survive a lethal hit. Read through the overlay like everything
     * else here. Null for a board too big for its masks, which gets the all-out race (every creature attacks every turn
     * into best blocks).
     */
    private static int[] coherent(Player me, Player opp, boolean meNext) {
        final List<Card> M = creatures(me);
        final List<Card> T = creatures(opp);
        if (M.size() > 64 || T.size() > 64) {
            // expected (user, 2026-11-16): a board past the race masks reads the all-out race, a cruder model of the
            // same board; rare enough that the masks are not widened for it
            Failures.expected("RaceFeatures.coherent.over64Creatures", M.size() + " vs " + T.size() + " creatures");
            return null;
        }
        final RaceBoard.Side sm = sideOf(M, opp);
        final RaceBoard.Side st = sideOf(T, me);
        final boolean[][] mBy = new boolean[M.size()][T.size()];
        final boolean[][] tBy = new boolean[T.size()][M.size()];
        BlockLegal.fillRace(M, T, mBy, tBy);                 // the state's legality table, read by index
        long tapM = 0;
        long tapT = 0;
        for (int j = 0; j < M.size(); j++) {
            if (CombatOverlay.isTapped(M.get(j))) {
                tapM |= 1L << j;
            }
        }
        for (int i = 0; i < T.size(); i++) {
            if (CombatOverlay.isTapped(T.get(i))) {
                tapT |= 1L << i;
            }
        }
        return RaceBoard.race(sm, st, new RaceBoard.Pair(sm, st, mBy),
                new RaceBoard.Pair(st, sm, tBy), tapM, tapT, CombatOverlay.life(me),
                CombatOverlay.life(opp), meNext);
    }

    private static List<Card> creatures(Player p) {
        final List<Card> out = new ArrayList<>();
        for (Card c : CombatOverlay.cardsIn(p, ZoneType.Battlefield)) {
            if (c.isCreature()) {
                out.add(c);
            }
        }
        return out;
    }

    /** Can {@code b} block at all on a turn to come? Forge's check without the tapped test (every can't-block static). */
    private static boolean blocks(Card b) {
        return forge.game.combat.CombatUtil.canBlock(b, true);       // memoised in CombatUtil (LiveMemo)
    }

    private static RaceBoard.Side sideOf(List<Card> cs, Player defender) {
        final RaceBoard.Side s = new RaceBoard.Side(cs.size());
        for (int i = 0; i < cs.size(); i++) {
            final Card c = cs.get(i);
            s.pow[i] = Math.max(0, CombatOverlay.power(c));
            s.tough[i] = CombatOverlay.toughness(c);
            s.menace[i] = CombatOverlay.hasKeyword(c, Keyword.MENACE);
            s.trample[i] = CombatOverlay.hasKeyword(c, Keyword.TRAMPLE);
            s.deathtouch[i] = CombatOverlay.hasKeyword(c, Keyword.DEATHTOUCH);
            s.dbl[i] = CombatOverlay.hasKeyword(c, Keyword.DOUBLE_STRIKE);
            s.first[i] = s.dbl[i] || CombatOverlay.hasKeyword(c, Keyword.FIRST_STRIKE);
            s.survives[i] = survivesDeath(c);
            if (attacks(c, defender)) {
                s.attacks |= 1L << i;
            }
            if (CombatOverlay.hasKeyword(c, Keyword.VIGILANCE)) {
                s.vigilant |= 1L << i;
            }
        }
        return s;
    }

    private static float inv(int clock) {
        return clock >= NO_CLOCK ? 0f : clock <= 0 ? 1f : 1f / clock;
    }

    /** Is this phase before the active player's combat damage (so the active player attacks next)? */
    private static boolean preDamage(String phase) {
        if (phase == null) {
            return true;
        }
        switch (phase) {
            case "COMBAT_DAMAGE":
            case "COMBAT_END":
            case "MAIN2":
            case "END_OF_TURN":
            case "CLEANUP":
                return false;
            default:
                return true;
        }
    }

    /**
     * Can {@code c} attack {@code defender} on a turn to come? Forge's own check without the tapped and summoning-sick
     * tests (CombatUtil.canAttackNextTurn): every can't-attack static applies -- Moat stops every creature without
     * flying. Counting a creature that cannot attack made the race wrong, and on a board of them (a Moat stall) made
     * every decision's encoding search blocks for attacks that can never happen.
     */
    static boolean attacks(Card c, Player defender) {
        return CombatOverlay.power(c) > 0 && !CombatOverlay.hasKeyword(c, Keyword.DEFENDER) && !c.hasKeyword("CARDNAME can't attack.")
                && !c.hasKeyword("CARDNAME can't attack or block.")
                && (defender == null || forge.game.combat.CombatUtil.canAttackNextTurn(c, defender));
    }

    /** A side's attackers (can attack {@code defender} on a turn to come) and its blockers (untapped now). */
    private static void side(Player p, Player defender, List<Card> atk, List<Card> blk) {
        for (Card c : CombatOverlay.cardsIn(p, ZoneType.Battlefield)) {
            if (!c.isCreature()) {
                continue;
            }
            if (!CombatOverlay.isTapped(c) && blocks(c)) {
                blk.add(c);
            }
            if (attacks(c, defender)) {
                atk.add(c);
            }
        }
    }

    /**
     * Can {@code b} block {@code a} on a turn to come? Forge's own rule (CombatUtil.canBlock, the tapped test skipped):
     * every evasion keyword is a CantBlockBy static there -- flying, fear, intimidate, horsemanship, landwalk,
     * unblockable -- and so is every "can't be blocked except by" and can't-block effect. A hand-written subset here
     * counted a swampwalker or a Pacified creature's blocker as able to block.
     */
    private static boolean canBlock(Card a, Card b) {
        return forge.game.combat.CombatUtil.canBlock(a, b, true);    // memoised in CombatUtil (LiveMemo)
    }

    /**
     * Turns until {@code atk} kills a player at {@code life} defended by {@code blk}: every turn every attacker swings,
     * the defender blocks to stop the most damage, what gets through comes off life, and combat deaths are applied --
     * a creature dealt lethal damage is gone unless it is indestructible or can regenerate.
     */
    static int clock(List<Card> atk0, List<Card> blk0, int life) {
        if (life <= 0) {
            return 0;
        }
        final List<Card> atk = new ArrayList<>(atk0);
        final List<Card> blk = new ArrayList<>(blk0);
        atk.sort((x, y) -> Integer.compare(CombatOverlay.power(y), CombatOverlay.power(x)));
        blk.sort((x, y) -> Integer.compare(CombatOverlay.toughness(y), CombatOverlay.toughness(x)));
        final Map<Card, Boolean> survives = new HashMap<>();
        for (int t = 1; t <= TURNS; t++) {
            if (atk.isEmpty()) {
                return NO_CLOCK;
            }
            final int n = Math.min(atk.size(), MAX_ATK);
            final int m = Math.min(blk.size(), MAX_BLK);
            final int[][] stop = new int[m][n];
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    final Card a = atk.get(j);
                    final Card b = blk.get(i);
                    if (CombatOverlay.hasKeyword(a, Keyword.MENACE) || !canBlock(a, b)) {
                        stop[i][j] = -1;
                    } else {
                        final int pw = Math.max(0, CombatOverlay.power(a));
                        stop[i][j] = CombatOverlay.hasKeyword(a, Keyword.TRAMPLE) ? Math.min(pw, Math.max(0, CombatOverlay.toughness(b))) : pw;
                    }
                }
            }
            final Map<Long, Integer> memo = new HashMap<>();
            final int prev = prevented(0, 0, stop, m, n, memo);
            int total = 0;
            for (Card a : atk) {
                total += Math.max(0, CombatOverlay.power(a));
            }
            final int through = total - prev;
            final int[] blockerOf = new int[n];
            java.util.Arrays.fill(blockerOf, -1);
            int used = 0;
            for (int i = 0; i < m; i++) {
                final int here = prevented(i, used, stop, m, n, memo);
                if (here == prevented(i + 1, used, stop, m, n, memo)) {
                    continue;
                }
                for (int j = 0; j < n; j++) {
                    if (stop[i][j] > 0 && (used & (1 << j)) == 0
                            && stop[i][j] + prevented(i + 1, used | (1 << j), stop, m, n, memo) == here) {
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
                if (lethalTo(a, b) && !survives.computeIfAbsent(b, RaceFeatures::survivesDeath)) {
                    deadB.add(b);
                }
                if (lethalTo(b, a) && !survives.computeIfAbsent(a, RaceFeatures::survivesDeath)) {
                    deadA.add(a);
                }
            }
            if (through <= 0 && deadA.isEmpty() && deadB.isEmpty()) {
                return NO_CLOCK;
            }
            atk.removeAll(deadA);
            blk.removeAll(deadB);
        }
        return NO_CLOCK;
    }

    private static int prevented(int i, int used, int[][] stop, int m, int n, Map<Long, Integer> memo) {
        if (i == m) {
            return 0;
        }
        final long key = ((long) i << 32) | (used & 0xffffffffL);
        final Integer hit = memo.get(key);
        if (hit != null) {
            return hit;
        }
        int best = prevented(i + 1, used, stop, m, n, memo);
        for (int j = 0; j < n; j++) {
            if (stop[i][j] > 0 && (used & (1 << j)) == 0) {
                best = Math.max(best, stop[i][j] + prevented(i + 1, used | (1 << j), stop, m, n, memo));
            }
        }
        memo.put(key, best);
        return best;
    }

    private static boolean lethalTo(Card src, Card dst) {
        final int p = Math.max(0, CombatOverlay.power(src));
        return p > 0 && (CombatOverlay.hasKeyword(src, Keyword.DEATHTOUCH) || p >= CombatOverlay.toughness(dst));
    }

    /**
     * Whether a mana ability can make {@code col}, asked as its controller would activate it. With no activator set,
     * Forge's condition check falls back to the host's controller and PRINTS a line; a scan over every land on every
     * encoded state turns that into millions of lines a generation, and the draft step's log pipe pays for each. The
     * activator is set to the same controller for the question and restored, so the answer is identical.
     */
    static boolean canProduce(forge.game.spellability.SpellAbility ma, String col, Card c) {
        final Player prev = ma.getActivatingPlayer();
        if (prev == null) {
            ma.setActivatingPlayer(c.getController());
        }
        try {
            return ma.canProduce(col);
        } finally {
            if (prev == null) {
                ma.setActivatingPlayer(null);
            }
        }
    }

    /** The controller's untapped mana sources now: [total, then how many can make W, U, B, R, G]. */
    static int[] untappedSources(Player p) {
        final int[] n = new int[6];
        for (Card c : CombatOverlay.cardsIn(p, ZoneType.Battlefield)) {
            if (CombatOverlay.isTapped(c)) {
                continue;
            }
            boolean any = false;
            for (forge.game.spellability.SpellAbility ma : c.getManaAbilities()) {
                if (c.isCreature() && c.isSick() && ma.getPayCosts() != null && ma.getPayCosts().hasTapCost()) {
                    continue;
                }
                any = true;
            }
            if (!any) {
                final int[] u = untapperSource(c);
                if (u != null) {
                    for (int k = 0; k < 6; k++) {
                        n[k] += u[k];
                    }
                }
                continue;
            }
            n[0]++;
            for (int k = 0; k < 5; k++) {
                final String col = "WUBRG".substring(k, k + 1);
                for (forge.game.spellability.SpellAbility ma : c.getManaAbilities()) {
                    if (canProduce(ma, col, c)) {
                        n[k + 1]++;
                        break;
                    }
                }
            }
        }
        return n;
    }

    /**
     * *** AN UNTAP-A-LAND ABILITY IS A MANA SOURCE. *** A permanent with no mana ability whose "{T}: untap target land"
     * (UntapRamp.isUntapper: Arbor Elf's Forest, Voyaging Satyr's land) it can activate now makes one more activation of
     * a land, which the planner pays with: [1, then the colour its target's land type makes (Forest: G), none for
     * "land"]. A function of the card alone -- never of which lands are on the board -- so its maintained count
     * (UntappedSources) moves only with the card's own deltas. Null when it has no such ability or cannot activate it.
     */
    static int[] untapperSource(Card c) {
        for (forge.game.spellability.SpellAbility sa : c.getNonManaAbilities()) {
            if (!UntapRamp.isUntapper(sa)) {
                continue;
            }
            if (c.isCreature() && c.isSick()) {
                return null;                                   // its cost taps it
            }
            final int[] v = new int[6];
            v[0] = 1;
            final String[] tg = sa.getTargetRestrictions().getValidTgts();
            for (String t : tg) {
                final int k = "Plains Island Swamp Mountain Forest".indexOf(t.split("[.+]", 2)[0]);
                final int col = switch (k) {
                    case 0 -> 0;
                    case 7 -> 1;
                    case 14 -> 2;
                    case 20 -> 3;
                    case 29 -> 4;
                    default -> -1;
                };
                if (col >= 0) {
                    v[col + 1] = 1;
                }
            }
            return v;
        }
        return null;
    }

    /**
     * Power a creature can add to itself NOW from its controller's untapped sources: its best repeatable, mana-only
     * +N/+x activation (firebreathing, a shade), activated as often as the sources pay in total mana and in every
     * coloured pip, capped at an activation limit.
     */
    static int pumpNow(Card c, int[] src) {
        int best = 0;
        for (forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
            try {
                if (!sa.isActivatedAbility() || sa.isManaAbility() || sa.getApi() != forge.game.ability.ApiType.Pump
                        || sa.hasParam("SorcerySpeed") || sa.hasParam("ActivationPhases") || sa.getPayCosts() == null
                        || sa.getPayCosts().hasTapCost() || sa.getPayCosts().getTotalMana() == null
                        || sa.getParam("NumAtt") == null) {
                    continue;
                }
                final int n = Integer.parseInt(sa.getParam("NumAtt").trim().replace("+", ""));
                final forge.card.mana.ManaCost mc = sa.getPayCosts().getTotalMana();
                final int cost = mc.getCMC();
                if (n <= 0 || cost <= 0) {
                    continue;
                }
                int acts = src[0] / cost;
                final String shards = mc.toString();
                for (int k = 0; k < 5; k++) {
                    final String pip = "{" + "WUBRG".charAt(k) + "}";
                    final int pips = (shards.length() - shards.replace(pip, "").length()) / pip.length();
                    if (pips > 0) {
                        acts = Math.min(acts, src[k + 1] / pips);
                    }
                }
                acts = Math.min(acts, Math.max(0, CombatTricks.activationsLeft(sa)));
                best = Math.max(best, acts * n);
            } catch (RuntimeException ignored) {
                Failures.fail("RaceFeatures.pumpNow", ignored);
                // a variable amount or an unusual cost: not counted
            }
        }
        return best;
    }

    /** Whether the card has any activated Pump or Regenerate at all: the cheap test before counting mana. */
    static boolean hasManaActivatedPumpOrRegen(Card c) {
        for (forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
            if (sa.isActivatedAbility() && !sa.isManaAbility()) {
                final forge.game.ability.ApiType api = sa.getApi();
                if (api == forge.game.ability.ApiType.Pump || api == forge.game.ability.ApiType.Regenerate) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Its own regeneration, payable now from its controller's untapped sources (total mana only). */
    static boolean regenNow(Card c, int[] src) {
        try {
            if (!LiveMemo.get(c, LiveMemo.SHIELDABLE, c::canBeShielded)) {
                return false;
            }
            for (forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
                if (sa.isActivatedAbility() && sa.getApi() == forge.game.ability.ApiType.Regenerate
                        && sa.getPayCosts() != null && !sa.getPayCosts().hasTapCost()
                        && sa.getPayCosts().getTotalMana() != null
                        && sa.getPayCosts().getTotalMana().getCMC() <= src[0]) {
                    return true;
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("RaceFeatures.regenNow", ignored);
            // treated as not regenerating
        }
        return false;
    }

    /**
     * Indestructible, or able to regenerate on any turn of the race: a shield already up, or its own regeneration
     * costing no more than its controller's lands (every land untaps each turn).
     */
    static boolean survivesDeath(Card c) {
        if (CombatOverlay.hasKeyword(c, Keyword.INDESTRUCTIBLE)) {
            return true;
        }
        try {
            if (!LiveMemo.get(c, LiveMemo.SHIELDABLE, c::canBeShielded)) {
                return false;
            }
            if (c.getShieldCount() > 0) {
                return true;
            }
            final int lands = CombatOverlay.landsIn(c.getController());
            for (forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
                if (sa.isActivatedAbility() && sa.getApi() == forge.game.ability.ApiType.Regenerate
                        && sa.getPayCosts() != null && sa.getPayCosts().getTotalMana() != null
                        && sa.getPayCosts().getTotalMana().getCMC() <= lands) {
                    return true;
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("RaceFeatures.survivesDeath", ignored);
            // an unusual card: treated as mortal
        }
        return false;
    }
}
