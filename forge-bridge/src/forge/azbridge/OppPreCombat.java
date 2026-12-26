package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.phase.PhaseHandler;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** WHAT WE DO BEFORE THEIR ATTACK IS PART OF IT. *** PreCombat's mirror on the opponent's turn: at
 * their beginning of combat, the last priority before attackers are declared, every option of ours aimed at a creature
 * of theirs that could attack this turn and takes it out of the attack (a kill, a tap, a bounce, a blink) is laid, and THEIR attack
 * searched on it as well as on a copy with nothing done. The candidate that leaves their best attack worth least to them
 * is played, if it beats passing by GAP.
 *
 * <p>Their attack is the combat solver's from their side (CombatSolver's inverted mode): outcomes valued from OUR seat,
 * with our own view of what is hidden, and negated, so the search picks the attack worst for us and our best blocks
 * against it. They are modelled as we already model their blocks: their board, untapped mana and board abilities, no
 * cards in hand -- their hand is emptied on the copy, so the solver's own-hand reads (tricks, the crack-back) see none.
 * A cast is scored as PreCombat scores one.
 *
 * <p>Searched only when there is something to search: a candidate exists. A solver pick ("oppprecombat"): never a
 * rollout deviation point. Its copies draw from their own seeded generator and the game's is put back.
 */
final class OppPreCombat {
    private OppPreCombat() {
    }

    static final double GAP = 0.1;
    static final boolean TRACE = AzFlags.on("oppprecombattrace");
    static final AtomicLong ASKED = new AtomicLong();
    static final AtomicLong SEARCHED = new AtomicLong();
    static final AtomicLong PLAYED = new AtomicLong();
    static final AtomicLong NANOS = new AtomicLong();
    private static final AtomicInteger LINES = new AtomicInteger();

    /** Is {@code o} aimed at a creature of theirs that could attack this turn (untapped, able to attack now)? */
    static boolean candidate(ExternalDecisionOption o, Game g, Player me) {
        if (!o.isPass && o.holdWindow < 0 && o.sourceAbility != null && forcesAttack(o.sourceAbility)
                && attackerOfTheirs(g, me)) {
            return true;                                   // their creatures made to attack: laid on a copy
        }
        if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || o.secondaryIsPlayerEntity
                || o.secondaryEntityId < 0) {
            return false;
        }
        final Card t = g.findById(o.secondaryEntityId);
        // only what takes it out of their attack (a kill, tap, bounce, blink or pin; X damage, whose X the option
        // carries): anything else changes nothing before attackers that it would not change after them. One the overlay
        // cannot lay (their Aura falls off the bounced creature) is still a candidate: trickSets gives it no in-place
        // set, so pick values it on a game copy.
        return t != null && t.isCreature() && t.isInZone(ZoneType.Battlefield) && !me.equals(t.getController())
                && !t.isTapped() && forge.game.combat.CombatUtil.canAttack(t)
                && (CombatTricks.preCombat(o.sourceAbility, t, me) != null
                || CombatTricks.takesOutOnCopy(o.sourceAbility, t, me)
                || forbidsAttack(o.sourceAbility)
                || (o.sourceAbility.getApi() == forge.game.ability.ApiType.DealDamage
                && "X".equals(o.sourceAbility.getParam("NumDmg"))));
    }

    /**
     * Does {@code sa}'s chain make the creature it targets unable to attack (Xathrid Gorgon's petrification: it gains
     * defender)? A link acting on the target -- the targeting link itself, or one Defined at Targeted -- that grants
     * Defender or "can't attack" (an Animate's Keywords, a Pump's KW). Laid on a copy: the overlay does not model it.
     */
    static boolean forbidsAttack(forge.game.spellability.SpellAbility sa) {
        for (forge.game.spellability.SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final boolean atTarget = x.usesTargeting() || "Targeted".equals(x.getParam("Defined"));
            if (!atTarget) {
                continue;
            }
            final String kws = x.getApi() == forge.game.ability.ApiType.Animate ? x.getParam("Keywords")
                    : x.getApi() == forge.game.ability.ApiType.Pump ? x.getParam("KW") : null;
            if (kws != null && (kws.contains("Defender") || kws.contains("can't attack"))) {
                return true;
            }
        }
        return false;
    }

    /**
     * Does {@code sa}'s chain make creatures attack this turn if able (Goblin Diplomats: an effect whose static is
     * Mode$ MustAttack over creatures; a pump granting "attacks each combat if able")? Laid on a copy, their attack
     * search there declares under the requirement Forge enforces: their creatures attack into our blockers.
     */
    static boolean forcesAttack(forge.game.spellability.SpellAbility sa) {
        for (forge.game.spellability.SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final Card host = x.getHostCard();
            if (x.getApi() == forge.game.ability.ApiType.Effect && x.hasParam("StaticAbilities") && host != null) {
                for (String nm : x.getParam("StaticAbilities").split(",")) {
                    final String st = host.getSVar(nm.trim());
                    if (st.contains("Mode$ MustAttack") && st.contains("Creature")) {
                        return true;
                    }
                }
            }
            if ((x.getApi() == forge.game.ability.ApiType.Pump || x.getApi() == forge.game.ability.ApiType.PumpAll)
                    && String.valueOf(x.getParam("KW")).contains("attacks each")) {
                return true;
            }
        }
        return false;
    }

    /** Can a creature of theirs attack now (untapped, able to attack)? */
    private static boolean attackerOfTheirs(Game g, Player me) {
        for (Player p : g.getPlayers()) {
            if (p.equals(me)) {
                continue;
            }
            for (Card c : p.getCreaturesInPlay()) {
                if (!c.isTapped() && forge.game.combat.CombatUtil.canAttack(c)) {
                    return true;
                }
            }
        }
        return false;
    }

    /** The option to play instead of passing toward their combat, or -1. */
    static int pick(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options, float[] logits) {
        final Player me = ctl.getPlayer();
        final PhaseHandler ph = g.getPhaseHandler();
        final Player opp = ph.getPlayerTurn();
        final List<Integer> cands = new ArrayList<>();
        for (int i = 0; i < options.size(); i++) {
            if (candidate(options.get(i), g, me)) {
                cands.add(i);
            }
        }
        if (cands.isEmpty()) {
            return -1;
        }
        agent.windowOpened("oppprecombat");
        cands.sort((x, y) -> Float.compare(logits[y], logits[x]));
        while (cands.size() > PreCombat.MAX) {
            cands.remove(cands.size() - 1);
        }
        PreCombat.countVariants(1, options, cands, g, me);
        final long t0 = System.nanoTime();
        ASKED.incrementAndGet();
        final CopyProbe.Saved saved = CopyProbe.save();
        final long seed = (long) ph.getTurn() * 1_000_003L + g.getRegisteredPlayers().indexOf(me) * 7_919L + 29L;
        try {
            CopyProbe.simulate();
            // *** THEIR ATTACK'S SEARCH, OUR PRE-COMBAT CHOICE AT ITS ROOT (CombatSolver.searchRoot, inverted). *** Its
            // branches: nothing done, and each candidate that is a trick laid before their attack (a kill, tap, bounce,
            // blink or pin of a would-be attacker). X damage, whose X a trick does not carry, keeps its game copies.
            final List<CombatSolver.Branch> branches = new ArrayList<>();
            branches.add(new CombatSolver.Branch(-1, "nothing", null, null));
            final List<Integer> copies = new ArrayList<>();
            long lap = t0;
            for (int i : cands) {
                final List<CombatTricks.Sel> sets = PreCombat.trickSets(ctl, options.get(i), g, me);
                if (sets == null) {
                    copies.add(i);                         // not a trick the overlay lays: its child's board is a copy
                    continue;
                }
                if (sets.isEmpty()) {
                    PreCombat.UNPAYABLE.incrementAndGet(); // a trick that cannot be paid: not castable, not a child
                    continue;
                }
                for (CombatTricks.Sel set : sets) {
                    branches.add(new CombatSolver.Branch(i, options.get(i).description, set, null));
                    IN_PLACE.incrementAndGet();
                }
            }
            lap = PreCombat.part(PreCombat.PART_SET, lap);
            final float[] held = {Float.NaN};
            float noneHere = Float.NaN;
            if (branches.size() > 1 || !copies.isEmpty()) {
                lap = System.nanoTime();
                for (CombatSolver.Branch br : branches) {
                    if (br.set != null) {
                        br.shift = PreCombat.castShift(ctl, agent, me, br.set, held);
                    }
                }
                PreCombat.part(PreCombat.PART_BOARD, lap);
                CombatSolver.searchRoot(ctl, agent, opp, true, branches, GAP);
                noneHere = branches.get(0).score;
                PreCombat.PART_NANOS[PreCombat.PART_NONE].addAndGet(branches.get(0).nanos);
            }
            float noneCopy = Float.NaN;
            int best = -1;
            float bestV = Float.NEGATIVE_INFINITY;
            float bestNone = Float.NaN;
            CombatTricks.Sel bestSet = null;
            for (CombatSolver.Branch br : branches.subList(1, branches.size())) {
                PreCombat.PART_NANOS[PreCombat.PART_ATTACK].addAndGet(br.nanos);
                final float v = br.score;
                SEARCHED.incrementAndGet();
                if (PreCombat.VERIFY) {
                    lap = System.nanoTime();
                    if (Float.isNaN(noneCopy)) {
                        noneCopy = theirAttack(ctl, agent, g, me, opp, null, seed);
                    }
                    // margins over each path's own "nothing", so the two are comparable
                    PreCombat.verify(agent, ctl, g, "oppprecombat", br.what, v - noneHere,
                            score(ctl, agent, g, me, opp, options.get(br.option), seed + (br.option + 1) * 104_729L,
                                    Float.NEGATIVE_INFINITY) - noneCopy);
                    PreCombat.part(PreCombat.PART_VERIFY, lap);
                }
                if (TRACE) {
                    System.out.printf("  [oppprecombat]   %s (in place): %+.4f over nothing %+.4f%n", br.what, v, noneHere);
                }
                if (!Float.isNaN(v) && !Float.isNaN(noneHere) && (best < 0 || v - noneHere > bestV - bestNone)) {
                    bestV = v;
                    bestNone = noneHere;
                    best = br.option;
                    bestSet = br.set;
                }
            }
            // the node's further children, on copy boards: each against the bound its siblings set, scored over the
            // node's own nothing like every other child
            float bar = Float.isNaN(noneHere) ? Float.NEGATIVE_INFINITY : (float) (noneHere + GAP);
            if (best >= 0 && bestV > bar) {
                bar = bestV;
            }
            for (int i : copies) {
                lap = System.nanoTime();
                final float v = score(ctl, agent, g, me, opp, options.get(i), seed + (i + 1) * 104_729L, bar);
                PreCombat.part(PreCombat.PART_COPY, lap);
                SEARCHED.incrementAndGet();
                if (TRACE) {
                    System.out.printf("  [oppprecombat]   %s (copy board): %+.4f over nothing %+.4f%n",
                            options.get(i).description, v, noneHere);
                }
                if (Float.isNaN(v) || Float.isNaN(noneHere)) {
                    continue;
                }
                if (v <= bar) {
                    PreCombat.COPY_CUT.incrementAndGet();  // cut by its siblings' bound: at most the bar, never played
                    continue;
                }
                bar = v;
                bestV = v;
                bestNone = noneHere;
                best = i;
                bestSet = null;
            }
            final float none = bestNone;
            if (best < 0 || Float.isNaN(none) || bestV - none < GAP) {
                return -1;
            }
            PLAYED.incrementAndGet();
            final Card host = options.get(best).sourceAbility.getHostCard();
            if (bestSet != null && host != null) {
                PreCombat.stageChoices(ctl, agent, host.getId(), bestSet);
            }
            PreCombat.fired(agent.gameId(), ctl.seatIndex(), ph.getTurn(), "oppprecombat", options.get(best).description,
                    bestV, none);
            if (LINES.incrementAndGet() <= 60) {
                System.out.printf("OPPPRECOMBAT game %d turn %d: %s before their attack (%+.3f) over passing (%+.3f)%n",
                        agent.gameId(), ph.getTurn(), options.get(best).description, bestV, none);
            }
            return best;
        } catch (RuntimeException e) {
            Failures.fail("OppPreCombat.pick", e);
            return -1;
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    static final AtomicLong IN_PLACE = new AtomicLong();

    /** Their best attack's value FOR US, from the inverted root's value of it (theirs): on the logit scale. */
    private static float theirs(float attack) {
        return Float.isNaN(attack) ? Float.NaN : PreCombat.logit(-attack);
    }

    /**
     * A candidate's score on the scale of {@code none}, as PreCombat scores a cast: a child of the
     * node on a copy board. Its cast-alone term comes first, so its search of their attack stops against the bound
     * {@code bar} its siblings set, shifted by it: once one of their attacks leaves us below it, it is cut (at most bar).
     */
    private static float score(ExternalController ctl, NetAgent agent, Game live, Player me, Player opp,
                               ExternalDecisionOption opt, long seed, float bar) {
        float shift = 0f;
        CopyProbe.seed(seed + 1);
        final Object[] cast = PreCombat.copyWith(ctl, live, me, opt);
        CopyProbe.seed(seed + 2);
        final Object[] held = PreCombat.copyWith(ctl, live, me, null);
        if (cast == null || held == null) {
            return Float.NaN;
        }
        final Float vCast = agent.valuer().valueOfGame(ctl, (Game) cast[0], (Player) cast[1]);
        final Float vHeld = agent.valuer().valueOfGame(ctl, (Game) held[0], (Player) held[1]);
        if (vCast == null || vHeld == null) {
            return Float.NaN;
        }
        shift = PreCombat.charged(PreCombat.logit(vCast) - PreCombat.logit(vHeld));
        final float stop = Float.isInfinite(bar) || Float.isNaN(bar) ? Float.POSITIVE_INFINITY
                : (float) -Math.tanh(bar + shift);
        final float after = theirAttack(ctl, agent, live, me, opp, opt, seed, stop);
        return Float.isNaN(after) ? Float.NaN : after - shift;
    }

    /**
     * Their best attack's value FOR US, on an exact copy with {@code opt} (null: nothing) cast and resolved first, their
     * hand emptied: the inverted solver's best attack value is the negated value of the attack worst for us.
     */
    private static float theirAttack(ExternalController ctl, NetAgent agent, Game live, Player me, Player opp,
                                     ExternalDecisionOption opt, long seed) {
        return theirAttack(ctl, agent, live, me, opp, opt, seed, Float.POSITIVE_INFINITY);
    }

    /** {@link #theirAttack} stopped once one of their attacks is worth {@code stop} to them (searchRoot's inverted bound). */
    private static float theirAttack(ExternalController ctl, NetAgent agent, Game live, Player me, Player opp,
                                     ExternalDecisionOption opt, long seed, float stop) {
        CopyProbe.seed(seed);
        final Object[] c = PreCombat.copyWith(ctl, live, me, opt);
        if (c == null) {
            return Float.NaN;
        }
        final Game copy = (Game) c[0];
        Player copyOpp = null;
        for (Player p : copy.getPlayers()) {
            if (p.getId() == opp.getId()) {
                copyOpp = p;
            }
        }
        if (copyOpp == null) {
            return Float.NaN;
        }
        // Card by card, then the copy's own trigger table rebuilt, before the solver copies this copy. A silent wholesale
        // clear leaves the hand cards in the trigger table this copy still holds lazily from the live game, and the
        // solver's copy of it then maps them through a copier that never saw them ("Couldn't map"): that rollout is lost.
        final forge.game.zone.PlayerZone hand = copyOpp.getZone(ZoneType.Hand);
        for (final Card x : new ArrayList<>(hand.getCards())) {
            hand.remove(x);
        }
        copy.getTriggerHandler().resetActiveTriggers();
        final CombatSolver s = new CombatSolver(ctl, agent, copyOpp, true);
        s.bound(Float.NEGATIVE_INFINITY, stop);
        final float theirs = s.dryAttackValue();
        return Float.isNaN(theirs) ? Float.NaN : PreCombat.logit(-theirs);
    }

    /**
     * *** THEIR BEST TRICKLESS ATTACK'S VALUE FOR US, AT OUR BLOCK (trick reading's alternative). *** On an exact copy at
     * our block their attack is undone -- each of {@code attackers} taken out of combat and untapped (an attacker is
     * tapped by attacking unless it has vigilance) -- their hand emptied (the inverted search reads its own side's hand,
     * and theirs is hidden from us), and the inverted solver searches their attack as at their beginning of combat.
     * *** THE EMPTIED HAND IS TAKEN BACK OUT. *** A copy without their hand values their position lower than the live
     * game does; the solver value net's reading of the copy before and after the hand is emptied is that shift, and it
     * is subtracted, so the level is on our block values' footing. *** NO BLOCK SEARCH OF OURS RUNS HERE. *** This is
     * called from inside our live block declaration, and a nested block declaration on a copy left objects of the copy
     * in the live game's static effects (later copies of the live game then failed to map them). An attack trigger
     * that already resolved stays resolved on the copy: counted, not undone. NaN when no copy could be made. The copies
     * draw from their own seeded generator and the game's is put back.
     */
    static float tricklessAttack(ExternalController ctl, NetAgent agent, Game live, Player me, Player opp,
                                 List<Card> attackers, long seed) {
        final CopyProbe.Saved saved = CopyProbe.save();
        try {
            CopyProbe.simulate();
            CopyProbe.seed(seed);
            final Object[] c = PreCombat.copyWith(ctl, live, me, null);
            if (c == null) {
                return Float.NaN;
            }
            final Game copy = (Game) c[0];
            Player copyOpp = null;
            for (Player p : copy.getPlayers()) {
                if (p.getId() == opp.getId()) {
                    copyOpp = p;
                }
            }
            if (copyOpp == null) {
                return Float.NaN;
            }
            final Player copyMe = (Player) c[1];
            final Float full = agent.valuer().valueOfGame(ctl, copy, copyMe);
            final forge.game.zone.PlayerZone hand = copyOpp.getZone(ZoneType.Hand);
            for (final Card x : new ArrayList<>(hand.getCards())) {
                hand.remove(x);
            }
            copy.getTriggerHandler().resetActiveTriggers();
            final Float emptied = agent.valuer().valueOfGame(ctl, copy, copyMe);
            final forge.game.combat.Combat cc = copy.getPhaseHandler().getCombat();
            if (cc == null || full == null || emptied == null) {
                return Float.NaN;
            }
            for (Card a : attackers) {
                final Card ca = copy.findById(a.getId());
                if (ca == null) {
                    continue;
                }
                if (cc.isAttacking(ca)) {
                    cc.removeFromCombat(ca);
                }
                if (ca.isTapped() && !ca.hasKeyword(forge.game.keyword.Keyword.VIGILANCE)) {
                    ca.setTapped(false);
                }
            }
            final CombatSolver s = new CombatSolver(ctl, agent, copyOpp, true);
            final float theirs = s.dryAttackValue();
            return Float.isNaN(theirs) ? Float.NaN : -theirs - (emptied - full);
        } catch (RuntimeException e) {
            Failures.fail("OppPreCombat.tricklessAttack", e);
            return Float.NaN;
        } finally {
            saved.restore();
        }
    }

    static String report() {
        return String.format("  OPP PRECOMBAT: %,d of their beginnings of combat with a candidate, %,d weighed (%,d in place), %,d "
                + "played, %.1f s%n", ASKED.get(), SEARCHED.get(), IN_PLACE.get(), PLAYED.get(), NANOS.get() / 1e9);
    }
}
