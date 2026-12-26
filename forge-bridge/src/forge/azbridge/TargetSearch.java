package forge.azbridge;

import forge.ai.simulation.GameCopier;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.ability.AbilityKey;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.Trigger;
import forge.game.trigger.WrappedAbility;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** A TARGET IS CHOSEN BY RESOLVING IT. *** A target decision -- a trigger's (enters, dies,
 * attacks, upkeep), or a spell's or ability's target past the one its option bundles -- is decided by one-ply search,
 * as {@link XExpand} decides an X: for every option the ability is resolved on a game copy with the targets chosen so
 * far plus that candidate ("done": the targets so far), and the board it leaves is valued by the judge
 * ({@link Valuer#valueOfGame}); the best is played, the policy's own pick on a tie. A spell or an activated ability is
 * cast and paid on the copy, so the mana it spends is spent there; a trigger, which costs nothing and is not on the
 * stack yet, is resolved as a trigger resolves, its triggering objects mapped onto the copy. RolloutController answers
 * every question the copy asks, and the copies draw from their own seeded generator, never the game's.
 *
 * <p>*** WHY A COPY, NOT AN OVERLAY. *** A target decides an arbitrary effect -- counters, draws, an Aura, a copy --
 * and Forge resolving it is exact where a model of each effect would be a second rules engine.
 *
 * <p>Left to the policy, and counted: a step still below the ability's minimum (nothing it could resolve with yet), an
 * ability whose chain holds another targeted link (its later targets are not chosen yet), a link that is not the chain's
 * root, and an entity chosen while an effect resolves (not a target: {@link ExternalController#targetingSa} is unset).
 * A pick of this search is the solver's ("targetsearch"): recorded by rule, and a replay's prefix re-applies it.
 */
final class TargetSearch {
    private TargetSearch() {
    }

    /** -Daz.targetsearchtrace (diagnostic): every option's value, per decision. */
    static final boolean TRACE = AzFlags.on("targetsearchtrace");

    /** Whether a per-option line is wanted: traced (TRACE), or kept with a recorded decision (DecisionRecord.Notes). */
    private static boolean noting() {
        return TRACE || DecisionRecord.Notes.on();
    }

    /** A per-option line: printed when tracing, and kept with the decision being recorded, if one is. */
    private static void note(String line) {
        if (TRACE) {
            System.out.println(line);
        }
        DecisionRecord.Notes.add(line);
    }

    static final AtomicLong ASKED = new AtomicLong();
    static final AtomicLong SEARCHED = new AtomicLong();
    static final AtomicLong CHANGED = new AtomicLong();
    static final AtomicLong COPIES = new AtomicLong();
    static final AtomicLong FAILED = new AtomicLong();
    static final AtomicLong NONE_RESOLVED = new AtomicLong();
    static final AtomicLong LEFT_MIN = new AtomicLong();
    static final AtomicLong LEFT_CHAIN = new AtomicLong();
    static final AtomicLong NANOS = new AtomicLong();
    static final AtomicLong LINES = new AtomicLong();

    /** The option to play for this target decision, or -1 to keep {@code policyPick}. */
    static int pick(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options, int policyPick) {
        final SpellAbility sa = ctl.targetingSa;
        final List<GameEntity> cands = ctl.targetingCands;
        if (TRACE && sa != null && ExternalController.damageChainLink(sa) != null) {
            System.out.println("  [chain-pick-entry] " + sa.getHostCard() + " link '" + sa.getParam("NumDmg") + "' options "
                    + options.size() + " cands " + (cands == null ? "null" : String.valueOf(cands.size())) + LogTag.where(g));
        }
        if (sa == null || cands == null || options.size() < 2) {
            return -1;
        }
        ASKED.incrementAndGet();
        final SpellAbility root = sa instanceof WrappedAbility w ? w.getWrappedAbility() : sa;
        if (TRACE && ExternalController.damageChainLink(root) != null) {
            System.out.println("  [chain-pick] " + root.getHostCard() + " link '" + root.getParam("NumDmg") + "' options "
                    + options.size() + " later " + laterTargets(root) + " single " + singleTargetChain(root)
                    + " plan " + (ctl.chainPlan != null) + LogTag.where(g));
        }
        final int planned = chainAnswer(ctl, root, options, cands);
        if (planned >= 0) {
            return planned;                                // the chain's plan, made at its first link
        }
        if (laterTargets(root) && randomChoiceChain(root)) {
            final int first = randomChoicePick(ctl, agent, g, sa, root, options, cands);
            if (first >= 0) {
                return first;
            }
        }
        if (laterTargets(root) && singleTargetChain(root)) {
            final int first = jointChainPick(ctl, agent, g, sa, root, options, cands);
            if (first >= 0) {
                return first;
            }
        }
        if (laterTargets(root)) {
            LEFT_CHAIN.incrementAndGet();
            UNRESOLVED.computeIfAbsent("(left to the policy) " + (sa.getHostCard() == null ? "?" : sa.getHostCard().getName())
                    + ": a targeted link after this one -- "
                    + String.valueOf(root.getHostCard() == null ? "" : sa.getStackDescription()).split("\n")[0],
                    k -> new AtomicLong()).incrementAndGet();
            return -1;
        }
        if (sa.getTargets().size() + 1 < sa.getMinTargets()) {
            LEFT_MIN.incrementAndGet();
            return -1;
        }
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        final long seed = (long) g.getPhaseHandler().getTurn() * 1_000_003L + ctl.seatIndex() * 7_919L
                + (sa.getHostCard() == null ? 0 : sa.getHostCard().getId()) * 31L + sa.getTargets().size();
        try {
            CopyProbe.simulate();
            final List<GameObject> have = new ArrayList<>();
            sa.getTargets().forEach(have::add);
            final java.util.Set<String> why = new java.util.TreeSet<>();
            float best = Float.NEGATIVE_INFINITY;
            float atPolicy = Float.NaN;
            int bi = -1;
            for (int i = 0; i < options.size(); i++) {
                final ExternalDecisionOption o = options.get(i);
                final List<GameObject> ts = new ArrayList<>(have);
                if (o.isPass) {
                    if (!sa.isMinTargetChosen()) {
                        continue;
                    }
                } else {
                    final int k = o.moveId - 1;
                    if (k < 0 || k >= cands.size()) {
                        continue;
                    }
                    ts.add(cands.get(k));
                }
                CopyProbe.seed(seed + (i + 1) * 104_729L);
                WHY.remove();
                final Float v = valueOf(ctl, agent, g, sa, root, ts, null, (byte) 0);
                COPIES.incrementAndGet();
                if (noting()) {
                    note(String.format("  [targetsearch] %s -> %s: %s", sa.getHostCard() == null ? "?" : sa.getHostCard().getName(),
                            o.isPass ? "(done)" : o.description,
                            v == null ? "could not resolve on the copy (" + WHY.get() + ")" : String.format("%+.4f", v)));
                }
                if (v == null) {
                    why.add(WHY.get() == null ? "?" : WHY.get());
                    continue;
                }
                if (i == policyPick) {
                    atPolicy = v;
                }
                if (v > best) {
                    best = v;
                    bi = i;
                }
            }
            if (bi < 0) {
                NONE_RESOLVED.incrementAndGet();
                // what this decision was, and why none of its options resolved: the report's breakdown
                UNRESOLVED.computeIfAbsent((sa.getHostCard() == null ? "?" : sa.getHostCard().getName())
                        + (sa.isTrigger() || root.isTrigger() ? " (trigger" + (root.getTrigger() == null ? ""
                        : ", " + root.getTrigger().getMode()) + ")" : sa.isSpell() ? " (spell)" : " (ability)")
                        + ": " + String.join("; ", why), k -> new AtomicLong()).incrementAndGet();
                return -1;
            }
            if (!Float.isNaN(atPolicy) && atPolicy >= best) {
                bi = policyPick;                           // a tie keeps the policy's own pick
            }
            SEARCHED.incrementAndGet();
            if (bi != policyPick) {
                CHANGED.incrementAndGet();
                if (LINES.incrementAndGet() <= 40) {
                    System.out.printf("TARGETSEARCH game %d turn %d: %s -> %s (%+.3f) over the policy's %s (%s)%n",
                            agent.gameId(), g.getPhaseHandler().getTurn(),
                            sa.getHostCard() == null ? "?" : sa.getHostCard().getName(), options.get(bi).description, best,
                            policyPick >= 0 && policyPick < options.size() ? options.get(policyPick).description : "-",
                            Float.isNaN(atPolicy) ? "not resolved" : String.format("%+.3f", atPolicy));
                }
            }
            return bi;
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.pick", e);
            FAILED.incrementAndGet();
            return -1;
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }


    static final AtomicLong PW_ASKED = new AtomicLong();
    static final AtomicLong PW_SEARCHED = new AtomicLong();
    static final AtomicLong PW_CHANGED = new AtomicLong();
    static final AtomicLong PW_COPIES = new AtomicLong();
    static final AtomicLong PW_ANSWERED = new AtomicLong();
    static final AtomicLong PW_UNVALUED = new AtomicLong();
    static final AtomicLong PW_LEFT = new AtomicLong();
    static final AtomicLong PW_NANOS = new AtomicLong();
    static final AtomicLong PW_FACE = new AtomicLong();
    private static final AtomicLong PW_LINES = new AtomicLong();
    /** How far the judge must rate the searched target above the policy's before it replaces the policy's. */
    static final float AIM_BAR = 0.10f;
    /** Their answers per target, the empty one included (CombatTricks.singles: each action alone, at each count). */
    private static final int PW_ANSWER_CAP = 12;

    /** One answer of theirs to our ability: a name for the trace and its play on a copy (null: they do nothing). */
    private record PwAnswer(String name, Answer answer) {
    }

    /**
     * *** THE POLICY PICKS WHAT TO CAST OR ACTIVATE; ITS BUNDLED TARGET IS SEARCHED. *** A spell or ability with a target
     * bundles its first target into the option (Burst Lightning -> X), so the target search (target decisions only)
     * never saw it, and which creature a removal spell took, or +2 aimed at their face over the creature it kills, was
     * the policy's alone. Any spell or activated ability, a loyalty ability included. Here every option of the picked ability (the same ability and
     * X, another target) is activated on a game copy and valued by the judge, AFTER THEIR ANSWER: where the target is
     * their creature, they respond from their board as the combat search lets them (CombatTricks' catalogue aimed at
     * it, each action alone at each count their mana pays, or nothing), and their mana regeneration is added by the
     * overlay's rule (a shield whenever it is payable after that answer, so the worst for us includes it wherever it
     * saves the creature). Their answer worst for us is the target's value; the best target is played, the policy's own
     * on a tie. Their hand is not read: a trick from hand is not an answer here.
     *
     * <p>A target whose copy fails, or whose answers cannot all be valued, is not offered; when the policy's own target
     * is among those the decision stays the policy's. A pick of this search is the solver's ("pwaim").
     */
    static int pwPick(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options, int policyPick) {
        if (policyPick < 0 || policyPick >= options.size()) {
            return -1;
        }
        final ExternalDecisionOption po = options.get(policyPick);
        final SpellAbility sa = po.sourceAbility;
        if (po.isPass || po.holdWindow >= 0 || sa == null || sa.isManaAbility() || !sa.usesTargeting()
                || !(sa.isPwAbility() || sa.isSpell() || sa.isActivatedAbility())) {
            return -1;
        }
        final List<Integer> sib = new ArrayList<>();
        final List<GameEntity> targetOf = new ArrayList<>();
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPass || o.holdWindow >= 0 || o.sourceAbility != sa || !java.util.Objects.equals(o.x, po.x)) {
                continue;
            }
            final GameEntity t = ctl.findTargetEntity(o.secondaryEntityId);
            if (t != null) {
                sib.add(i);
                targetOf.add(t);
            }
        }
        if (sib.size() < 2 || !sib.contains(policyPick)) {
            return -1;
        }
        PW_ASKED.incrementAndGet();
        if (laterTargets(sa) || sa.getMinTargets() > 1) {
            PW_LEFT.incrementAndGet();                     // more than the one bundled target: not fixed by the option
            return -1;
        }
        final Player me = ctl.getPlayer();
        // *** BURN NEVER GOES TO THEIR FACE BY THIS SEARCH WHILE IT CAN HIT A CREATURE OR A PLANESWALKER. *** The judge
        // reads the board one ply after the burn resolves, and there a point of their life can outweigh the creature the
        // burn would have killed, which it does not. Burn at their face is for lethal, and lethal is not this search's:
        // their face is still valued, as the bar a creature must beat when the policy aimed there, but never picked here.
        boolean cardTarget = false;
        for (GameEntity t : targetOf) {
            cardTarget |= t instanceof Card;
        }
        final boolean noFace = cardTarget && sa.getApi() == forge.game.ability.ApiType.DealDamage;
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        final long seed = (long) g.getPhaseHandler().getTurn() * 1_000_003L + ctl.seatIndex() * 7_919L
                + (sa.getHostCard() == null ? 0 : sa.getHostCard().getId()) * 31L + 17L;
        try {
            CopyProbe.simulate();
            float best = Float.NEGATIVE_INFINITY;
            float atPolicy = Float.NaN;
            int bi = -1;
            for (int k = 0; k < sib.size(); k++) {
                final int i = sib.get(k);
                final GameEntity t = targetOf.get(k);
                final boolean face = noFace && t instanceof Player p && p.isOpponentOf(me);
                if (face && i != policyPick) {
                    PW_FACE.incrementAndGet();             // not pickable here, and no bar to set: not valued
                    continue;
                }
                float worst = Float.POSITIVE_INFINITY;
                String worstBy = null;
                String unvalued = null;
                int a = 0;
                for (PwAnswer ans : answersTo(me, t)) {
                    CopyProbe.seed(seed + (i + 1) * 104_729L + (a++) * 7_877L);
                    WHY.remove();
                    final Float v = valueOf(ctl, agent, g, sa, sa, List.of(t), null, (byte) 0, null, ans.answer());
                    PW_COPIES.incrementAndGet();
                    if (v == null) {
                        if (ANSWER_UNAVAILABLE.equals(WHY.get())) {
                            continue;                      // that answer is not theirs to make on this board
                        }
                        unvalued = ans.name() + ": " + WHY.get();
                        break;
                    }
                    if (ans.answer() != null) {
                        PW_ANSWERED.incrementAndGet();
                    }
                    if (noting()) {
                        note(String.format("  [pwaim] %s -> %s, they answer %s: %+.4f", sa.getHostCard(),
                                options.get(i).description, ans.name(), v));
                    }
                    if (v < worst) {
                        worst = v;
                        worstBy = ans.name();
                    }
                }
                if (unvalued != null || worstBy == null) {
                    PW_UNVALUED.incrementAndGet();
                    if (noting()) {
                        note(String.format("  [pwaim] %s -> %s not valued (%s)", sa.getHostCard(),
                                options.get(i).description, unvalued));
                    }
                    continue;
                }
                if (i == policyPick) {
                    atPolicy = worst;
                }
                if (face) {
                    continue;                              // the policy's bar, never the search's pick
                }
                if (worst > best) {
                    best = worst;
                    bi = i;
                }
            }
            if (bi < 0 || Float.isNaN(atPolicy)) {
                return -1;                                 // the policy's own target unvalued: nothing to compare it with
            }
            if (atPolicy >= best - AIM_BAR) {
                bi = policyPick;                           // a tie, or a margin inside the bar, keeps the policy's own pick
            }
            PW_SEARCHED.incrementAndGet();
            if (bi != policyPick) {
                PW_CHANGED.incrementAndGet();
                if (PW_LINES.incrementAndGet() <= 40) {
                    System.out.printf("AIM game %d turn %d: %s -> %s (%+.3f) over the policy's %s (%+.3f)%n",
                            agent.gameId(), g.getPhaseHandler().getTurn(), sa.getHostCard(), options.get(bi).description,
                            best, po.description, atPolicy);
                }
            }
            return bi;
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.pwPick", e);
            FAILED.incrementAndGet();
            return -1;
        } finally {
            saved.restore();
            PW_NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    /**
     * Their answers to our ability aimed at {@code t}: nothing first; where {@code t} is their creature, each set of
     * their board's catalogue aimed at it (CombatTricks.singles), and each of those (nothing included) followed by
     * their regeneration of it where one is payable after it -- the overlay's rule, a shield whenever it can be paid.
     */
    private static List<PwAnswer> answersTo(Player me, GameEntity t) {
        final List<PwAnswer> out = new ArrayList<>();
        out.add(new PwAnswer("nothing", null));
        if (!(t instanceof Card c) || !c.isCreature() || !c.isInPlay() || c.getController() == null
                || !c.getController().isOpponentOf(me)) {
            return out;
        }
        final Player them = c.getController();
        final List<CombatTricks.Entry> cat = CombatTricks.catalogue(them, false);
        final List<CombatTricks.Sel> sels = cat.isEmpty() ? List.of(new CombatTricks.Sel())
                : CombatTricks.singles(CombatTricks.aim(cat, them, List.of(c),
                        (s, x) -> CombatTricks.canTargetLive(s, x, them)), CombatTricks.sources(them, java.util.Set.of()),
                PW_ANSWER_CAP);
        final boolean shield = c.canBeShielded() && CombatRollout.regenerationFor(them, c) != null;
        for (CombatTricks.Sel s : sels) {
            if (!s.isEmpty()) {
                out.add(new PwAnswer(s.describe(), (copier, copy) -> {
                    CombatRollout.playTricks(s, copier::find, onCopy(copier, them), false);
                    return true;
                }));
            }
            if (shield) {
                out.add(new PwAnswer((s.isEmpty() ? "" : s.describe() + " + ") + "regenerate", (copier, copy) -> {
                    final Player tc = onCopy(copier, them);
                    if (!s.isEmpty()) {
                        CombatRollout.playTricks(s, copier::find, tc, false);
                    }
                    if (!(copier.find(c) instanceof Card cc) || !cc.isInPlay()) {
                        return false;                      // the answer before it already took the creature away
                    }
                    final SpellAbility r = CombatRollout.regenerationFor(tc, cc);
                    return r != null && forge.ai.ComputerUtil.playNoStack(tc, r, copy, false);
                }));
            }
        }
        return out;
    }

    private static Player onCopy(GameCopier copier, Player p) {
        if (!(copier.find(p) instanceof Player x)) {
            throw new IllegalStateException("player not on the copy: " + p);
        }
        return x;
    }

    static final AtomicLong COLOUR_ASKED = new AtomicLong();
    static final AtomicLong COLOUR_SEARCHED = new AtomicLong();
    static final AtomicLong COLOUR_CHANGED = new AtomicLong();

    /**
     * *** A COLOUR CHOSEN WHILE AN EFFECT RESOLVES IS CHOSEN BY RESOLVING IT. *** (Stave Off's protection, Brave the
     * Elements' colour, a "choose a color" as a permanent enters.) Each offered colour is forced on a copy and the rest
     * of the effect and the stack resolved there (valueOf), the board valued by the judge, the best played, the policy's
     * pick on a tie. A mana ability's colour is the payment's, never this. A protection colour the combat search's trick
     * plan chose is answered from the plan before this is asked (ExternalController.chooseProtectionType).
     */
    static int pickColor(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options,
                         int policyPick) {
        final SpellAbility ctx = ctl.choiceContextNow();
        if (ctx == null || ctx.isManaAbility() || options.size() < 2) {
            return -1;
        }
        for (ExternalDecisionOption o : options) {
            if (o.isPass || o.colorMask == 0) {
                return -1;                                 // not a plain choice among colours
            }
        }
        COLOUR_ASKED.incrementAndGet();
        final SpellAbility link = ctx instanceof WrappedAbility w ? w.getWrappedAbility() : ctx;
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        final long seed = (long) g.getPhaseHandler().getTurn() * 1_000_003L + ctl.seatIndex() * 7_919L
                + (link.getHostCard() == null ? 0 : link.getHostCard().getId()) * 31L + 29L;
        try {
            CopyProbe.simulate();
            float best = Float.NEGATIVE_INFINITY;
            float atPolicy = Float.NaN;
            int bi = -1;
            final java.util.Set<String> why = new java.util.TreeSet<>();
            for (int i = 0; i < options.size(); i++) {
                final ExternalDecisionOption o = options.get(i);
                CopyProbe.seed(seed + (i + 1) * 104_729L);
                WHY.remove();
                final List<GameObject> aimed = new ArrayList<>();
                if (link.getTargets() != null) {
                    link.getTargets().forEach(aimed::add);
                }
                final Float v = valueOf(ctl, agent, g, ctx, link, aimed, null, (byte) o.colorMask);
                COPIES.incrementAndGet();
                if (noting()) {
                    note(String.format("  [coloursearch] %s -> %s: %s", link.getHostCard() == null ? "?"
                            : link.getHostCard().getName(), o.description,
                            v == null ? "could not resolve on the copy (" + WHY.get() + ")" : String.format("%+.4f", v)));
                }
                if (v == null) {
                    why.add(String.valueOf(WHY.get()));
                    continue;
                }
                if (i == policyPick) {
                    atPolicy = v;
                }
                if (v > best) {
                    best = v;
                    bi = i;
                }
            }
            if (bi < 0) {
                NONE_RESOLVED.incrementAndGet();
                UNRESOLVED.computeIfAbsent("(colour) " + (link.getHostCard() == null ? "?" : link.getHostCard().getName())
                        + " " + (link.getApi() == null ? "?" : link.getApi()) + ": " + String.join("; ", why),
                        k -> new AtomicLong()).incrementAndGet();
                return -1;
            }
            if (!Float.isNaN(atPolicy) && atPolicy >= best) {
                bi = policyPick;                           // a tie keeps the policy's own pick
            }
            COLOUR_SEARCHED.incrementAndGet();
            if (bi != policyPick) {
                COLOUR_CHANGED.incrementAndGet();
                if (LINES.incrementAndGet() <= 40) {
                    System.out.printf("COLOURSEARCH game %d turn %d: %s -> %s (%+.3f) over the policy's %s (%s)%n",
                            agent.gameId(), g.getPhaseHandler().getTurn(),
                            link.getHostCard() == null ? "?" : link.getHostCard().getName(), options.get(bi).description,
                            best, policyPick >= 0 && policyPick < options.size() ? options.get(policyPick).description : "-",
                            Float.isNaN(atPolicy) ? "not resolved" : String.format("%+.3f", atPolicy));
                }
            }
            return bi;
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.pickColor", e);
            FAILED.incrementAndGet();
            return -1;
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    /** Targets tried per targeted mode at most. */
    static final int MODE_TARGETS_MAX = 12;

    /**
     * Our board, valued by the judge, after trigger {@code sa} resolves on an exact copy with the mode {@code modeText}:
     * the copy's host's trigger of the same text, its offered mode of that text (CharmEffect.makePossibleOptions, as the
     * live choice offers them), resolved, and the rest of the stack after it. *** A TARGETED MODE IS WORTH ITS BEST
     * TARGET. *** Each legal target (up to {@link #MODE_TARGETS_MAX}, in id order) is aimed on a copy of its own and
     * valued, and the mode takes the best: the live target is the target search's, so a mode judged by whatever
     * creature Forge's AI would aim it at undervalued it wherever that was not the best. Null when it cannot be played
     * there (WHY says why).
     */
    private static Float modeValue(ExternalController ctl, NetAgent agent, Game live, SpellAbility sa, String modeText) {
        Float best = null;
        for (int k = 0; k < MODE_TARGETS_MAX; k++) {
            final Object[] r = modeValueAt(ctl, agent, live, sa, modeText, k);
            if (r == null) {
                return best;                               // WHY set: this target could not be played
            }
            final Float v = (Float) r[0];
            if (v != null && (best == null || v > best)) {
                best = v;
            }
            if (!(Boolean) r[1]) {
                break;                                     // no further target
            }
        }
        return best;
    }

    /** {value, more targets after this one}: the mode resolved on a fresh copy aimed at its {@code k}-th legal target
     *  (no target when it takes none); null when it cannot be played there. */
    private static Object[] modeValueAt(ExternalController ctl, NetAgent agent, Game live, SpellAbility sa,
                                        String modeText, int k) {
        try {
            final Player me = ctl.getPlayer();
            final CopyProbe.Copy probe = CopyProbe.copy(live, me);
            final Game copy = probe.game;
            final Player copyMe = probe.me;
            if (copy == null || copyMe == null) {
                fail("copy not made");
                return null;
            }
            final Card host = sa.getHostCard();
            final Object ch = host == null ? null : probe.copier.find(host);
            if (!(ch instanceof Card copyHost) || sa.getTrigger() == null) {
                fail("trigger host not on the copy");
                return null;
            }
            SpellAbility charm = null;
            for (forge.game.trigger.Trigger t : copyHost.getTriggers()) {
                if (java.util.Objects.equals(t.getParam("Execute"), sa.getTrigger().getParam("Execute"))) {
                    charm = t.ensureAbility();
                    break;
                }
            }
            if (charm == null) {
                fail("trigger not on the copy's host");
                return null;
            }
            charm.setActivatingPlayer(copyMe);
            forge.game.spellability.AbilitySub mode = null;
            for (forge.game.spellability.AbilitySub m : forge.game.ability.effects.CharmEffect.makePossibleOptions(charm)) {
                if (java.util.Objects.equals(m.getDescription(), modeText)) {
                    mode = m;
                    break;
                }
            }
            if (mode == null) {
                fail("mode not offered on the copy: " + modeText);
                return null;
            }
            mode.setActivatingPlayer(copyMe);
            boolean more = false;
            if (mode.usesTargeting()) {
                final List<GameEntity> cands = new ArrayList<>(
                        ExternalDecisionSupport.filterTargetCandidates(mode, mode.getTargetRestrictions()));
                cands.sort(java.util.Comparator.comparingInt(GameEntity::getId));
                if (k >= cands.size()) {
                    return k == 0 ? new Object[]{null, false} : null;
                }
                ExternalController.resetAllTargets(mode);
                RolloutController.aimAt(mode, cands.get(k));
                more = k + 1 < cands.size();
            } else if (k > 0) {
                return null;
            }
            CopyProbe.hide(ctl, agent, live, me, probe);
            final forge.game.spellability.AbilitySub modeF = mode;
            RolloutController.runAsOurs(copy, true, () -> {
                forge.game.ability.AbilityUtils.resolve(modeF);
                RolloutController.resolveAll(copy);
            });
            final Float v = agent.valuer().valueOfGame(ctl, copy, copyMe);
            if (noting()) {
                note(String.format("  [modesearch]   '%s'%s: %s", modeText, modeF.usesTargeting() && !modeF.getTargets().isEmpty()
                        ? " at " + modeF.getTargets().getFirstTargetedCard() : "", v == null ? "not valued"
                        : String.format("%+.4f", v)));
            }
            return new Object[]{v, more};
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.modeValue", e);
            fail("exception: " + e);
            return null;
        }
    }

    static final AtomicLong MODE_ASKED = new AtomicLong();
    static final AtomicLong MODE_SEARCHED = new AtomicLong();
    static final AtomicLong MODE_CHANGED = new AtomicLong();

    /**
     * *** A TRIGGER'S MODE IS CHOSEN BY RESOLVING IT. *** (Sylvan Scavenging's end step: a +1/+1 counter on a creature of
     * ours, or a 3/3 Raccoon if we control a creature with power 4 or greater.) A modal trigger's mode is chosen as it
     * goes on the stack; each offered mode is forced on a copy (RolloutController.FORCED_MODE), the trigger put on the
     * copy's stack and resolved there with any target the mode takes chosen by the copy's controller (the live target is
     * then the target search's), and the board valued by the judge; the best is played, the policy's pick on a tie. A
     * mode that would resolve to nothing is never offered (ExternalController.doingModes). Only a single choice among
     * modes: a choice that may stop early ("done") stays the policy's.
     */
    static int pickMode(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options,
                        int policyPick) {
        final SpellAbility sa = ctl.modeContextNow();
        if (sa == null || !sa.isTrigger() || options.size() < 2) {
            return -1;
        }
        for (ExternalDecisionOption o : options) {
            if (o.isPass || !(o.contextAbility instanceof forge.game.spellability.AbilitySub)) {
                return -1;
            }
        }
        MODE_ASKED.incrementAndGet();
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        final long seed = (long) g.getPhaseHandler().getTurn() * 1_000_003L + ctl.seatIndex() * 7_919L
                + (sa.getHostCard() == null ? 0 : sa.getHostCard().getId()) * 31L + 37L;
        try {
            CopyProbe.simulate();
            float best = Float.NEGATIVE_INFINITY;
            float atPolicy = Float.NaN;
            int bi = -1;
            final java.util.Set<String> why = new java.util.TreeSet<>();
            for (int i = 0; i < options.size(); i++) {
                final ExternalDecisionOption o = options.get(i);
                CopyProbe.seed(seed + (i + 1) * 104_729L);
                WHY.remove();
                final Float v = modeValue(ctl, agent, g, sa, o.contextAbility.getDescription());
                COPIES.incrementAndGet();
                if (noting()) {
                    note(String.format("  [modesearch] %s -> %s: %s", sa.getHostCard() == null ? "?"
                            : sa.getHostCard().getName(), o.description,
                            v == null ? "could not resolve on the copy (" + WHY.get() + ")" : String.format("%+.4f", v)));
                }
                if (v == null) {
                    why.add(String.valueOf(WHY.get()));
                    continue;
                }
                if (i == policyPick) {
                    atPolicy = v;
                }
                if (v > best) {
                    best = v;
                    bi = i;
                }
            }
            if (bi < 0) {
                NONE_RESOLVED.incrementAndGet();
                UNRESOLVED.computeIfAbsent("(mode) " + (sa.getHostCard() == null ? "?" : sa.getHostCard().getName())
                        + ": " + String.join("; ", why), k -> new AtomicLong()).incrementAndGet();
                return -1;
            }
            if (!Float.isNaN(atPolicy) && atPolicy >= best) {
                bi = policyPick;                           // a tie keeps the policy's own pick
            }
            MODE_SEARCHED.incrementAndGet();
            if (bi != policyPick) {
                MODE_CHANGED.incrementAndGet();
                if (LINES.incrementAndGet() <= 40) {
                    System.out.printf("MODESEARCH game %d turn %d: %s -> %s (%+.3f) over the policy's %s (%s)%n",
                            agent.gameId(), g.getPhaseHandler().getTurn(),
                            sa.getHostCard() == null ? "?" : sa.getHostCard().getName(), options.get(bi).description,
                            best, policyPick >= 0 && policyPick < options.size() ? options.get(policyPick).description : "-",
                            Float.isNaN(atPolicy) ? "not resolved" : String.format("%+.3f", atPolicy));
                }
            }
            return bi;
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.pickMode", e);
            FAILED.incrementAndGet();
            return -1;
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    static final AtomicLong ANSWER_ASKED = new AtomicLong();
    static final AtomicLong ANSWER_SEARCHED = new AtomicLong();
    static final AtomicLong ANSWER_CHANGED = new AtomicLong();
    static final AtomicLong ANSWER_PLACED = new AtomicLong();

    /**
     * *** OUR ANSWER TO A GENERIC CHOICE IS CHOSEN BY RESOLVING IT. *** While an effect resolves and asks us to pick one
     * of its answers (Liliana of the Dark Realms' +X/+X or -X/-X on the creature she aimed at, Primal Clay's mold), each
     * answer is forced on a copy (RolloutController.FORCED_SPELL_CHOICE) and the rest of the effect and the stack
     * resolved there (valueOf), the board valued by the judge, the best played, the policy's pick on a tie. An answer
     * that only says where in its owner's library a card of ours goes (Aetherspouts on our attacker) is valued by our next
     * draw instead (placementPick): no copy shows library order to the judge.
     */
    static int pickSpellChoice(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options,
                               int policyPick) {
        final SpellAbility ctx = ctl.spellChoiceNow();
        final List<SpellAbility> answers = ctl.spellChoiceAnswersNow();
        if (ctx == null || answers == null || options.size() < 2 || answers.size() != options.size()) {
            return -1;
        }
        ANSWER_ASKED.incrementAndGet();
        final SpellAbility link = ctx instanceof WrappedAbility w ? w.getWrappedAbility() : ctx;
        final int placed = placementPick(ctl, agent, g, link, answers, options, policyPick);
        if (placed != NOT_LIBRARY) {
            return placed;
        }
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        final long seed = (long) g.getPhaseHandler().getTurn() * 1_000_003L + ctl.seatIndex() * 7_919L
                + (link.getHostCard() == null ? 0 : link.getHostCard().getId()) * 31L + 37L;
        final Card aimed = targetAbove(link);
        final boolean[] skip = new boolean[options.size()];
        int kept = 0;
        for (int i = 0; i < options.size(); i++) {
            skip[i] = helpsTheOtherSide(scriptOf(answers.get(i)), aimed, ctl.getPlayer());
            kept += skip[i] ? 0 : 1;
        }
        if (kept == 0) {
            java.util.Arrays.fill(skip, false);
        } else if (kept == 1) {
            for (int i = 0; i < options.size(); i++) {
                if (!skip[i]) {
                    ANSWER_PRUNED.incrementAndGet();
                    return i == policyPick ? -1 : i;       // the one answer meant: no copy needed
                }
            }
        }
        try {
            CopyProbe.simulate();
            float best = Float.NEGATIVE_INFINITY;
            float atPolicy = Float.NaN;
            int bi = -1;
            final java.util.Set<String> why = new java.util.TreeSet<>();
            for (int i = 0; i < options.size(); i++) {
                if (skip[i]) {
                    continue;
                }
                CopyProbe.seed(seed + (i + 1) * 104_729L);
                WHY.remove();
                final Float v = valueOf(ctl, agent, g, ctx, link, new ArrayList<>(), null, (byte) 0, null, null, null, i);
                COPIES.incrementAndGet();
                if (noting()) {
                    note(String.format("  [answersearch] %s -> %s: %s", link.getHostCard() == null ? "?"
                            : link.getHostCard().getName(), options.get(i).description,
                            v == null ? "could not resolve on the copy (" + WHY.get() + ")" : String.format("%+.4f", v)));
                }
                if (v == null) {
                    why.add(String.valueOf(WHY.get()));
                    continue;
                }
                if (i == policyPick) {
                    atPolicy = v;
                }
                if (v > best) {
                    best = v;
                    bi = i;
                }
            }
            if (bi < 0) {
                NONE_RESOLVED.incrementAndGet();
                UNRESOLVED.computeIfAbsent("(answer) " + (link.getHostCard() == null ? "?" : link.getHostCard().getName())
                        + ": " + String.join("; ", why), k -> new AtomicLong()).incrementAndGet();
                return -1;
            }
            if (!Float.isNaN(atPolicy) && atPolicy >= best) {
                bi = policyPick;                           // a tie keeps the policy's own pick
            }
            ANSWER_SEARCHED.incrementAndGet();
            if (bi != policyPick) {
                ANSWER_CHANGED.incrementAndGet();
                if (LINES.incrementAndGet() <= 40) {
                    System.out.printf("ANSWERSEARCH game %d turn %d: %s -> %s (%+.3f) over the policy's %s (%s)%n",
                            agent.gameId(), g.getPhaseHandler().getTurn(),
                            link.getHostCard() == null ? "?" : link.getHostCard().getName(), options.get(bi).description,
                            best, policyPick >= 0 && policyPick < options.size() ? options.get(policyPick).description : "-",
                            Float.isNaN(atPolicy) ? "not resolved" : String.format("%+.3f", atPolicy));
                }
            }
            return bi;
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.pickSpellChoice", e);
            FAILED.incrementAndGet();
            return -1;
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    /**
     * {@link #pickSpellChoice} where every answer puts the same card of ours from the battlefield into our library, at
     * a position (Aetherspouts: top or bottom): on top it is our next draw, valued as that card in hand; anywhere else
     * our next draw is a random card, the mean of the judge's values over every card of our library in hand, each name
     * weighted by its copies (as nextDrawValue). Both boards lose the card from the battlefield. NOT_LIBRARY when the
     * answers are not that.
     */
    private static int placementPick(ExternalController ctl, NetAgent agent, Game g, SpellAbility link,
                                     List<SpellAbility> answers, List<ExternalDecisionOption> options, int policyPick) {
        final Player me = ctl.getPlayer();
        Card card = null;
        final int[] pos = new int[answers.size()];
        for (int i = 0; i < answers.size(); i++) {
            final SpellAbility a = answers.get(i);
            if (a.getApi() != forge.game.ability.ApiType.ChangeZone || !"Library".equals(a.getParam("Destination"))
                    || !a.hasParam("LibraryPosition") || !a.hasParam("Defined")
                    || "True".equalsIgnoreCase(a.getParamOrDefault("Shuffle", ""))) {
                return NOT_LIBRARY;
            }
            final List<Card> cs;
            try {
                cs = forge.game.ability.AbilityUtils.getDefinedCards(a.getHostCard(), a.getParam("Defined"), a);
            } catch (RuntimeException e) {
                Failures.fail("TargetSearch.placementPick.defined", e);
                return NOT_LIBRARY;
            }
            if (cs.size() != 1 || (card != null && cs.get(0) != card)) {
                return NOT_LIBRARY;
            }
            card = cs.get(0);
            try {
                pos[i] = Integer.parseInt(a.getParam("LibraryPosition").trim());
            } catch (NumberFormatException e) {
                return NOT_LIBRARY;
            }
        }
        if (card == null || me == null || !me.equals(card.getOwner()) || !card.isInZone(forge.game.zone.ZoneType.Battlefield)) {
            return NOT_LIBRARY;                            // their card: the judge does not see their hand
        }
        final java.util.Map<String, Card> rep = new java.util.LinkedHashMap<>();
        final java.util.Map<String, Integer> copies = new java.util.HashMap<>();
        for (Card c : me.getCardsIn(forge.game.zone.ZoneType.Library)) {
            rep.putIfAbsent(c.getName(), c);
            copies.merge(c.getName(), 1, Integer::sum);
        }
        // board 0: the card drawn next; boards 1..: out of play, each card of our library in hand
        final List<CombatOverlay> boards = new ArrayList<>();
        final CombatOverlay onTop = blankBoard();
        onTop.bounce(card);
        boards.add(onTop);
        final List<String> names = new ArrayList<>(rep.keySet());
        for (String n : names) {
            final CombatOverlay ov = blankBoard();
            ov.exiledFromPlay.add(card.getId());           // out of play, out of reach
            final List<Card> h = new ArrayList<>(me.getCardsIn(forge.game.zone.ZoneType.Hand));
            h.add(rep.get(n));
            ov.hand.put(me, h);
            boards.add(ov);
        }
        final float[] bv = agent.valuer().handValues(g, ctl.seatIndex(), boards, "spell");
        if (bv == null) {
            Failures.fail("TargetSearch.placementPick", "the judge valued none of the placement boards");
            return -1;
        }
        double sum = 0;
        int n = 0;
        for (int i = 0; i < names.size(); i++) {
            sum += bv[i + 1] * copies.get(names.get(i));
            n += copies.get(names.get(i));
        }
        final float elsewhere = n == 0 ? Float.NaN : (float) (sum / n);
        final float[] val = new float[answers.size()];
        for (int i = 0; i < answers.size(); i++) {
            val[i] = pos[i] == 0 ? bv[0] : elsewhere;
        }
        if (Float.isNaN(elsewhere)) {
            return -1;                                     // an empty library: nothing to compare against
        }
        int bi = 0;
        for (int i = 1; i < val.length; i++) {
            if (val[i] > val[bi]) {
                bi = i;
            }
        }
        if (TRACE) {
            for (int i = 0; i < val.length; i++) {
                System.out.printf("  [answersearch] %s puts %s at %d: %+.4f%n", link.getHostCard() == null ? "?"
                        : link.getHostCard().getName(), card.getName(), pos[i], val[i]);
            }
        }
        if (policyPick >= 0 && policyPick < val.length && val[policyPick] >= val[bi]) {
            bi = policyPick;
        }
        ANSWER_PLACED.incrementAndGet();
        if (bi != policyPick) {
            ANSWER_CHANGED.incrementAndGet();
            if (LINES.incrementAndGet() <= 40) {
                System.out.printf("ANSWERSEARCH game %d turn %d: %s puts %s at %d (%+.3f) over the policy's %s (%+.3f)%n",
                        agent.gameId(), g.getPhaseHandler().getTurn(),
                        link.getHostCard() == null ? "?" : link.getHostCard().getName(), card.getName(), pos[bi], val[bi],
                        policyPick >= 0 && policyPick < pos.length ? "position " + pos[policyPick] : "-",
                        policyPick >= 0 && policyPick < val.length ? val[policyPick] : Float.NaN);
            }
        }
        return bi;
    }

    /**
     * The answers, as their own text in Forge's order, to a generic choice of OURS that {@code sa}'s resolution asks: a
     * link of its chain (Liliana of the Dark Realms' -3), or a replacement of the permanent it casts as that permanent
     * enters (Primal Clay's mold). Empty when it asks none.
     */
    /** One answer of a generic choice: its SVar's text (what it does) and its own description. */
    record ChoiceAnswer(String script, String text) {
    }

    static final AtomicLong ANSWER_PRUNED = new AtomicLong();

    /**
     * *** AN ANSWER THAT ONLY HELPS THE OTHER SIDE IS NOT SEARCHED. *** A pump of the creature the effect targets (Liliana
     * of the Dark Realms' -3: +X/+X or -X/-X) that shrinks a creature of ours, or grows one of theirs: the other answer is
     * the one meant, and the search spends no copy on it. Read from the answer's own script, never a card name.
     */
    static boolean helpsTheOtherSide(String script, Card target, Player me) {
        if (target == null || me == null || !script.contains("Pump") || !script.contains("Defined$ Targeted")) {
            return false;
        }
        final java.util.regex.Matcher m = java.util.regex.Pattern.compile("Num(Att|Def)\\$\\s*([+-]?)\\s*(\\w+)")
                .matcher(script);
        boolean shrink = false;
        boolean grow = false;
        while (m.find()) {
            if ("0".equals(m.group(3))) {
                continue;
            }
            if ("-".equals(m.group(2))) {
                shrink = true;
            } else {
                grow = true;
            }
        }
        final boolean ours = me.equals(target.getController());
        return (shrink && !grow && ours) || (grow && !shrink && !ours);
    }

    /** The script of a live answer, as helpsTheOtherSide reads it. */
    private static String scriptOf(SpellAbility a) {
        return (a.getApi() == null ? "" : "DB$ " + a.getApi() + " ") + "| Defined$ " + a.getParamOrDefault("Defined", "")
                + " | NumAtt$ " + a.getParamOrDefault("NumAtt", "0") + " | NumDef$ " + a.getParamOrDefault("NumDef", "0");
    }

    /** The card the chain above {@code link} targets (the creature a generic choice's answers act on), or null. */
    private static Card targetAbove(SpellAbility link) {
        for (SpellAbility p = link; p != null; p = p.getParent()) {
            if (p.usesTargeting() && p.getTargets() != null && !p.getTargets().getTargetCards().isEmpty()) {
                return p.getTargets().getTargetCards().get(0);
            }
        }
        return null;
    }

    static List<ChoiceAnswer> ourAnswers(SpellAbility sa) {
        if (sa == null || sa.getHostCard() == null) {
            return List.of();
        }
        final Card host = sa.getHostCard();
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == forge.game.ability.ApiType.GenericChoice && x.hasParam("Choices")
                    && "You".equals(x.getParamOrDefault("Defined", "You"))) {
                return answerTexts(host, x.getParam("Choices"));
            }
        }
        if (sa.isSpell() && host.isPermanent()) {
            for (forge.game.replacement.ReplacementEffect re : host.getReplacementEffects()) {
                final String with = re.getParam("ReplaceWith");
                final String sv = with == null ? "" : host.getSVar(with);
                final java.util.regex.Matcher m = java.util.regex.Pattern.compile("Choices\\$\\s*([^|]+)").matcher(sv);
                if (sv.contains("GenericChoice") && sv.contains("Defined$ You") && m.find()) {
                    return answerTexts(host, m.group(1).trim());
                }
            }
        }
        return List.of();
    }

    private static List<ChoiceAnswer> answerTexts(Card host, String choices) {
        final List<ChoiceAnswer> out = new ArrayList<>();
        for (String nm : choices.split(",")) {
            final String sv = host.getSVar(nm.trim());
            final java.util.regex.Matcher m = java.util.regex.Pattern.compile("SpellDescription\\$\\s*([^|]+)").matcher(sv);
            out.add(new ChoiceAnswer(sv, m.find() ? m.group(1).trim() : nm.trim()));
        }
        return out;
    }

    /**
     * Does {@code sa} put a card into our library at a position we then know (Liliana Vess's tutor to the top, Reclaim,
     * an answer of its generic choice that does: Aetherspouts)? Then the boards compared with it are valued with our next
     * draw (nextDrawValue). A move that shuffles after it orders nothing.
     */
    static boolean ordersOurLibrary(SpellAbility sa) {
        if (sa == null) {
            return false;
        }
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == forge.game.ability.ApiType.ChangeZone && "Library".equals(x.getParam("Destination"))
                    && x.hasParam("LibraryPosition") && !"True".equalsIgnoreCase(x.getParamOrDefault("Shuffle", ""))) {
                return true;
            }
            if (x.getApi() == forge.game.ability.ApiType.GenericChoice && x.hasParam("Choices") && x.getHostCard() != null) {
                for (String nm : x.getParam("Choices").split(",")) {
                    final String sv = x.getHostCard().getSVar(nm.trim());
                    if (sv.contains("Destination$ Library") && sv.contains("LibraryPosition$") && !sv.contains("Shuffle$ True")) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /** The link of {@code sa}'s chain that searches our library for a card and puts it on top (Liliana Vess's -2), or
     *  null. */
    static SpellAbility tutorToTop(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == forge.game.ability.ApiType.ChangeZone && x.getParamOrDefault("Origin", "").contains("Library")
                    && "Library".equals(x.getParam("Destination")) && "0".equals(x.getParamOrDefault("LibraryPosition", ""))) {
                return x;
            }
        }
        return null;
    }

    static final AtomicLong DRAW_MEAN = new AtomicLong();
    static final AtomicLong DRAW_TOP = new AtomicLong();
    static final AtomicLong DRAW_BEST = new AtomicLong();

    /**
     * *** WHERE A CHOICE ORDERS OUR LIBRARY, OUR NEXT DRAW IS VALUED IN HAND. *** The judge sees our library as a set,
     * never its order, so a card put on top of it and the same card left anywhere else value alike, and a tutor to the top
     * looks no better than passing. So every board such a choice is compared on (NetAgent.probeValues) is valued with our
     * next draw in hand, on the resolved copy: after a tutor to the top ({@code tutor}), the best card it may find (the
     * max over those cards); a card put on top from elsewhere (the top card is not one our live library held), that card;
     * otherwise a random card: the mean of the judge's values over every card left in our library, each name weighted by
     * its copies. Never the mean CARD (one slot encoded as the average of the library): that input reads above every real
     * card the library holds, so passing beat any tutor. The cards shown in hand are made known on the copy for the
     * valuation (Determinization.DRAWS), or the copy masks a card from our library as the mean card. Null when the copy's
     * library is empty or the judge is absent: the board's own value stands.
     */
    static Float nextDrawValue(NetAgent agent, Game copy, Player copyMe, java.util.Set<Integer> liveLibIds,
                               SpellAbility tutor, GameCopier copier) {
        final List<Card> lib = new ArrayList<>(copyMe.getCardsIn(forge.game.zone.ZoneType.Library));
        if (lib.isEmpty()) {
            return null;
        }
        final Card top = lib.get(0);
        final AtomicLong kind;
        List<Card> shown;
        if (tutor != null) {
            shown = lib;
            if (tutor.hasParam("ChangeType")) {
                final Object host = tutor.getHostCard() == null ? null : copier.find(tutor.getHostCard());
                shown = new ArrayList<>(forge.game.card.CardLists.getValidCards(
                        new forge.game.card.CardCollection(lib), tutor.getParam("ChangeType").split(","), copyMe,
                        host instanceof Card hc ? hc : null, tutor));
            }
            kind = DRAW_BEST;
        } else if (!liveLibIds.contains(top.getId())) {
            shown = List.of(top);                          // put there by the effect: the card itself
            kind = DRAW_TOP;
        } else {
            shown = lib;
            kind = DRAW_MEAN;
        }
        // one board per name, weighted by its copies among the cards shown
        final java.util.Map<String, Card> rep = new java.util.LinkedHashMap<>();
        final java.util.Map<String, Integer> copies = new java.util.HashMap<>();
        for (Card c : shown) {
            rep.putIfAbsent(c.getName(), c);
            copies.merge(c.getName(), 1, Integer::sum);
        }
        if (rep.isEmpty()) {
            return null;
        }
        final int seat = copy.getRegisteredPlayers().indexOf(copyMe);
        final List<Card> hand = new ArrayList<>(copyMe.getCardsIn(forge.game.zone.ZoneType.Hand));
        final List<CombatOverlay> boards = new ArrayList<>();
        final List<String> names = new ArrayList<>(rep.keySet());
        for (String n : names) {
            final CombatOverlay ov = blankBoard();
            final List<Card> h = new ArrayList<>(hand);
            h.add(rep.get(n));
            ov.hand.put(copyMe, h);
            boards.add(ov);
        }
        final Determinization.DrawInfo di = Determinization.DRAWS.get(copy);
        final List<Integer> madeKnown = new ArrayList<>();
        if (di != null) {
            for (Card c : rep.values()) {
                if (di.knownIds().add(c.getId())) {
                    madeKnown.add(c.getId());
                }
            }
        }
        final float[] val;
        try {
            val = agent.valuer().handValues(copy, seat, boards, "spell");
        } finally {
            if (di != null) {
                di.knownIds().removeAll(madeKnown);
            }
        }
        if (val == null || val.length != names.size()) {
            return null;
        }
        double out;
        if (kind == DRAW_MEAN) {
            double sum = 0;
            int n = 0;
            for (int i = 0; i < names.size(); i++) {
                final int k = copies.get(names.get(i));
                sum += val[i] * k;
                n += k;
            }
            out = sum / n;
        } else {
            out = Double.NEGATIVE_INFINITY;
            for (float x : val) {
                out = Math.max(out, x);
            }
        }
        kind.incrementAndGet();
        if (TRACE) {
            final Integer[] ix = new Integer[val.length];
            for (int i = 0; i < ix.length; i++) {
                ix[i] = i;
            }
            java.util.Arrays.sort(ix, (a, b) -> Float.compare(val[b], val[a]));
            final StringBuilder r = new StringBuilder();
            for (int i : ix) {
                r.append(String.format(" %s%s %+.4f;", names.get(i), copies.get(names.get(i)) > 1
                        ? "x" + copies.get(names.get(i)) : "", val[i]));
            }
            System.out.printf("  [nextdraw] %s %+.4f over %d names:%s%n", kind == DRAW_BEST ? "best of tutor"
                    : kind == DRAW_TOP ? "known top" : "mean", out, names.size(), r);
        }
        return (float) out;
    }

    private static Float[] boxed(float[] v) {
        final Float[] o = new Float[v.length];
        for (int i = 0; i < v.length; i++) {
            o[i] = v[i];
        }
        return o;
    }

    static final AtomicLong TYPE_ASKED = new AtomicLong();
    static final AtomicLong TYPE_SEARCHED = new AtomicLong();
    static final AtomicLong TYPE_CHANGED = new AtomicLong();

    /**
     * *** A TYPE CHOSEN WHILE AN EFFECT RESOLVES IS CHOSEN BY RESOLVING IT. *** (Obelisk of Urd's or Adaptive Automaton's
     * creature type as it enters.) Each offered type is forced on a copy and the rest of the effect and the stack resolved
     * there (valueOf), the board valued by the judge, the best played, the policy's pick on a tie -- as a colour is
     * (pickColor). A type whose effect shows on no card yet (Door of Destinies' counters) ties, and the policy keeps it.
     */
    static int pickType(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options,
                        int policyPick) {
        final SpellAbility ctx = ctl.choiceContextNow();
        if (ctx == null || options.size() < 2) {
            return -1;
        }
        for (ExternalDecisionOption o : options) {
            if (o.isPass) {
                return -1;                                 // an optional choice: not a plain choice among types
            }
        }
        TYPE_ASKED.incrementAndGet();
        final SpellAbility link = ctx instanceof WrappedAbility w ? w.getWrappedAbility() : ctx;
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        final long seed = (long) g.getPhaseHandler().getTurn() * 1_000_003L + ctl.seatIndex() * 7_919L
                + (link.getHostCard() == null ? 0 : link.getHostCard().getId()) * 31L + 37L;
        try {
            CopyProbe.simulate();
            float best = Float.NEGATIVE_INFINITY;
            float atPolicy = Float.NaN;
            int bi = -1;
            final java.util.Set<String> why = new java.util.TreeSet<>();
            for (int i = 0; i < options.size(); i++) {
                final ExternalDecisionOption o = options.get(i);
                CopyProbe.seed(seed + (i + 1) * 104_729L);
                WHY.remove();
                final List<GameObject> aimed = new ArrayList<>();
                if (link.getTargets() != null) {
                    link.getTargets().forEach(aimed::add);
                }
                final Float v = valueOf(ctl, agent, g, ctx, link, aimed, null, (byte) 0, null, o.description, null, -1);
                COPIES.incrementAndGet();
                if (noting()) {
                    note(String.format("  [typesearch] %s -> %s: %s", link.getHostCard() == null ? "?"
                            : link.getHostCard().getName(), o.description,
                            v == null ? "could not resolve on the copy (" + WHY.get() + ")" : String.format("%+.4f", v)));
                }
                if (v == null) {
                    why.add(String.valueOf(WHY.get()));
                    continue;
                }
                if (i == policyPick) {
                    atPolicy = v;
                }
                if (v > best) {
                    best = v;
                    bi = i;
                }
            }
            if (bi < 0) {
                NONE_RESOLVED.incrementAndGet();
                UNRESOLVED.computeIfAbsent("(type) " + (link.getHostCard() == null ? "?" : link.getHostCard().getName())
                        + " " + (link.getApi() == null ? "?" : link.getApi()) + ": " + String.join("; ", why),
                        k -> new AtomicLong()).incrementAndGet();
                return -1;
            }
            if (!Float.isNaN(atPolicy) && atPolicy >= best) {
                bi = policyPick;                           // a tie keeps the policy's own pick
            }
            TYPE_SEARCHED.incrementAndGet();
            if (bi != policyPick) {
                TYPE_CHANGED.incrementAndGet();
            }
            if (LINES.incrementAndGet() <= 40) {
                System.out.printf("TYPESEARCH game %d turn %d: %s -> %s (%+.3f) over the policy's %s (%s)%n",
                        agent.gameId(), g.getPhaseHandler().getTurn(),
                        link.getHostCard() == null ? "?" : link.getHostCard().getName(), options.get(bi).description,
                        best, policyPick >= 0 && policyPick < options.size() ? options.get(policyPick).description : "-",
                        Float.isNaN(atPolicy) ? "not resolved" : String.format("%+.3f", atPolicy));
            }
            return bi;
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.pickType", e);
            FAILED.incrementAndGet();
            return -1;
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    static final AtomicLong PIN_SEARCHED = new AtomicLong();
    static final AtomicLong PIN_SINGLE = new AtomicLong();
    static final AtomicLong PIN_FAILED = new AtomicLong();
    static final AtomicLong PIN_PROXY = new AtomicLong();

    /**
     * *** A NAME THAT SHUTS OFF ACTIVATED ABILITIES NAMES THE CARD WHOSE LOSS HURTS THEM MOST. *** (Pithing Needle,
     * Phyrexian Revoker: a CantBeActivated static on the namer whose cards are the chosen name's.) The candidates are the
     * names of the cards on an opponent's battlefield with an activated ability the static would stop (its ValidSA, when
     * it has one: Needle spares mana abilities) and a name the choice allows. Each name's board is the live game with
     * every permanent of that name, theirs and ours, read as its CENSORED row (CensorRows: the card without the
     * abilities the static stops; the judge reads abilities only from a card's row) -- an overlay, no copy -- valued in
     * one judge batch, and the best named. Without censored rows for every candidate (no solver_censor.bin in the pilot, a card outside
     * the file, a ValidSA no row models) each name's cards leave play instead, a stand-in that also counts a creature's
     * body as lost (PIN_PROXY counts it). Null (Forge's AI names it) without a judge, for any other namer (Conundrum
     * Sphinx), or when no card of theirs qualifies.
     */
    static String pinName(ExternalController ctl, NetAgent agent, SpellAbility sa,
                          java.util.function.Predicate<forge.card.ICardFace> allowed) {
        if (agent == null || !agent.valuer().hasJudge() || sa == null || sa.getHostCard() == null) {
            return null;
        }
        forge.game.staticability.StaticAbility pin = null;
        for (forge.game.staticability.StaticAbility st : sa.getHostCard().getStaticAbilities()) {
            if (st.checkMode(forge.game.staticability.StaticAbilityMode.CantBeActivated)
                    && st.getParamOrDefault("ValidCard", "").contains("NamedCard")) {
                pin = st;
                break;
            }
        }
        final Player me = ctl.getPlayer();
        if (pin == null || me == null) {
            return null;
        }
        final Game g = me.getGame();
        final java.util.LinkedHashSet<String> names = new java.util.LinkedHashSet<>();
        for (Player opp : me.getOpponents()) {
            for (Card c : opp.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                if (c.isFaceDown() || names.contains(c.getName()) || !pinStops(pin, c)) {
                    continue;
                }
                final forge.card.ICardFace face = forge.StaticData.instance().getCommonCards().getFaceByName(c.getName());
                if (face != null && (allowed == null || allowed.test(face))) {
                    names.add(c.getName());
                }
            }
        }
        if (names.isEmpty()) {
            return null;
        }
        if (names.size() == 1) {
            PIN_SINGLE.incrementAndGet();
            return names.iterator().next();                // the one card of theirs it would stop
        }
        final List<String> order = new ArrayList<>(names);
        // each name's cards read as their censored rows when the judge has one for every candidate; else every name's
        // cards leave play instead (one stand-in for all, so the boards compare like with like)
        final CensorRows censor = CensorRows.ACTIVE;
        final String variant = CensorRows.variantOf(pin);
        boolean censoring = censor != null && variant != null;
        for (int i = 0; censoring && i < order.size(); i++) {
            censoring = censor.row(order.get(i), variant) != null;
        }
        final List<CombatOverlay> boards = new ArrayList<>();
        for (String n : order) {
            final CombatOverlay ov = blankBoard();
            for (Card c : g.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                if (!c.isFaceDown() && n.equals(c.getName())) {
                    if (censoring) {
                        ov.censored.put(c.getId(), censor.row(n, variant));
                    } else {
                        ov.exiledFromPlay.add(c.getId());
                        ov.exileExtra.computeIfAbsent(c.getOwner(), q -> new ArrayList<>()).add(c);
                    }
                }
            }
            boards.add(ov);
        }
        if (!censoring) {
            PIN_PROXY.incrementAndGet();
        }
        final float[] val = agent.valuer().handValues(g, ctl.seatIndex(), boards, "spell");
        if (val == null) {
            PIN_FAILED.incrementAndGet();
            Failures.fail("TargetSearch.pinName", "the judge valued none of the boards");
            return null;
        }
        int bi = 0;
        for (int i = 1; i < val.length; i++) {
            if (val[i] > val[bi]) {
                bi = i;
            }
        }
        PIN_SEARCHED.incrementAndGet();
        if (LINES.incrementAndGet() <= 40) {
            final StringBuilder sb = new StringBuilder();
            for (int i = 0; i < order.size(); i++) {
                sb.append(i == 0 ? "" : ", ").append(order.get(i)).append(String.format(" %+.3f", val[i]));
            }
            System.out.printf("NAMESEARCH game %d turn %d: %s names %s (%s; %s)%n", agent.gameId(),
                    g.getPhaseHandler().getTurn(), sa.getHostCard().getName(), order.get(bi), sb,
                    censoring ? "abilities censored, " + variant : "cards removed: no censored rows");
        }
        return order.get(bi);
    }

    /** Whether {@code pin} (a CantBeActivated static) would stop an activated ability of {@code c}. */
    private static boolean pinStops(forge.game.staticability.StaticAbility pin, Card c) {
        for (SpellAbility a : c.getSpellAbilities()) {
            if (a.isActivatedAbility() && (!pin.hasParam("ValidSA") || pin.matchesValidParam("ValidSA", a))) {
                return true;
            }
        }
        return false;
    }

    /**
     * *** A DISCARD WE CHOOSE FROM THEIR HAND IS VALUED FROM THEIR SEAT. *** (Pilfer, Duress: "you choose a card from
     * it".) From our seat their hand is an estimate, and the judge cannot tell which of their real cards they miss most;
     * from their seat every card of it is known. Set by {@link #pickChoice} while it values such a choice: {@link
     * #valueOf} then values each copy from that player's seat and negates it, so the best for us is the card whose loss
     * leaves them worst off. Null otherwise.
     */
    private static final ThreadLocal<Player> THEIR_SEAT = new ThreadLocal<>();
    static final AtomicLong CHOICE_THEIR_SEAT = new AtomicLong();

    /** The opponent whose hand every candidate of a discard choice is in, or null when the choice is anything else. */
    private static Player theirDiscard(ExternalController.CardChoice pc, Player me) {
        final SpellAbility link = pc.sa() instanceof WrappedAbility w ? w.getWrappedAbility() : pc.sa();
        if (link == null || link.getApi() != forge.game.ability.ApiType.Discard || pc.cands().isEmpty()) {
            return null;
        }
        Player owner = null;
        for (Card c : pc.cands()) {
            if (!c.isInZone(forge.game.zone.ZoneType.Hand) || me.equals(c.getOwner())
                    || (owner != null && !owner.equals(c.getOwner()))) {
                return null;
            }
            owner = c.getOwner();
        }
        return owner;
    }

    static final AtomicLong CHOICE_ASKED = new AtomicLong();
    static final AtomicLong CHOICE_SEARCHED = new AtomicLong();
    static final AtomicLong CHOICE_CHANGED = new AtomicLong();
    static final AtomicLong CHOICE_LEFT = new AtomicLong();
    /** Candidates a resolution choice is searched over on copies at most: past it, a library search is valued as overlays
     *  (libraryPick) and anything else is the policy's pick (counted in CHOICE_LEFT). */
    static final int CHOICE_MAX_CANDIDATES = 24;

    /**
     * *** A CHOICE OF CARDS IS CHOSEN BY RESOLVING IT. *** While an effect resolves and asks us which cards it takes
     * (Shadowborn Demon's upkeep sacrifice, an opponent's edict, Roaring Primadox's bounce, Clone's copy, Duress's card:
     * ExternalController.resolutionChoice), every option is played as this search plays a target: the rest of the
     * effect resolved on a copy (valueOf) with the cards chosen so far plus that one (and no more: "done" is the cards so
     * far), the board valued by the judge, the best played, the policy's pick on a tie. Left to the policy, counted: a
     * pick still below the minimum, too many candidates, a copy that cannot resolve it.
     */
    static int pickChoice(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options,
                          int policyPick) {
        final ExternalController.CardChoice pc = ctl.cardChoice;
        if (pc == null || pc.sa() == null || options.size() < 2) {
            return -1;
        }
        // *** A LIBRARY SEARCH IS VALUED AS OVERLAYS, NEVER ON COPIES. *** Its boards need no copy (the found card in
        // hand, or on the battlefield), so the length of the library does not matter -- and a SPELL's search (Rampant
        // Growth, Diabolic Tutor) cannot resolve on a copy at all: the copy does not carry the spell on the stack.
        final int lib = libraryPick(ctl, agent, g, options, policyPick, pc);
        if (lib != NOT_LIBRARY) {
            return lib;
        }

        if (pc.cands().size() > CHOICE_MAX_CANDIDATES) {
            CHOICE_LEFT.incrementAndGet();
            return -1;                                     // one copy each is too many
        }
        CHOICE_ASKED.incrementAndGet();
        final SpellAbility link = pc.sa() instanceof WrappedAbility w ? w.getWrappedAbility() : pc.sa();
        if (pc.chosen().size() + 1 < pc.min()) {
            CHOICE_LEFT.incrementAndGet();
            return -1;
        }
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        final long seed = (long) g.getPhaseHandler().getTurn() * 1_000_003L + ctl.seatIndex() * 7_919L
                + (link.getHostCard() == null ? 0 : link.getHostCard().getId()) * 31L + pc.chosen().size() + 17L;
        final Player them = theirDiscard(pc, ctl.getPlayer());
        if (them != null) {
            THEIR_SEAT.set(them);
            CHOICE_THEIR_SEAT.incrementAndGet();
        }
        try {
            CopyProbe.simulate();
            float best = Float.NEGATIVE_INFINITY;
            float atPolicy = Float.NaN;
            int bi = -1;
            final java.util.Set<String> why = new java.util.TreeSet<>();
            for (int i = 0; i < options.size(); i++) {
                final ExternalDecisionOption o = options.get(i);
                final List<Card> pick = new ArrayList<>(pc.chosen());
                if (!o.isPass) {
                    final int k = o.moveId - 1;
                    if (k < 0 || k >= pc.cands().size()) {
                        continue;
                    }
                    pick.add(pc.cands().get(k));
                }
                if (pick.size() < pc.min()) {
                    continue;
                }
                CopyProbe.seed(seed + (i + 1) * 104_729L);
                WHY.remove();
                final List<GameObject> aimed = new ArrayList<>();
                if (link.getTargets() != null) {
                    link.getTargets().forEach(aimed::add);     // the effect's own targets, as it resolves live
                }
                final Float v = valueOf(ctl, agent, g, pc.sa(), link, aimed, pick, (byte) 0);
                COPIES.incrementAndGet();
                if (noting()) {
                    note(String.format("  [choicesearch] %s -> %s: %s", link.getHostCard() == null ? "?"
                            : link.getHostCard().getName(), o.isPass ? "(done)" : o.description,
                            v == null ? "could not resolve on the copy (" + WHY.get() + ")" : String.format("%+.4f", v)));
                }
                if (v == null) {
                    why.add(String.valueOf(WHY.get()));
                    continue;
                }
                if (i == policyPick) {
                    atPolicy = v;
                }
                if (v > best) {
                    best = v;
                    bi = i;
                }
            }
            if (bi < 0) {
                NONE_RESOLVED.incrementAndGet();
                // which card's choice, and why none of its options resolved: the report's breakdown
                UNRESOLVED.computeIfAbsent("(choice) " + (link.getHostCard() == null ? "?" : link.getHostCard().getName())
                        + " " + (link.getApi() == null ? "?" : link.getApi()) + ": " + String.join("; ", why),
                        k -> new AtomicLong()).incrementAndGet();
                return -1;
            }
            if (!Float.isNaN(atPolicy) && atPolicy >= best) {
                bi = policyPick;                           // a tie keeps the policy's own pick
            }
            CHOICE_SEARCHED.incrementAndGet();
            if (bi != policyPick) {
                CHOICE_CHANGED.incrementAndGet();
                if (LINES.incrementAndGet() <= 40) {
                    System.out.printf("CHOICESEARCH game %d turn %d: %s -> %s (%+.3f) over the policy's %s (%s)%n",
                            agent.gameId(), g.getPhaseHandler().getTurn(),
                            link.getHostCard() == null ? "?" : link.getHostCard().getName(), options.get(bi).description,
                            best, policyPick >= 0 && policyPick < options.size() ? options.get(policyPick).description : "-",
                            Float.isNaN(atPolicy) ? "not resolved" : String.format("%+.3f", atPolicy));
                }
            }
            return bi;
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.pickChoice", e);
            FAILED.incrementAndGet();
            return -1;
        } finally {
            THEIR_SEAT.remove();
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    static final int NOT_LIBRARY = -2;
    static final AtomicLong LIB_SEARCHED = new AtomicLong();
    static final AtomicLong LIB_CHANGED = new AtomicLong();
    static final AtomicLong LIB_FAILED = new AtomicLong();

    /**
     * *** A LIBRARY SEARCH IS VALUED BY THE BOARD IT LEAVES, WITHOUT A COPY. *** A search chooses from a whole library, past
     * what one copy per card can afford, and a SPELL's search cannot resolve on a copy at all (the copy does not carry the
     * spell on the stack). A search changes nothing but where the found cards go, so each choice is a board laid as an
     * overlay over the live game -- where the earlier links of its chain have already resolved -- and the boards are valued
     * in one judge batch: one board per distinct card name (copies are one choice), "done" when the minimum is met, the
     * best played, a tie (or the same card) kept as the policy's. Where the found card goes (librarySpec):
     * <ul>
     * <li>our hand; the top of our library and an exile it returns from later (Hoarding Dragon) are valued as the hand
     *     too -- the judge does not see library order, and the card arrives later rather than never;</li>
     * <li>our battlefield, tapped when the effect says so, attached when it says so (Boonweaver Giant), a card of THEIR
     *     library included (Sphinx Ambassador puts it under our control);</li>
     * <li>exile from THEIR library (Shimian Specter, Haunting Echoes): the judge cannot see their library, so every
     *     choice would tie; exiling more of their cards only ever costs them, so the maximum is taken (dominance).</li>
     * </ul>
     * A chain that REVEALS cards and then splits them between zones (Cultivate: two basics, one to the battlefield tapped,
     * the other to hand) is planned whole at its first link -- which cards, and which goes where -- every split valued in
     * one batch, and its later links answered from the plan (LibraryPlan). NOT_LIBRARY for anything else: the caller
     * leaves it to the copy search or the policy as before.
     */
    static int libraryPick(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options,
                           int policyPick, ExternalController.CardChoice pc) {
        final SpellAbility link = pc.sa() instanceof WrappedAbility w ? w.getWrappedAbility() : pc.sa();
        final Player me = ctl.getPlayer();
        if (me == null || link == null) {
            return NOT_LIBRARY;
        }
        final java.util.function.IntFunction<String> nameOf = i -> {
            if (i < 0 || i >= options.size() || options.get(i).isPass) {
                return "";                                 // "done"
            }
            final int k = options.get(i).moveId - 1;
            return k >= 0 && k < pc.cands().size() ? pc.cands().get(k).getName() : null;
        };
        // a chain's later link, answered from its plan
        final int planned = planAnswer(ctl, g, link, options, nameOf, pc);
        if (planned != NOT_LIBRARY) {
            return planned;
        }
        if (revealsThenSplits(link)) {
            return planChain(ctl, agent, g, link, options, policyPick, nameOf, pc);
        }
        final Spec spec = librarySpec(link, pc, me);
        if (spec == null) {
            return NOT_LIBRARY;
        }
        if (spec.dest() == Dest.EXILE_THEIRS) {
            for (int i = 0; i < options.size(); i++) {
                if (!options.get(i).isPass) {
                    LIB_DOMINANT.incrementAndGet();
                    return i;                              // another of their cards exiled: never worse for us
                }
            }
            return NOT_LIBRARY;
        }
        final List<Integer> optIdx = new ArrayList<>();
        final List<CombatOverlay> boards = new ArrayList<>();
        final java.util.Set<String> seen = new java.util.HashSet<>();
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            final List<Card> pick = new ArrayList<>(pc.chosen());
            if (!o.isPass) {
                final int k = o.moveId - 1;
                if (k < 0 || k >= pc.cands().size() || !seen.add(pc.cands().get(k).getName())) {
                    continue;
                }
                pick.add(pc.cands().get(k));
            }
            if (pick.size() < pc.min()) {
                continue;
            }
            final CombatOverlay ov = blankBoard();
            for (Card c : pick) {
                place(ov, me, c, spec.dest(), spec.tapped(), spec.attachTo());
            }
            optIdx.add(i);
            boards.add(ov);
        }
        if (boards.size() < 2) {
            return NOT_LIBRARY;
        }
        final float[] val = agent.valuer().handValues(g, ctl.seatIndex(), boards, "spell");
        if (val == null) {
            LIB_FAILED.incrementAndGet();
            Failures.fail("TargetSearch.libraryPick", "the judge valued none of the library-search boards");
            return -1;
        }
        final List<String> labels = new ArrayList<>();
        for (int j : optIdx) {
            labels.add(nameOf.apply(j));
        }
        return choose(agent, g, link, options, policyPick, nameOf, optIdx, labels, val);
    }

    static final AtomicLong LIB_DOMINANT = new AtomicLong();
    static final AtomicLong LIB_PLANNED = new AtomicLong();
    static final AtomicLong LIB_PLAN_ANSWERED = new AtomicLong();

    /** Where a library search's found card goes, as libraryPick values it. */
    enum Dest { HAND, BATTLEFIELD, EXILE_THEIRS }

    /** A library search's destination, tapped, the card it is attached to (or null), as libraryPick lays it. */
    record Spec(Dest dest, boolean tapped, Card attachTo) {}

    /**
     * The spec of a library search libraryPick values, or null: a move of a card from a library (ChangeZone with Origin
     * Library), or a choice of a card in a library that a later move of the chain carries off (ChooseCard with ChoiceZone
     * Library -- Doubling Chant), every candidate in a library or graveyard, all ours or all theirs.
     */
    static Spec librarySpec(SpellAbility link, ExternalController.CardChoice pc, Player me) {
        SpellAbility move = link;
        if (link.getApi() == forge.game.ability.ApiType.ChangeZone) {
            if (!link.getParamOrDefault("Origin", "").contains("Library")) {
                return null;
            }
        } else if (link.getApi() == forge.game.ability.ApiType.ChooseCard
                && link.getParamOrDefault("ChoiceZone", "").contains("Library")) {
            move = followingMove(link);
            if (move == null) {
                return null;
            }
        } else {
            return null;
        }
        boolean ours = true;
        boolean theirs = true;
        for (Card c : pc.cands()) {
            if (!c.isInZone(forge.game.zone.ZoneType.Library) && !c.isInZone(forge.game.zone.ZoneType.Graveyard)) {
                return null;
            }
            if (me.equals(c.getOwner())) {
                theirs = false;
            } else {
                ours = false;
            }
        }
        final String dest = move.getParamOrDefault("Destination", "");
        final boolean tapped = "True".equalsIgnoreCase(move.getParamOrDefault("Tapped", ""));
        Card attach = null;
        if (move.hasParam("AttachedTo")) {
            try {
                final List<Card> at = forge.game.ability.AbilityUtils.getDefinedCards(move.getHostCard(),
                        move.getParam("AttachedTo"), move);
                attach = at.isEmpty() ? null : at.get(0);
            } catch (RuntimeException e) {
                Failures.fail("TargetSearch.librarySpec.attachedTo", e);
                return null;
            }
        }
        if (ours) {
            return switch (dest) {
                case "Hand" -> new Spec(Dest.HAND, false, null);
                case "Battlefield" -> new Spec(Dest.BATTLEFIELD, tapped, attach);
                // the top of the library is drawn next; an exile it returns from later (Hoarding Dragon) arrives later
                case "Library" -> move.hasParam("LibraryPosition") ? new Spec(Dest.HAND, false, null) : null;
                case "Exile" -> new Spec(Dest.HAND, false, null);
                default -> null;
            };
        }
        if (theirs) {
            return switch (dest) {
                case "Battlefield" -> new Spec(Dest.BATTLEFIELD, tapped, attach);
                case "Exile" -> new Spec(Dest.EXILE_THEIRS, false, null);
                default -> null;
            };
        }
        return null;
    }

    /** The move that carries off a card chosen by `link` (a ChangeZone of the imprinted, chosen or remembered card),
     *  after it in its chain or after any parent of it; null when none. */
    private static SpellAbility followingMove(SpellAbility link) {
        for (SpellAbility p = link; p != null; p = p.getParent()) {
            for (SpellAbility s = p.getSubAbility(); s != null; s = s.getSubAbility()) {
                final String d = s.getParamOrDefault("Defined", "");
                if (s.getApi() == forge.game.ability.ApiType.ChangeZone
                        && (d.contains("Imprinted") || d.contains("ChosenCard") || d.contains("Remembered"))) {
                    return s;
                }
            }
        }
        return null;
    }

    private static CombatOverlay blankBoard() {
        final CombatOverlay ov = new CombatOverlay();
        ov.postCombat = false;
        ov.phase = null;
        return ov;
    }

    /** `c` laid on `ov` where its search puts it. */
    private static void place(CombatOverlay ov, Player me, Card c, Dest dest, boolean tapped, Card attachTo) {
        if (c.isInZone(forge.game.zone.ZoneType.Graveyard)) {
            ov.graveGone.add(c.getId());
        }
        if (dest == Dest.HAND) {
            final List<Card> h = ov.hand.containsKey(me) ? new ArrayList<>(ov.hand.get(me))
                    : new ArrayList<>(me.getCardsIn(forge.game.zone.ZoneType.Hand));
            h.add(c);
            ov.hand.put(me, h);
        } else {
            ov.fieldAdds.computeIfAbsent(me, p -> new ArrayList<>()).add(c);
            if (tapped) {
                ov.tapped.put(c.getId(), Boolean.TRUE);
            }
            if (attachTo != null) {
                ov.attachTo.put(c.getId(), attachTo.getId());
            }
        }
    }

    /** The best board's option, a tie or the same card kept as the policy's; counted and traced. */
    private static int choose(NetAgent agent, Game g, SpellAbility link, List<ExternalDecisionOption> options,
                              int policyPick, java.util.function.IntFunction<String> nameOf, List<Integer> optIdx,
                              List<String> labels, float[] val) {
        final String policyName = nameOf.apply(policyPick);
        int bi = 0;
        float atPolicy = Float.NaN;
        for (int j = 0; j < optIdx.size(); j++) {
            if (val[j] > val[bi]) {
                bi = j;
            }
            if (policyName != null && policyName.equals(labels.get(j))) {
                atPolicy = val[j];
            }
        }
        int pickI = optIdx.get(bi);
        if (!Float.isNaN(atPolicy) && atPolicy >= val[bi]) {
            pickI = policyPick;                            // a tie, or the same card, keeps the policy's own pick
        }
        LIB_SEARCHED.incrementAndGet();
        if (pickI != policyPick) {
            LIB_CHANGED.incrementAndGet();
        }
        if (TRACE || (pickI != policyPick && LINES.incrementAndGet() <= 40)) {
            System.out.printf("LIBRARYSEARCH game %d turn %d: %s -> %s (%+.3f) over the policy's %s (%s), %d boards%n",
                    agent.gameId(), g.getPhaseHandler().getTurn(),
                    link.getHostCard() == null ? "?" : link.getHostCard().getName() + "#" + link.getHostCard().getId(),
                    labels.get(bi).isEmpty() ? "(done)" : labels.get(bi), val[bi],
                    policyPick >= 0 && policyPick < options.size() ? options.get(policyPick).description : "-",
                    Float.isNaN(atPolicy) ? "not valued" : String.format("%+.3f", atPolicy), optIdx.size());
            if (TRACE) {
                final Integer[] ord = new Integer[optIdx.size()];
                for (int j = 0; j < ord.length; j++) {
                    ord[j] = j;
                }
                java.util.Arrays.sort(ord, (x, y) -> Float.compare(val[y], val[x]));
                final StringBuilder sb = new StringBuilder("  [librarysearch] ranking:");
                for (int j : ord) {
                    sb.append(String.format(" %s %+.3f;", labels.get(j).isEmpty() ? "(done)" : labels.get(j), val[j]));
                }
                System.out.println(sb);
            }
        }
        return pickI;
    }

    // ---------------------------------------------------------------- a chain that reveals, then splits (Cultivate)

    /** A reveal-then-split chain's plan, for its host this turn: the cards to reveal (by name, in pick order) and, per
     *  later move (its position in the chain), the names it takes. */
    record LibraryPlan(int hostId, int turn, List<String> reveal, Map<Integer, List<String>> byLink) {}

    /** Plans larger than this many boards are left to the policy (counted as unvalued). */
    static final int PLAN_MAX_BOARDS = 400;

    /** Does `link` search a library, keep the found cards there revealed, and leave later moves of its chain to split
     *  them (ChangeType ...IsRemembered)? */
    static boolean revealsThenSplits(SpellAbility link) {
        if (link.getApi() != forge.game.ability.ApiType.ChangeZone || link.getParent() != null
                || !link.getParamOrDefault("Origin", "").contains("Library")
                || !"Library".equals(link.getParamOrDefault("Destination", ""))) {
            return false;
        }
        return !laterMoves(link).isEmpty();
    }

    /** The later moves of `head`'s chain that take from the revealed cards: {position in the chain, the move}. */
    private static List<Object[]> laterMoves(SpellAbility head) {
        final List<Object[]> out = new ArrayList<>();
        int pos = 0;
        for (SpellAbility s = head.getSubAbility(); s != null; s = s.getSubAbility()) {
            pos++;
            if (s.getApi() == forge.game.ability.ApiType.ChangeZone
                    && s.getParamOrDefault("ChangeType", "").contains("IsRemembered")) {
                out.add(new Object[]{pos, s});
            }
        }
        return out;
    }

    /** The chain's position of `link` under its head, or -1. */
    private static int positionOf(SpellAbility link) {
        final SpellAbility head = headOf(link);
        int pos = 0;
        for (SpellAbility s = head; s != null; s = s.getSubAbility(), pos++) {
            if (s == link) {
                return pos;
            }
        }
        return -1;
    }

    /**
     * At the chain's first link: every set of up to ChangeNum distinct-by-name cards, and every way the later moves can
     * take them (in order, each its ChangeNum, the last the rest), laid as boards -- a card to the battlefield (tapped
     * when that move says so) or to hand -- valued in one batch; the best is stored as the plan and its first card picked.
     */
    private static int planChain(ExternalController ctl, NetAgent agent, Game g, SpellAbility link,
                                 List<ExternalDecisionOption> options, int policyPick,
                                 java.util.function.IntFunction<String> nameOf, ExternalController.CardChoice pc) {
        final Player me = ctl.getPlayer();
        for (Card c : pc.cands()) {
            if (!me.equals(c.getOwner())) {
                return NOT_LIBRARY;
            }
        }
        final int hostId = link.getHostCard() == null ? -1 : link.getHostCard().getId();
        final int turn = g.getPhaseHandler().getTurn();
        // later picks of the first link follow the plan made at its first pick
        final LibraryPlan cur = ctl.libraryPlan;
        if (!pc.chosen().isEmpty() && cur != null && cur.hostId() == hostId && cur.turn() == turn) {
            return answerReveal(cur, options, nameOf, pc);
        }
        int n = 1;
        try {
            n = Integer.parseInt(link.getParamOrDefault("ChangeNum", "1"));
        } catch (NumberFormatException e) {
            return NOT_LIBRARY;                            // a variable count is not planned
        }
        final Map<String, List<Card>> byName = new java.util.LinkedHashMap<>();
        for (Card c : pc.cands()) {
            byName.computeIfAbsent(c.getName(), k -> new ArrayList<>()).add(c);
        }
        final List<Object[]> later = laterMoves(link);
        // every multiset of names of size 1..n the library can supply, every ordering of it
        final List<List<Card>> picks = new ArrayList<>();
        enumeratePicks(new ArrayList<>(byName.values()), 0, n, new ArrayList<>(), picks);
        final List<List<Card>> orders = new ArrayList<>();
        for (List<Card> p : picks) {
            permute(p, 0, orders);
        }
        if (orders.isEmpty() || orders.size() > PLAN_MAX_BOARDS) {
            LIB_FAILED.incrementAndGet();
            Failures.expected("TargetSearch.planChain.size", orders.size() + " boards for " + link.getHostCard());
            return NOT_LIBRARY;
        }
        final List<CombatOverlay> boards = new ArrayList<>();
        final List<Map<Integer, List<String>>> splits = new ArrayList<>();
        final List<String> labels = new ArrayList<>();
        for (List<Card> order : orders) {
            final CombatOverlay ov = blankBoard();
            final Map<Integer, List<String>> split = new java.util.LinkedHashMap<>();
            int at = 0;
            final StringBuilder lb = new StringBuilder();
            for (int m = 0; m < later.size() && at < order.size(); m++) {
                final SpellAbility mv = (SpellAbility) later.get(m)[1];
                int take;
                try {
                    take = m == later.size() - 1 ? order.size() - at
                            : Integer.parseInt(mv.getParamOrDefault("ChangeNum", String.valueOf(order.size() - at)));
                } catch (NumberFormatException e) {
                    take = order.size() - at;
                }
                final String d = mv.getParamOrDefault("Destination", "");
                final boolean tp = "True".equalsIgnoreCase(mv.getParamOrDefault("Tapped", ""));
                final List<String> got = new ArrayList<>();
                for (int t = 0; t < take && at < order.size(); t++, at++) {
                    final Card c = order.get(at);
                    place(ov, me, c, "Battlefield".equals(d) ? Dest.BATTLEFIELD : Dest.HAND, tp, null);
                    got.add(c.getName());
                }
                split.put((Integer) later.get(m)[0], got);
                lb.append(lb.length() == 0 ? "" : " | ").append(d).append(": ").append(String.join(", ", got));
            }
            boards.add(ov);
            splits.add(split);
            labels.add(lb.toString());
        }
        final float[] val = agent.valuer().handValues(g, ctl.seatIndex(), boards, "spell");
        if (val == null) {
            LIB_FAILED.incrementAndGet();
            Failures.fail("TargetSearch.planChain", "the judge valued none of the reveal-and-split boards");
            return -1;
        }
        int bi = 0;
        for (int j = 1; j < val.length && j < boards.size(); j++) {
            if (val[j] > val[bi]) {
                bi = j;
            }
        }
        final List<String> reveal = new ArrayList<>();
        orders.get(bi).forEach(c -> reveal.add(c.getName()));
        final LibraryPlan plan = new LibraryPlan(hostId, turn, reveal, splits.get(bi));
        ctl.libraryPlan = plan;
        LIB_PLANNED.incrementAndGet();
        if (TRACE || LINES.incrementAndGet() <= 40) {
            System.out.printf("LIBRARYPLAN game %d turn %d: %s -> %s (%+.3f), %d splits valued%n", agent.gameId(), turn,
                    link.getHostCard() == null ? "?" : link.getHostCard().getName() + "#" + hostId, labels.get(bi),
                    val[bi], boards.size());
        }
        return answerReveal(plan, options, nameOf, pc);
    }

    /** The first link's next pick from its plan: the next planned name not yet chosen, or "done". */
    private static int answerReveal(LibraryPlan plan, List<ExternalDecisionOption> options,
                                    java.util.function.IntFunction<String> nameOf, ExternalController.CardChoice pc) {
        final List<String> left = new ArrayList<>(plan.reveal());
        pc.chosen().forEach(c -> left.remove(c.getName()));
        return optionFor(left, options, nameOf);
    }

    /** A later move of a planned chain, answered by the plan's names for its position; NOT_LIBRARY without a plan. */
    private static int planAnswer(ExternalController ctl, Game g, SpellAbility link, List<ExternalDecisionOption> options,
                                  java.util.function.IntFunction<String> nameOf, ExternalController.CardChoice pc) {
        final LibraryPlan plan = ctl.libraryPlan;
        if (plan == null || link.getParent() == null || link.getHostCard() == null
                || plan.hostId() != link.getHostCard().getId() || plan.turn() != g.getPhaseHandler().getTurn()) {
            return NOT_LIBRARY;
        }
        final List<String> want = plan.byLink().get(positionOf(link));
        if (want == null) {
            return NOT_LIBRARY;
        }
        final List<String> left = new ArrayList<>(want);
        pc.chosen().forEach(c -> left.remove(c.getName()));
        LIB_PLAN_ANSWERED.incrementAndGet();
        return optionFor(left, options, nameOf);
    }

    /** The option of the first of `names` offered, else "done", else NOT_LIBRARY. */
    private static int optionFor(List<String> names, List<ExternalDecisionOption> options,
                                 java.util.function.IntFunction<String> nameOf) {
        for (String nm : names) {
            for (int i = 0; i < options.size(); i++) {
                if (nm.equals(nameOf.apply(i))) {
                    return i;
                }
            }
        }
        for (int i = 0; i < options.size(); i++) {
            if (options.get(i).isPass) {
                return i;
            }
        }
        return NOT_LIBRARY;
    }

    /** Every multiset of cards of size 1..n, at most one card per name group per slot used, as many as the group holds. */
    private static void enumeratePicks(List<List<Card>> groups, int from, int left, List<Card> cur, List<List<Card>> out) {
        if (!cur.isEmpty()) {
            out.add(new ArrayList<>(cur));
        }
        if (left == 0) {
            return;
        }
        for (int gi = from; gi < groups.size(); gi++) {
            final List<Card> grp = groups.get(gi);
            final long used = cur.stream().filter(grp::contains).count();
            if (used >= grp.size()) {
                continue;
            }
            cur.add(grp.get((int) used));
            enumeratePicks(groups, gi, left - 1, cur, out);
            cur.remove(cur.size() - 1);
        }
    }

    /** Every distinct ordering of `p` (by name), appended to `out`. */
    private static void permute(List<Card> p, int k, List<List<Card>> out) {
        if (k == p.size()) {
            out.add(new ArrayList<>(p));
            return;
        }
        final java.util.Set<String> used = new java.util.HashSet<>();
        for (int i = k; i < p.size(); i++) {
            if (!used.add(p.get(i).getName())) {
                continue;
            }
            java.util.Collections.swap(p, k, i);
            permute(p, k + 1, out);
            java.util.Collections.swap(p, k, i);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // *** AN EFFECT ON ONE OF ITS TARGETS AT RANDOM IS VALUED AS THE MEAN, LINK BY LINK. *** Capricious Efreet: "target
    // nonland permanent you control and up to two you don't control; destroy one of them at random". Its first link's
    // target cannot be valued alone (the later links are not chosen yet, and one copy is one draw of the random pick).
    // Exactly one target is chosen, so the outcomes do not overlap: a set of targets is worth the MEAN, over its cards,
    // of the board with the effect applied to that card alone. Each card's board is resolved once on a copy -- the
    // chain's own links after the random choice, with that card chosen -- and the targets are then picked by value, no
    // combination enumerated: each link's required targets its best cards, then the optional slots of every link in
    // descending value while each raises the mean (ours: the one we lose least; theirs: the ones we most want gone).
    // The plan answers each link's target decision (the policy's options, recorded as this search's picks, so a
    // replay's prefix re-applies them). It holds when the links before the random choice do nothing but target: an
    // effect there would apply to every target, which a card's own board does not show.
    // ------------------------------------------------------------------------------------------------------------

    /** The planned targets of one chain, per targeted link in order, for the host's chain this turn. */
    record ChainPlan(int hostId, int turn, List<List<GameEntity>> perLink) {}

    static final AtomicLong CHAIN_PLANNED = new AtomicLong();
    static final AtomicLong CHAIN_ANSWERED = new AtomicLong();

    /** The chain's first link (the head every link hangs from). */
    private static SpellAbility headOf(SpellAbility link) {
        SpellAbility top = link;
        while (top.getParent() != null) {
            top = top.getParent();
        }
        return top;
    }

    /** Is this chain targeting links that do nothing else, then "choose one of the targeted cards at random", then
     *  links that act on the chosen card? */
    static boolean randomChoiceChain(SpellAbility link) {
        boolean targeted = false;
        for (SpellAbility x = headOf(link); x != null; x = x.getSubAbility()) {
            if (x.getApi() == forge.game.ability.ApiType.ChooseCard && x.hasParam("AtRandom")
                    && "TargetedCard".equals(x.getParam("DefinedCards"))) {
                return targeted && x.getSubAbility() != null;
            }
            if (!x.usesTargeting() || x.getApi() != forge.game.ability.ApiType.Pump || x.hasParam("NumAtt")
                    || x.hasParam("NumDef") || x.hasParam("KW")) {
                return false;                              // an effect before the choice: applied to every target
            }
            targeted = true;
        }
        return false;
    }

    /** The option answering {@code link}'s next target from the chain's plan, or -1 when no plan covers it. */
    private static int chainAnswer(ExternalController ctl, SpellAbility link, List<ExternalDecisionOption> options,
                                   List<GameEntity> cands) {
        final ChainPlan plan = ctl.chainPlan;
        final Card host = link.getHostCard();
        if (plan == null || host == null || plan.hostId() != host.getId()
                || host.getGame().getPhaseHandler().getTurn() != plan.turn()) {
            return -1;
        }
        int at = 0;
        for (SpellAbility x = headOf(link); x != null && x != link; x = x.getSubAbility()) {
            at += x.usesTargeting() ? 1 : 0;
        }
        if (at >= plan.perLink().size()) {
            return -1;
        }
        final List<GameEntity> want = plan.perLink().get(at);
        for (GameEntity e : want) {
            if (link.getTargets() != null && link.getTargets().contains(e)) {
                continue;
            }
            for (int i = 0; i < options.size(); i++) {
                final int k = options.get(i).moveId - 1;
                if (!options.get(i).isPass && k >= 0 && k < cands.size() && cands.get(k) == e) {
                    CHAIN_ANSWERED.incrementAndGet();
                    return i;
                }
            }
            ctl.chainPlan = null;                          // a planned target no longer offered: the plan is off
            return -1;
        }
        for (int i = 0; i < options.size(); i++) {
            if (options.get(i).isPass) {
                CHAIN_ANSWERED.incrementAndGet();
                return i;                                  // this link's planned targets are all chosen: done
            }
        }
        return -1;
    }

    /** -1 with {@code why} recorded for the trace. */
    private static int fail0(String why) {
        WHY.set(why);
        return -1;
    }

    /** Every targeted link of {@code link}'s chain takes exactly one target (Cone of Flame's three, Hunt the Weak's two). */
    static boolean singleTargetChain(SpellAbility link) {
        boolean any = false;
        for (SpellAbility x = headOf(link); x != null; x = x.getSubAbility()) {
            if (!x.usesTargeting()) {
                continue;
            }
            if (x.getMinTargets() != 1 || x.getMaxTargets() != 1 || x.isDividedAsYouChoose()) {
                return false;
            }
            any = true;
        }
        return any;
    }

    /** Copies one chain's joint search may value: past it the search climbs one link at a time instead of enumerating. */
    static final int JOINT_BUDGET = 240;
    static final AtomicLong JOINT_PLANNED = new AtomicLong();
    static final AtomicLong JOINT_CLIMBED = new AtomicLong();
    static final AtomicLong JOINT_COPIES = new AtomicLong();

    /**
     * *** A CHAIN'S TARGETS ARE ONE DECISION. *** Cone of Flame's 1, 2 and 3 damage are aimed link by link, and a link
     * whose later links are still unaimed cannot be valued alone, so every one of them was the policy's. At the first
     * link not yet aimed (the first link's target comes with the cast option) this values whole assignments of it and
     * every link after it -- one target per link, distinct where the link says TargetUnique, the links before it as
     * aimed -- each cast on a copy with every link aimed, and plans the best for the later links (ChainPlan,
     * chainAnswer). Every
     * assignment while they fit {@link #JOINT_BUDGET}; past it, from the first assignment, each link in turn re-aimed at
     * its best target with the others held, until a pass changes nothing or the budget is spent. -1 when no assignment
     * could be valued: the chain stays the policy's.
     */
    private static int jointChainPick(ExternalController ctl, NetAgent agent, Game g, SpellAbility sa, SpellAbility link,
                                      List<ExternalDecisionOption> options, List<GameEntity> cands) {
        final int r = jointChainPick0(ctl, agent, g, sa, link, options, cands);
        if (r < 0 && TRACE) {
            System.out.println("  [jointsearch] " + (link.getHostCard() == null ? "?" : link.getHostCard().getName())
                    + " not planned at link '" + link.getParam("NumDmg") + "': " + WHY.get() + LogTag.where(g));
        }
        return r;
    }

    private static int jointChainPick0(ExternalController ctl, NetAgent agent, Game g, SpellAbility sa, SpellAbility link,
                                       List<ExternalDecisionOption> options, List<GameEntity> cands) {
        WHY.remove();
        final SpellAbility head = headOf(link);
        if (link.getTargets() != null && !link.getTargets().isEmpty()) {
            return fail0("this link already has a target");    // planned at this link's first target only
        }
        // the links before this one are aimed already (the first one's target comes with the cast option): they are
        // the plan's first entries, and a TargetUnique link here must differ from them too
        final List<List<GameEntity>> before = new ArrayList<>();
        for (SpellAbility x = head; x != null && x != link; x = x.getSubAbility()) {
            if (x.usesTargeting()) {
                final List<GameEntity> t = new ArrayList<>();
                if (x.getTargets() != null) {
                    x.getTargets().getTargetEntities().forEach(t::add);
                }
                if (t.size() != 1) {
                    return fail0("an earlier link holds " + t.size() + " targets");
                }
                before.add(t);
            }
        }
        final List<List<GameEntity>> linkCands = new ArrayList<>();
        final List<Boolean> unique = new ArrayList<>();
        boolean reached = false;
        for (SpellAbility x = head; x != null; x = x.getSubAbility()) {
            reached |= x == link;
            if (!reached || !x.usesTargeting()) {
                continue;
            }
            final int[] held = ctl.chainLinkTarget;
            if (x != link && held != null && head.getHostCard() != null && held[0] == head.getHostCard().getId()
                    && x == ExternalController.damageChainLink(head)) {
                // the cast option's target, held for this link (ExternalController.damageChainLink): fixed, not searched
                final GameEntity e = ctl.heldChainTarget();
                if (e == null) {
                    return fail0("the held target is gone");
                }
                linkCands.add(new ArrayList<>(List.of(e)));
                unique.add(x.hasParam("TargetUnique"));
                continue;
            }
            // a later link's candidates as its own decision will offer them: the same target rules the live loop applies
            // (ExternalController.targetRules), or the plan named a target that link is never offered and fell apart there
            linkCands.add(x == link ? new ArrayList<>(cands)
                    : new ArrayList<>(ExternalController.targetRules(ctl, x,
                            ctl.withoutHeldTarget(x, ExternalDecisionSupport.filterTargetCandidates(x, x.getTargetRestrictions())),
                            searches(ctl, x))));
            unique.add(x.hasParam("TargetUnique"));
        }
        final int links = linkCands.size();
        for (List<GameEntity> lc : linkCands) {
            if (lc.isEmpty()) {
                return fail0("a link has no candidate");
            }
        }
        long combos = 1;
        for (List<GameEntity> lc : linkCands) {
            combos = Math.min(Long.MAX_VALUE / 64, combos * lc.size());
        }
        final java.util.Map<List<Integer>, Float> seen = new java.util.HashMap<>();
        final int[] spent = {0};
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        List<Integer> best = null;
        float bestV = Float.NEGATIVE_INFINITY;
        try {
            CopyProbe.simulate();
            final java.util.function.Function<List<Integer>, Float> value = idx -> {
                if (seen.containsKey(idx)) {
                    return seen.get(idx);
                }
                // legal only with every TargetUnique link's target distinct from the links before it, aimed or not
                for (int l = 0; l < links; l++) {
                    if (unique.get(l)) {
                        for (List<GameEntity> b : before) {
                            if (b.get(0) == linkCands.get(l).get(idx.get(l))) {
                                seen.put(idx, null);
                                return null;
                            }
                        }
                        for (int m = 0; m < l; m++) {
                            if (linkCands.get(l).get(idx.get(l)) == linkCands.get(m).get(idx.get(m))) {
                                seen.put(idx, null);
                                return null;
                            }
                        }
                    }
                }
                final List<List<GameEntity>> later = new ArrayList<>();
                for (int l = 1; l < links; l++) {
                    later.add(List.of(linkCands.get(l).get(idx.get(l))));
                }
                CopyProbe.seed((long) g.getPhaseHandler().getTurn() * 1_000_003L + head.getHostCard().getId() * 31L
                        + idx.hashCode());
                WHY.remove();
                final Float v = valueOf(ctl, agent, g, sa, link, List.of(linkCands.get(0).get(idx.get(0))), null,
                        (byte) 0, later);
                spent[0]++;
                COPIES.incrementAndGet();
                JOINT_COPIES.incrementAndGet();
                if (TRACE) {
                    final StringBuilder d = new StringBuilder();
                    for (int l = 0; l < links; l++) {
                        d.append(l == 0 ? "" : ", ").append(linkCands.get(l).get(idx.get(l)));
                    }
                    System.out.printf("  [jointsearch] %s -> %s: %s%n", head.getHostCard().getName(), d,
                            v == null ? "could not resolve on the copy (" + WHY.get() + ")" : String.format("%+.4f", v));
                }
                seen.put(idx, v);
                return v;
            };
            if (combos <= JOINT_BUDGET) {
                final int[] at = new int[links];
                while (true) {
                    final List<Integer> idx = new ArrayList<>();
                    for (int a : at) {
                        idx.add(a);
                    }
                    final Float v = value.apply(idx);
                    if (v != null && v > bestV) {
                        bestV = v;
                        best = idx;
                    }
                    int l = links - 1;
                    while (l >= 0 && ++at[l] >= linkCands.get(l).size()) {
                        at[l--] = 0;
                    }
                    if (l < 0) {
                        break;
                    }
                }
            } else {
                JOINT_CLIMBED.incrementAndGet();
                // the first legal assignment: link by link, the first target not taken by a link it must differ from
                final List<Integer> cur = new ArrayList<>();
                for (int l = 0; l < links; l++) {
                    int pickAt = -1;
                    for (int k = 0; k < linkCands.get(l).size() && pickAt < 0; k++) {
                        boolean clash = false;
                        for (int m = 0; m < l && unique.get(l); m++) {
                            clash |= linkCands.get(l).get(k) == linkCands.get(m).get(cur.get(m));
                        }
                        for (List<GameEntity> b : before) {
                            clash |= unique.get(l) && b.get(0) == linkCands.get(l).get(k);
                        }
                        if (!clash) {
                            pickAt = k;
                        }
                    }
                    if (pickAt < 0) {
                        return -1;
                    }
                    cur.add(pickAt);
                }
                Float cv = value.apply(cur);
                bestV = cv == null ? Float.NEGATIVE_INFINITY : cv;
                best = cv == null ? null : new ArrayList<>(cur);
                boolean moved = true;
                while (moved && spent[0] < JOINT_BUDGET) {
                    moved = false;
                    for (int l = 0; l < links && spent[0] < JOINT_BUDGET; l++) {
                        for (int k = 0; k < linkCands.get(l).size() && spent[0] < JOINT_BUDGET; k++) {
                            final List<Integer> nx = new ArrayList<>(best == null ? cur : best);
                            if (nx.get(l) == k) {
                                continue;
                            }
                            nx.set(l, k);
                            final Float v = value.apply(nx);
                            if (v != null && v > bestV) {
                                bestV = v;
                                best = nx;
                                moved = true;
                            }
                        }
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.jointChainPick", e);
            FAILED.incrementAndGet();
            return -1;
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
        if (best == null) {
            return fail0("no assignment could be valued (" + WHY.get() + ")");
        }
        final List<List<GameEntity>> plan = new ArrayList<>(before);
        for (int l = 0; l < links; l++) {
            plan.add(List.of(linkCands.get(l).get(best.get(l))));
        }
        ctl.chainPlan = new ChainPlan(head.getHostCard().getId(), g.getPhaseHandler().getTurn(), plan);
        JOINT_PLANNED.incrementAndGet();
        if (LINES.incrementAndGet() <= 40) {
            System.out.printf("JOINTSEARCH game %d turn %d: %s targets %s (%+.3f, %d of %d assignments valued)%n",
                    agent.gameId(), g.getPhaseHandler().getTurn(), head.getHostCard().getName(), plan, bestV, spent[0],
                    combos);
        }
        return chainAnswer(ctl, link, options, cands);
    }

    /** At the chain's first link: plan every link's targets and answer this one; -1 to leave it to the policy. */
    private static int randomChoicePick(ExternalController ctl, NetAgent agent, Game g, SpellAbility sa,
                                         SpellAbility link, List<ExternalDecisionOption> options, List<GameEntity> cands) {
        final SpellAbility head = headOf(link);
        if (head != link || link.getTargets() != null && !link.getTargets().isEmpty()) {
            return -1;                                     // planned at the first link's first target only
        }
        // each targeted link's candidates and bounds
        final List<List<GameEntity>> linkCands = new ArrayList<>();
        final List<int[]> bounds = new ArrayList<>();
        for (SpellAbility x = head; x != null; x = x.getSubAbility()) {
            if (!x.usesTargeting()) {
                continue;
            }
            final List<GameEntity> lc = x == link ? new ArrayList<>(cands)
                    : new ArrayList<>(ExternalDecisionSupport.filterTargetCandidates(x, x.getTargetRestrictions()));
            linkCands.add(lc);
            bounds.add(new int[]{Math.max(0, x.getMinTargets()), Math.min(x.getMaxTargets(), lc.size())});
        }
        // every candidate's board, the chain's links after the random choice applied to it alone, once
        final java.util.Map<GameEntity, Float> v = new java.util.IdentityHashMap<>();
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        try {
            CopyProbe.simulate();
            int n = 0;
            for (List<GameEntity> lc : linkCands) {
                for (GameEntity e : lc) {
                    if (v.containsKey(e) || !(e instanceof Card c)) {
                        continue;
                    }
                    CopyProbe.seed((long) g.getPhaseHandler().getTurn() * 1_000_003L + c.getId() * 31L + (n++));
                    WHY.remove();
                    final Float x = chosenValue(ctl, agent, g, sa, head, c);
                    COPIES.incrementAndGet();
                    if (noting()) {
                        note(String.format("  [chainsearch] %s chooses %s: %s", head.getHostCard().getName(), c.getName(),
                                x == null ? "could not resolve (" + WHY.get() + ")" : String.format("%+.4f", x)));
                    }
                    if (x == null) {
                        return -1;                         // a board it cannot value: the chain is the policy's
                    }
                    v.put(e, x);
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("TargetSearch.randomChoicePick", e);
            FAILED.incrementAndGet();
            return -1;
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
        // by value, no combination: each link's required targets its best cards, then every link's optional slots in
        // descending value while each raises the mean (a card is targeted once)
        final java.util.Set<GameEntity> used = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        final java.util.Map<GameEntity, Integer> linkOf = new java.util.IdentityHashMap<>();
        final List<List<GameEntity>> best = new ArrayList<>();
        final List<GameEntity> optional = new ArrayList<>();
        float sum = 0f;
        for (int l = 0; l < linkCands.size(); l++) {
            final List<GameEntity> byV = new ArrayList<>(linkCands.get(l));
            byV.sort((a, b) -> Float.compare(v.get(b), v.get(a)));
            final List<GameEntity> take = new ArrayList<>();
            for (GameEntity e : byV) {
                if (used.contains(e)) {
                    continue;
                }
                if (take.size() < bounds.get(l)[0]) {
                    take.add(e);
                    used.add(e);
                    sum += v.get(e);
                } else if (!linkOf.containsKey(e)) {
                    optional.add(e);
                    linkOf.put(e, l);
                }
            }
            if (take.size() < bounds.get(l)[0]) {
                return -1;                                 // a link's minimum cannot be met
            }
            best.add(take);
        }
        optional.sort((a, b) -> Float.compare(v.get(b), v.get(a)));
        int n = used.size();
        for (GameEntity e : optional) {
            final int l = linkOf.get(e);
            if (used.contains(e) || best.get(l).size() >= bounds.get(l)[1]) {
                continue;
            }
            if (n > 0 && v.get(e) <= sum / n) {
                break;                                     // it would not raise the mean, nor would any after it
            }
            best.get(l).add(e);
            used.add(e);
            sum += v.get(e);
            n++;
        }
        if (n == 0 || best.get(0).isEmpty()) {
            return -1;
        }
        final float[] bestV = {sum / n};
        ctl.chainPlan = new ChainPlan(head.getHostCard().getId(), g.getPhaseHandler().getTurn(), best);
        CHAIN_PLANNED.incrementAndGet();
        if (LINES.incrementAndGet() <= 40) {
            System.out.printf("CHAINSEARCH game %d turn %d: %s targets %s (mean %+.3f)%n", agent.gameId(),
                    g.getPhaseHandler().getTurn(), head.getHostCard().getName(), best, bestV[0]);
        }
        return chainAnswer(ctl, link, options, cands);
    }

    /** The board after the chain's links past its random choice act on {@code c} as the chosen card, resolved on a
     *  copy, valued by the judge; null if it fails. */
    private static Float chosenValue(ExternalController ctl, NetAgent agent, Game live, SpellAbility sa,
                                     SpellAbility head, Card c) {
        try {
            final Player me = ctl.getPlayer();
            final CopyProbe.Copy probe = CopyProbe.copy(live, me);
            final GameCopier copier = probe.copier;
            final Game copy = probe.game;
            if (copy == null || probe.me == null) {
                return fail("copy not made");
            }
            final boolean trigger = sa.isTrigger() || head.isTrigger();
            final SpellAbility copyHead = trigger ? triggerOnCopy(copier, live, copy, sa, head) : XExpand.findSa(copier, head);
            if (copyHead == null) {
                return fail("chain not on the copy");
            }
            SpellAbility choose = copyHead;
            while (choose != null && choose.getApi() != forge.game.ability.ApiType.ChooseCard) {
                choose = choose.getSubAbility();
            }
            final GameObject cc = copier.find(c);
            if (choose == null || choose.getSubAbility() == null || !(cc instanceof Card ccard)) {
                return fail("the choice's effect or the card not on the copy");
            }
            final SpellAbility after = choose.getSubAbility();
            copyHead.setActivatingPlayer(probe.me);
            after.setActivatingPlayer(probe.me);
            CopyProbe.hide(ctl, agent, live, me, probe);
            after.getHostCard().setChosenCards(new forge.game.card.CardCollection(ccard));
            copy.copyLastState();
            RolloutController.runAsOurs(copy, true, () -> {
                forge.game.ability.AbilityUtils.resolve(after);
                RolloutController.resolveAll(copy);
            });
            return agent.valuer().valueOfGame(ctl, copy, probe.me);
        } catch (Exception e) {
            Failures.fail("TargetSearch.chosenValue", e);
            WHY.set("threw " + e.getClass().getSimpleName());
            return null;
        }
    }

    /**
     * Will {@link #pick} search the next target of {@code sa} rather than leave it to the policy? A seat with a judge, a
     * target (not an effect's card choice), no targeted link after this one, and the minimum reachable with one more:
     * the decisions a search makes, so the target rules can let a held creature of ours through
     * ({@link ExternalController#heldByOpponent}).
     */
    static boolean searches(ExternalController ctl, SpellAbility sa) {
        final NetAgent agent = ctl.solverAgent();
        if (agent == null || !agent.valuer().hasJudge() || ctl.cardChoice != null) {
            return false;
        }
        final SpellAbility root = sa instanceof WrappedAbility w ? w.getWrappedAbility() : sa;
        return !laterTargets(root) && sa.getTargets().size() + 1 >= sa.getMinTargets();
    }

    /** Does a link after {@code root} still need its own targets? Those are chosen after this one, so not yet. */
    private static boolean laterTargets(SpellAbility root) {
        for (SpellAbility x = root.getSubAbility(); x != null; x = x.getSubAbility()) {
            if (x.usesTargeting()) {
                return true;
            }
        }
        return false;
    }

    /**
     * The board after the ability resolves with {@code targets}, valued for us; null if it could not be resolved on the
     * copy (a candidate that cannot be priced is not offered, as in XExpand).
     */
    /**
     * {@code choice}, when given: the effect is resolving, not being aimed -- the cards of ours it takes (mapped onto the
     * copy and answered by the copy's controller, RolloutController.FORCED_CARDS), and a spell's effect is resolved
     * where it stands rather than cast again.
     */
    private static Float valueOf(ExternalController ctl, NetAgent agent, Game live, SpellAbility sa, SpellAbility root,
                                 List<GameObject> targets, List<Card> choice, byte colour) {
        return valueOf(ctl, agent, live, sa, root, targets, choice, colour, null);
    }

    /** {@link #valueOf}, the targeted links after {@code root} aimed at {@code later} (one list per such link, in chain
     *  order; null: none): a chain's whole assignment cast at once ({@link #jointChainPick}). */
    private static Float valueOf(ExternalController ctl, NetAgent agent, Game live, SpellAbility sa, SpellAbility root,
                                 List<GameObject> targets, List<Card> choice, byte colour, List<List<GameEntity>> later) {
        return valueOf(ctl, agent, live, sa, root, targets, choice, colour, later, null);
    }

    /**
     * An opponent's answer to a cast or activation of ours, played on the copy once ours is on the copy's stack and
     * before it resolves, so it resolves first: what they would do in response ({@link #pwPick}). Returns false when
     * the answer cannot be played on this copy (not a failure: that answer is simply not available there).
     */
    interface Answer {
        boolean play(GameCopier copier, Game copy);
    }

    /** The reason a copy gives when its {@link Answer} could not be played: that answer is not offered. */
    private static final String ANSWER_UNAVAILABLE = "their answer not available on the copy";

    /** {@link #valueOf}; {@code answer}, when given, is played between our cast and its resolution. */
    private static Float valueOf(ExternalController ctl, NetAgent agent, Game live, SpellAbility sa, SpellAbility root,
                                 List<GameObject> targets, List<Card> choice, byte colour, List<List<GameEntity>> later,
                                 Answer answer) {
        return valueOf(ctl, agent, live, sa, root, targets, choice, colour, later, null, answer, -1);
    }

    /** {@link #valueOf}; {@code type}, when given: a creature type chosen at resolution, forced on the copy as a colour is
     *  (RolloutController.FORCED_TYPE); {@code spellAnswer} >= 0: the effect is resolving and asks us a generic choice,
     *  given that answer (by its index among the choice's answers) on the copy (RolloutController.FORCED_SPELL_CHOICE). */
    private static Float valueOf(ExternalController ctl, NetAgent agent, Game live, SpellAbility sa, SpellAbility root,
                                 List<GameObject> targets, List<Card> choice, byte colour, List<List<GameEntity>> later,
                                 String type, Answer answer, int spellAnswer) {
        // a resolution choice: of cards (choice, possibly none chosen), of a colour, of a type, or of a generic choice's
        // answer
        final boolean resolving = choice != null || colour != 0 || type != null || spellAnswer >= 0;
        try {
            final Player me = ctl.getPlayer();
            final CopyProbe.Copy probe = CopyProbe.copy(live, me);
            final GameCopier copier = probe.copier;
            final Game copy = probe.game;
            final Player copyMe = probe.me;
            if (copy == null || copyMe == null) {
                return fail("copy not made");
            }
            // the chain's first link is what is cast or resolved; the link being aimed is one of its links
            SpellAbility top = root;
            while (top.getParent() != null) {
                top = top.getParent();
            }
            final boolean trigger = sa.isTrigger() || top.isTrigger();
            if (!resolving && live.getStack().getInstanceMatchingSpellAbilityID(top) != null) {
                return retargetValue(ctl, agent, live, root, top, targets);
            }
            // *** A RESOLUTION CHOICE RESOLVES THE REST OF ITS ITEM, AS LIVE. *** The item asking is the live stack's top
            // (Forge keeps it there until it finishes) and is part way through: the links before the asking one have
            // resolved live, so the copy's board already shows them. So the copy gets the stack BELOW that item, resolves
            // the item from the asking link -- the choice forced, then every link after it -- finishes it (an instant or
            // sorcery to the graveyard; a permanent spell's resolution has moved it already) and lets the rest of the
            // stack resolve. A choice asked from outside the item's chain (a replacement as a permanent enters: Clone's
            // copy) resolves the item from its first link, so the copy asks the same choice and the forced card answers;
            // the asking ability itself is then never looked for on the copy.
            final SpellAbility liveTop = !resolving || live.getStack().isEmpty() ? null : live.getStack().peekAbility();
            final boolean outside = liveTop != null && !sameItem(liveTop, top);
            SpellAbility copyTop = null;
            SpellAbility copySa = null;
            if (!outside) {
                // a cast spell or an activated ability on the stack may be a copy of its host's ability: found on the
                // copy by the original's place among the host's abilities, as StackCopy finds it
                final SpellAbility topOrig = !trigger && top.getOriginalAbility() != null ? top.getOriginalAbility() : top;
                copyTop = trigger ? triggerOnCopy(copier, live, copy, sa, top) : XExpand.findSa(copier, topOrig);
                if (copyTop != null && !trigger && top.hasParam("WithoutManaCost") && !copyTop.hasParam("WithoutManaCost")) {
                    // cast as it is cast live: free (Mindclaw Shaman), or the copy pays a cost the live cast never did
                    copyTop = copyTop.copyWithNoManaCost(copyMe);
                }
                if (copyTop != null && !chainLiveModes(top, root, copyTop)) {
                    return fail(WHY.get());
                }
                copySa = copyTop == null ? null : linkOnCopy(copier, live, copy, top, copyTop, root);
                if (copySa == null && TRACE) {
                    // what the lookup saw: the item, its original, the copy's host and that host's abilities by text
                    final Object ch = top.getHostCard() == null ? null : copier.find(top.getHostCard());
                    final StringBuilder abs = new StringBuilder();
                    if (ch instanceof Card cc) {
                        for (SpellAbility x : cc.getAllSpellAbilities()) {
                            abs.append(" {").append(x.isSpell() ? "spell " : "").append(x.getApi()).append(": ")
                                    .append(x.getDescription()).append('}');
                        }
                    }
                    System.out.println("  [targetsearch] not on the copy: " + top.getHostCard() + " spell=" + top.isSpell()
                            + " api=" + top.getApi() + " '" + top.getDescription() + "' original="
                            + (top.getOriginalAbility() == null ? "none" : top.getOriginalAbility().getDescription())
                            + " found=" + (copyTop != null) + " copy host " + ch + " abilities" + abs + LogTag.where(live));
                }
                if (copySa == null) {
                    return fail(trigger ? "trigger not on the copy: " + WHY.get() : "ability not on the copy (host in "
                            + (root.getHostCard() == null ? "?" : root.getHostCard().getZone()) + ")");
                }
            }
            CopyProbe.hide(ctl, agent, live, me, probe);
            if (!outside) {
                copyTop.setActivatingPlayer(trigger && top.getActivatingPlayer() != null
                        ? (Player) copier.find(top.getActivatingPlayer()) : copyMe);
                if (top.getXManaCostPaid() != null) {
                    copyTop.setXManaCostPaid(top.getXManaCostPaid());
                }
                ExternalController.resetAllTargets(copySa);
                for (GameObject t : targets) {
                    final GameObject ct = copier.find(t);
                    if (ct == null) {
                        return fail("target not on the copy: " + t);   // not priced
                    }
                    copySa.getTargets().add(ct);
                }
                // a divided ability resolves only with every target's amount: the live link's where it has one, all of
                // it for a lone target; a split among several the live link has not made is DivisionSolver's choice
                if (copySa.isDividedAsYouChoose()) {
                    final Integer total = copySa.getDividedValue();
                    for (GameObject t : targets) {
                        final Integer v = sa.getDividedValue(t);
                        if (v != null) {
                            copySa.addDividedAllocation(copier.find(t), v);
                        } else if (targets.size() == 1 && total != null && total > 0) {
                            copySa.addDividedAllocation(copier.find(t), total);
                        } else {
                            return fail("divided among several targets: the split is DivisionSolver's");
                        }
                    }
                }
                if (later != null) {
                    int at = 0;
                    for (SpellAbility l = root.getSubAbility(), c = copySa.getSubAbility(); l != null;
                         l = l.getSubAbility(), c = c == null ? null : c.getSubAbility()) {
                        if (!l.usesTargeting()) {
                            continue;
                        }
                        if (c == null || at >= later.size()) {
                            return fail("a later link not on the copy");
                        }
                        ExternalController.resetAllTargets(c);
                        for (GameEntity t : later.get(at++)) {
                            final GameObject ct = copier.find(t);
                            if (ct == null) {
                                return fail("a later link's target not on the copy: " + t);
                            }
                            c.getTargets().add(ct);
                        }
                    }
                }
            }
            java.util.Set<Integer> forced = null;
            if (choice != null) {
                forced = new java.util.HashSet<>();
                for (Card c : choice) {
                    final GameObject cc = copier.find(c);
                    if (!(cc instanceof Card ccard)) {
                        return fail("chosen card not on the copy: " + c);
                    }
                    forced.add(ccard.getId());
                }
            }
            if (resolving && !outside && !trigger && top.getActivatingPlayer() != null) {
                copyTop.setActivatingPlayer((Player) copier.find(top.getActivatingPlayer()));   // their edict stays theirs
            }
            SpellAbility resolveNow = copyTop;
            Card finishLive = null;
            if (outside) {
                if (liveTop instanceof WrappedAbility || liveTop.isTrigger()) {
                    return fail("asked during a trigger's resolution, outside its chain");
                }
                final SpellAbility lo = liveTop.getOriginalAbility() != null ? liveTop.getOriginalAbility() : liveTop;
                resolveNow = XExpand.findSa(copier, lo);
                if (resolveNow == null) {
                    return fail("the resolving item not on the copy");
                }
                final Object who = copier.find(liveTop.getActivatingPlayer());
                if (!(who instanceof Player)) {
                    return fail("the resolving item's player not on the copy");
                }
                resolveNow.setActivatingPlayer((Player) who);
                if (!copyChainTargets(liveTop, resolveNow, copier)) {
                    return fail("the resolving item's targets not on the copy");
                }
                if (liveTop.getXManaCostPaid() != null) {
                    resolveNow.setXManaCostPaid(liveTop.getXManaCostPaid());
                }
                finishLive = liveTop.getHostCard();
            } else if (resolving) {
                resolveNow = copySa;                       // from the asking link: the links before it resolved live
                finishLive = top.getHostCard();
            }
            if (liveTop != null && !StackCopy.copy(live, copier, copy, true)) {
                return fail("the stack below the resolving item could not be copied");
            }
            final SpellAbility resolveF = resolveNow;
            final SpellAbility copyTopF = copyTop;
            final Object finishCopy = finishLive == null ? null : copier.find(finishLive);
            copy.copyLastState();
            final boolean[] done = {false};
            final boolean[] unasked = {false};
            final boolean[] unanswered = {false};
            final java.util.Set<Integer> forcedF = forced;
            final Object answerHost = spellAnswer >= 0 && sa.getHostCard() != null ? copier.find(sa.getHostCard()) : null;
            if (spellAnswer >= 0 && !(answerHost instanceof Card)) {
                return fail("the asking card not on the copy");
            }
            RolloutController.runAsOurs(copy, true, () -> {
                if (forcedF != null) {
                    RolloutController.FORCED_CARDS.set(forcedF);
                }
                if (colour != 0) {
                    RolloutController.FORCED_COLOR.set(colour);
                }
                if (type != null) {
                    RolloutController.FORCED_TYPE.set(type);
                }
                if (answerHost instanceof Card ah) {
                    RolloutController.FORCED_SPELL_CHOICE.set(new int[]{ah.getId(), spellAnswer});
                }
                try {
                    if (resolving) {
                        forge.game.ability.AbilityUtils.resolve(resolveF);   // resolving now: resolved, not cast again
                        // the forced pick is consumed by the choice it answers; still staged, the copy never asked it,
                        // and its board is not this option's
                        unasked[0] = (forcedF != null && RolloutController.FORCED_CARDS.get() != null)
                                || (colour != 0 && RolloutController.FORCED_COLOR.get() != null)
                                || (type != null && RolloutController.FORCED_TYPE.get() != null)
                                || (spellAnswer >= 0 && RolloutController.FORCED_SPELL_CHOICE.get() != null);
                        if (finishCopy instanceof Card fc && fc.isInZone(forge.game.zone.ZoneType.Stack)
                                && (fc.isInstant() || fc.isSorcery())) {
                            copy.getAction().moveToGraveyard(fc, null);     // the finished spell, as MagicStack does
                        }
                        done[0] = true;
                    } else if (trigger) {
                        forge.game.ability.AbilityUtils.resolve(copyTopF);  // resolving now: resolved, not cast again
                        done[0] = true;
                    } else {
                        done[0] = forge.ai.ComputerUtil.handlePlayingSpellAbility(copyMe, copyTopF, null);
                    }
                } finally {
                    RolloutController.FORCED_CARDS.remove();
                    RolloutController.FORCED_COLOR.remove();
                    RolloutController.FORCED_TYPE.remove();
                    RolloutController.FORCED_SPELL_CHOICE.remove();
                }
                // *** THEIR ANSWER IS PLAYED WITH OURS ON THE STACK, SO IT RESOLVES FIRST. *** As a response does live:
                // a pump or a shield made before our damage or destruction resolves is what saves their creature.
                if (done[0] && answer != null && !answer.play(copier, copy)) {
                    unanswered[0] = true;
                    return;
                }
                if (done[0]) {
                    RolloutController.resolveAll(copy);
                }
            });
            if (unanswered[0]) {
                return fail(ANSWER_UNAVAILABLE);
            }
            if (unasked[0]) {
                return fail("the copy never asked the choice");
            }
            if (done[0] && THEIR_SEAT.get() != null) {
                // valued from the seat whose hand it is (pickChoice: a discard we choose from their hand)
                final Object them = copier.find(THEIR_SEAT.get());
                if (!(them instanceof Player tp)) {
                    return fail("their seat not on the copy");
                }
                final Float tv = agent.valuer().valueOfGame(ctl, copy, tp);
                if (noting()) {
                    note(String.format("  [choicesearch]   their seat on the copy: hand %s, graveyard %s -> their value %s",
                            tp.getCardsIn(forge.game.zone.ZoneType.Hand), tp.getCardsIn(forge.game.zone.ZoneType.Graveyard),
                            tv == null ? "none" : String.format("%+.4f", tv)));
                }
                return tv == null ? null : -tv;
            }
            return done[0] ? agent.valuer().valueOfGame(ctl, copy, copyMe) : fail("the copy refused the cast (host in "
                    + (root.getHostCard() == null ? "?" : root.getHostCard().getZone()) + ")");
        } catch (Exception e) {
            Failures.fail("TargetSearch.valueOf", e);
            FAILED.incrementAndGet();
            WHY.set("threw " + e.getClass().getSimpleName() + ": " + String.valueOf(e.getMessage()).split("\n")[0]);
            if (TRACE) {
                System.out.println("  [targetsearch] copy failed: " + e);
            }
            return null;
        }
    }

    static final AtomicLong RETARGETS = new AtomicLong();

    /**
     * *** AN ITEM ALREADY ON THE STACK IS RE-AIMED, NOT CAST AGAIN. *** A redirect ("choose new targets for target
     * spell": Redirect, Meddle) asks for new targets of a live stack item while the redirect resolves. Priced as a cast,
     * the copy cast that spell a second time, for our seat and at its full cost, and refused it when the mana was not
     * there. So the copy gets the live stack below the resolving redirect (whose remaining work is this choice), the
     * item's link on the copy's stack takes the candidate's targets the way ChangeTargetsEffect sets them (targets on the
     * stack instance's ability, then updateTarget, which fires "becomes the target"), and the stack resolves.
     */
    private static Float retargetValue(ExternalController ctl, NetAgent agent, Game live, SpellAbility link,
                                       SpellAbility top, List<GameObject> targets) {
        final SpellAbility redirect = live.getStack().peekAbility();
        if (redirect == null || sameItem(redirect, top)) {
            return fail("re-aimed item is the resolving one");
        }
        final Player me = ctl.getPlayer();
        final CopyProbe.Copy probe = CopyProbe.copy(live, me);
        final GameCopier copier = probe.copier;
        final Game copy = probe.game;
        final Player copyMe = probe.me;
        if (copy == null || copyMe == null) {
            return fail("copy not made");
        }
        CopyProbe.hide(ctl, agent, live, me, probe);
        if (!StackCopy.copy(live, copier, copy, true)) {
            return fail("the stack below the redirect could not be copied");
        }
        // the item on the copy's stack: the one whose host is the copy of the live item's host
        final Object host = copier.find(top.getHostCard());
        forge.game.spellability.SpellAbilityStackInstance item = null;
        for (forge.game.spellability.SpellAbilityStackInstance si : copy.getStack()) {
            if (si.getSpellAbility() != null && si.getSpellAbility().getHostCard() == host) {
                if (item != null) {
                    return fail("two items of the re-aimed host on the copy's stack");
                }
                item = si;
            }
        }
        if (item == null) {
            return fail("the re-aimed item not on the copy's stack");
        }
        final SpellAbility copyTop = item.getSpellAbility();
        final SpellAbility copySa = linkOnCopy(copier, live, copy, top, copyTop, link);
        if (copySa == null) {
            return fail("re-aimed link not on the copy: " + WHY.get());
        }
        forge.game.spellability.SpellAbilityStackInstance linkItem = item;
        while (linkItem != null && linkItem.getSpellAbility() != copySa) {
            linkItem = linkItem.getSubInstance();
        }
        if (linkItem == null) {
            return fail("re-aimed link has no stack instance on the copy");
        }
        if (copySa.isDividedAsYouChoose()) {
            return fail("re-aiming a divided item: the split is not modelled");
        }
        final forge.game.spellability.TargetChoices old = copySa.getTargets() == null ? null : copySa.getTargets().clone();
        copySa.resetTargets();
        for (GameObject t : targets) {
            final GameObject ct = copier.find(t);
            if (ct == null) {
                return fail("target not on the copy: " + t);
            }
            copySa.getTargets().add(ct);
        }
        final forge.game.spellability.SpellAbilityStackInstance linkF = linkItem;
        final Object redirectCopy = copier.find(redirect.getHostCard());
        copy.copyLastState();
        RolloutController.runAsOurs(copy, true, () -> {
            linkF.updateTarget(old, redirectCopy instanceof Card rc ? rc : null);
            if (redirectCopy instanceof Card rc && rc.isInZone(forge.game.zone.ZoneType.Stack)
                    && (rc.isInstant() || rc.isSorcery())) {
                copy.getAction().moveToGraveyard(rc, null);      // the finished redirect, as MagicStack does
            }
            RolloutController.resolveAll(copy);
        });
        RETARGETS.incrementAndGet();
        return agent.valuer().valueOfGame(ctl, copy, copyMe);
    }

    /** Is the live stack item {@code liveTop} the item whose chain {@code head} heads (the same ability, a wrapped
     *  trigger of it, or a stack copy of the same original)? */
    private static boolean sameItem(SpellAbility liveTop, SpellAbility head) {
        final SpellAbility a = liveTop instanceof WrappedAbility w ? w.getWrappedAbility() : liveTop;
        return a == head || a.getOriginalAbility() == head || head.getOriginalAbility() == a
                || (a.getOriginalAbility() != null && a.getOriginalAbility() == head.getOriginalAbility());
    }

    /** Every link's targets of {@code live} onto the matching link of {@code copySa}; false when one is not on the copy
     *  or the chains differ. */
    private static boolean copyChainTargets(SpellAbility live, SpellAbility copySa, GameCopier copier) {
        SpellAbility x = live;
        SpellAbility y = copySa;
        while (x != null && y != null) {
            if (x.usesTargeting() && x.getTargets() != null) {
                ExternalController.resetAllTargets(y);
                for (GameObject o : x.getTargets()) {
                    final Object m = copier.find(o);
                    if (!(m instanceof GameObject)) {
                        return false;
                    }
                    y.getTargets().add((GameObject) m);
                }
            }
            x = x.getSubAbility();
            y = y.getSubAbility();
        }
        return x == null && y == null;
    }

    /**
     * *** A MODAL ITEM'S CHOSEN MODES ARE CHAINED ON THE COPY AS THEY ARE LIVE. *** A charm's target is asked of a link
     * inside a chosen mode. The copy's ability is the host's as printed, with no mode chained, so without this the aimed
     * link is never in the copy's chain and no target of a modal trigger or spell can be priced: the decision falls to
     * the policy. The live modes are the links carrying CharmOrder (as CharmEffect.chainAbilities tags them) in the live
     * item's chain; *** WHILE A TRIGGER'S TARGET IS ASKED, ITS MODE IS NOT IN THAT CHAIN YET *** -- the chosen mode's
     * parent is the charm, but the charm holds no sub-ability until the targets are chosen -- so then the mode is the
     * aimed link's own ancestor directly under the charm. Each is found among the copy's options by its description, as
     * CombatRollout.chainMode finds a plan's mode, and chained in the live order. False (WHY set) when a live mode is not
     * among the copy's options; true, untouched, for an item that is not a charm or already carries its modes.
     */
    private static boolean chainLiveModes(SpellAbility top, SpellAbility link, SpellAbility copyTop) {
        if (top.getApi() != forge.game.ability.ApiType.Charm || copyTop.getApi() != forge.game.ability.ApiType.Charm
                || copyTop.getSubAbility() != null) {
            return true;
        }
        final List<SpellAbility> live = new ArrayList<>();
        for (SpellAbility l = top.getSubAbility(); l != null; l = l.getSubAbility()) {
            if (l.hasSVar("CharmOrder")) {
                live.add(l);                           // links without it sit inside a mode, chained with it
            }
        }
        if (live.isEmpty()) {
            final List<SpellAbility> path = pathFromTop(top, link);
            if (path != null && path.size() > 1 && path.get(1).hasSVar("CharmOrder")) {
                live.add(path.get(1));
            }
        }
        final List<forge.game.spellability.AbilitySub> options =
                forge.game.ability.effects.CharmEffect.makePossibleOptions(copyTop);
        final List<forge.game.spellability.AbilitySub> chosen = new ArrayList<>();
        for (SpellAbility l : live) {
            final String d = String.valueOf(l.getDescription());
            forge.game.spellability.AbilitySub o = null;
            for (forge.game.spellability.AbilitySub x : options) {
                if (String.valueOf(x.getDescription()).equals(d)) {
                    o = x;
                    break;
                }
            }
            if (o == null) {
                WHY.set("a chosen mode not among the copy's options: " + d);
                return false;
            }
            chosen.add(o);
        }
        if (!chosen.isEmpty()) {
            forge.game.ability.effects.CharmEffect.chainAbilities(copyTop, chosen);
            MODES_CHAINED.incrementAndGet();
        }
        return true;
    }

    /** {@code top} down to {@code link} by the links' parents, or null when {@code link} does not lead up to top. */
    private static List<SpellAbility> pathFromTop(SpellAbility top, SpellAbility link) {
        final List<SpellAbility> path = new ArrayList<>();
        for (SpellAbility l = link; l != null; l = l.getParent()) {
            path.add(0, l);
            if (l == top) {
                return path;
            }
        }
        return null;
    }

    static final AtomicLong MODES_CHAINED = new AtomicLong();

    /**
     * The link of {@code copyTop}'s chain at {@code link}'s place in {@code top}'s, the links before it aimed as they are
     * live; null when the chains differ or an earlier target did not survive the copy. An earlier link's target that is
     * a stack item is the copy's item of the same stack instance; one no longer on the live stack is gone live too (the
     * spell Rewind's first link has countered while its untap asks), so nothing on the copy stands for it and it is left
     * out, as it is out of the live game. The live links are top's chain, or, when that chain does not hold
     * {@code link} (a trigger's chosen mode before its targets are chosen, {@link #chainLiveModes}), link's parents.
     */
    private static SpellAbility linkOnCopy(GameCopier copier, Game live, Game copy, SpellAbility top,
                                           SpellAbility copyTop, SpellAbility link) {
        List<SpellAbility> path = new ArrayList<>();
        for (SpellAbility l = top; l != null; l = l.getSubAbility()) {
            path.add(l);
            if (l == link) {
                break;
            }
        }
        if (path.get(path.size() - 1) != link) {
            path = pathFromTop(top, link);
            if (path == null) {
                WHY.set("the aimed link is not in the item's chain");
                return null;
            }
        }
        SpellAbility c = copyTop;
        for (int i = 0; i < path.size() - 1 && c != null; i++) {
            final SpellAbility l = path.get(i);
            if (l.usesTargeting()) {
                ExternalController.resetAllTargets(c);
                for (GameObject t : l.getTargets()) {
                    if (t instanceof SpellAbility ts) {
                        if (live.getStack().getInstanceMatchingSpellAbilityID(ts) == null) {
                            continue;
                        }
                        final SpellAbility onCopy = StackCopy.itemOnCopy(live, copy, ts);
                        if (onCopy == null) {
                            WHY.set("an earlier link's target, a stack item, not on the copy's stack");
                            return null;
                        }
                        c.getTargets().add(onCopy);
                        continue;
                    }
                    final GameObject ct = copier.find(t);
                    if (ct == null) {
                        WHY.set("an earlier link's target not on the copy");
                        return null;
                    }
                    c.getTargets().add(ct);
                }
            }
            c = c.getSubAbility();
        }
        if (c == null) {
            WHY.set("the chain differs on the copy");
            return null;
        }
        return c;
    }

    /**
     * The trigger's ability on the copy: the copied host's trigger at the live one's position, its triggering objects
     * mapped onto the copy. Null when the host or any triggering object did not survive the copy.
     */
    private static SpellAbility triggerOnCopy(GameCopier copier, Game live, Game copy, SpellAbility sa,
                                              SpellAbility root) {
        final Trigger tr = root.getTrigger() != null ? root.getTrigger() : sa.getTrigger();
        final Trigger ct = triggerOfCopy(copier, tr, root.getHostCard());
        if (ct == null) {
            return null;
        }
        final SpellAbility c = ct.ensureAbility();
        if (c == null) {
            WHY.set("no ability on the copied trigger");
            return null;
        }
        c.setTrigger(ct);
        return triggeringObjectsOnCopy(copier, root, c, t -> StackCopy.itemOnCopy(live, copy, t)) ? c : null;
    }

    /** Why the last lookup here failed (read by StackCopy, which shares the trigger lookup). */
    static String why() {
        return WHY.get();
    }

    /**
     * {@code to} gets {@code from}'s triggering objects, mapped onto the copy; false (WHY set) when one does not map. A
     * triggering object that is a stack item (the spell a cast trigger saw cast, the spell or ability a "becomes the
     * target" trigger saw target) is the copy's item for it, by {@code items}; one gone from the stack does not map.
     */
    static boolean triggeringObjectsOnCopy(GameCopier copier, SpellAbility from, SpellAbility to,
                                           java.util.function.Function<SpellAbility, SpellAbility> items) {
        for (Map.Entry<AbilityKey, Object> e : from.getTriggeringObjects().entrySet()) {
            final Object m = e.getValue() instanceof SpellAbility ts ? items.apply(ts) : onCopy(copier, e.getValue());
            if (m == null && e.getValue() != null) {
                WHY.set("triggering object " + e.getKey() + " not on the copy (" + e.getValue().getClass().getSimpleName()
                        + (e.getValue() instanceof Card c0 && c0.isLKI() ? ", last known" : "") + ")");
                return false;
            }
            to.setTriggeringObject(e.getKey(), m);
        }
        return true;
    }

    /**
     * The copied host's trigger standing for live trigger {@code tr} of {@code host}: at its position among the host's
     * triggers, or, when the host holds it now as another object (an Aura's when its creature died), the one of the same
     * mode executing the same ability. Null (WHY set) when the host or the trigger is not on the copy.
     */
    static Trigger triggerOfCopy(GameCopier copier, Trigger tr, Card host) {
        if (tr == null || host == null) {
            WHY.set("no trigger or host");
            return null;
        }
        final GameObject ch = copier.find(host);
        if (!(ch instanceof Card copyHost)) {
            WHY.set("host not on the copy (" + host.getZone() + (host.isLKI() ? ", last known" : "") + ")");
            return null;
        }
        // *** A "WHEN YOU DO" TRIGGER IS NOT ON ITS CARD. *** ImmediateTrigger builds it while the spell resolves and
        // registers it with the game, never in the host's trigger list, so the lookup below finds nothing and every
        // target of it went unvalued (Faebloom Trick's tap). It is copied whole onto the copied host: Trigger.copy
        // carries the ability it executes, now hosted there, so its targets resolve and are valued as any trigger's.
        if (tr.getMode() == forge.game.trigger.TriggerType.Immediate) {
            final Trigger c = tr.copy(copyHost, false);
            if (c == null) {
                WHY.set("a when-you-do trigger that does not copy");
                return null;
            }
            IMMEDIATE.incrementAndGet();
            return c;
        }
        final List<Trigger> orig = new ArrayList<>();
        host.getTriggers().forEach(orig::add);
        final List<Trigger> copied = new ArrayList<>();
        copyHost.getTriggers().forEach(copied::add);
        int at = orig.indexOf(tr);
        if (at < 0) {
            // the trigger fired from the host as it was (an Aura's when its creature died): the host holds it now as
            // another object, so it is found by what it is -- its mode and what it executes
            for (int i = 0; i < copied.size() && at < 0; i++) {
                final Trigger x = copied.get(i);
                if (x.getMode() == tr.getMode()
                        && java.util.Objects.equals(x.getParam("Execute"), tr.getParam("Execute"))) {
                    at = i;
                }
            }
        }
        if (at < 0 || at >= copied.size()) {
            WHY.set("trigger not found on the copied host (" + orig.size() + " live, " + copied.size() + " copied)");
            return null;
        }
        if (orig.indexOf(tr) < 0) {
            BY_SCRIPT.incrementAndGet();
        }
        return copied.get(at);
    }

    static final AtomicLong LKI_MAPPED = new AtomicLong();
    /** "When you do" triggers (ImmediateTrigger) copied onto their copied host (triggerOfCopy). */
    static final AtomicLong IMMEDIATE = new AtomicLong();

    /**
     * *** A LAST-KNOWN CARD STAYS LAST-KNOWN ON THE COPY. *** A dies trigger reads the creature as it last existed
     * (Vastwood Hydra's "+1/+1 counters equal to the number on it"); mapped to the copy's card, now in the graveyard with
     * no counters, it read 0, the effect asked nothing, and the choice was never valued. So the copy's card is copied as
     * last known and takes the live last-known card's state (counters, damage, pumps: Card.azCopyStateFrom). Null when
     * the card is not on the copy.
     */
    private static Card lkiOnCopy(GameCopier copier, Card lki) {
        final GameObject m = copier.find(lki);
        if (!(m instanceof Card cc)) {
            return null;
        }
        final Card out = forge.game.card.CardCopyService.getLKICopy(cc);
        out.azCopyStateFrom(lki, x -> copier.find(x) instanceof Card y ? y : null,
                x -> copier.find(x) instanceof Player y ? y : null);
        LKI_MAPPED.incrementAndGet();
        return out;
    }

    /** A triggering object on the copy: a game object mapped, a value kept, anything else unmappable (null). */
    private static Object onCopy(GameCopier copier, Object v) {
        if (v == null || v instanceof Number || v instanceof String || v instanceof Boolean || v instanceof Enum<?>) {
            return v;
        }
        if (v instanceof Card c && c.isLKI()) {
            return lkiOnCopy(copier, c);
        }
        if (v instanceof GameObject go) {
            return copier.find(go);
        }
        if (v instanceof Iterable<?> it) {
            // a collection keeps its kind: cards stay a card collection, anything else (an attack's defenders, players
            // and planeswalkers) a collection of game objects
            final List<GameObject> mapped = new ArrayList<>();
            boolean cards = true;
            for (Object x : it) {
                final GameObject m = x instanceof GameObject go ? copier.find(go) : null;
                if (m == null) {
                    return null;
                }
                cards &= m instanceof Card;
                mapped.add(m);
            }
            if (cards) {
                final forge.game.card.CardCollection out = new forge.game.card.CardCollection();
                for (GameObject m : mapped) {
                    out.add((Card) m);
                }
                return out;
            }
            return new forge.util.collect.FCollection<>(mapped);
        }
        return null;
    }

    static final AtomicLong BY_SCRIPT = new AtomicLong();

    /** Why the last option valued could not be resolved on the copy (the decision's breakdown reads it). */
    private static final ThreadLocal<String> WHY = new ThreadLocal<>();
    /** Decisions where no option resolved, by card, kind and the options' reasons. */
    static final java.util.concurrent.ConcurrentHashMap<String, AtomicLong> UNRESOLVED = new java.util.concurrent.ConcurrentHashMap<>();

    private static Float fail(String why) {
        WHY.set(why);
        return null;
    }

    static final AtomicLong LANDS_DROPPED = new AtomicLong();

    /**
     * *** A LAND IS A TARGET ONLY WHEN NOTHING ELSE IS. *** "Tap target permanent" (Frost Titan) offers every land on the
     * board; a land is the right target of such an effect only when no other permanent or player can be, and every land
     * offered is one more option for the policy and one more copy for the search, or one more branch in combat. A spell
     * that can target only lands keeps them all.
     */
    static <T extends GameEntity> List<T> landsLast(List<T> candidates) {
        if (candidates.size() < 2) {
            return candidates;
        }
        final List<T> rest = new ArrayList<>();
        for (T t : candidates) {
            if (!(t instanceof Card c) || !c.isLand() || c.isCreature()) {
                rest.add(t);
            }
        }
        if (rest.isEmpty() || rest.size() == candidates.size()) {
            return candidates;
        }
        LANDS_DROPPED.addAndGet(candidates.size() - rest.size());
        return rest;
    }

    static String report() {
        final long n = ASKED.get();
        return String.format("  TARGET SEARCH: %,d target decisions, %,d searched (%,d changed the policy's pick),"
                        + " %,d copies, %,d failed, %,d with no option resolved; left to the policy: %,d below the minimum,"
                        + " %,d a chained or later link; %.0f ms per searched decision; %,d when-you-do triggers copied%n", n,
                SEARCHED.get(), CHANGED.get(), COPIES.get(), FAILED.get(), NONE_RESOLVED.get(), LEFT_MIN.get(),
                LEFT_CHAIN.get(), SEARCHED.get() == 0 ? 0.0 : NANOS.get() / 1e6 / SEARCHED.get(), IMMEDIATE.get())
                + String.format("  BUNDLED TARGET SEARCH: %,d picked casts and activations with several targets, %,d"
                        + " searched (%,d changed the policy's target), %,d copies (%,d with their answer played), %,d"
                        + " targets not valued, %,d left to the policy (more than one target), %,d burn-at-face targets"
                        + " not pickable beside a creature; %.0f ms per searched"
                        + " decision%n", PW_ASKED.get(), PW_SEARCHED.get(), PW_CHANGED.get(),
                PW_COPIES.get(), PW_ANSWERED.get(), PW_UNVALUED.get(), PW_LEFT.get(), PW_FACE.get(),
                PW_SEARCHED.get() == 0 ? 0.0 : PW_NANOS.get() / 1e6 / PW_SEARCHED.get())
                + String.format("  DISCARD FROM THEIR HAND valued from their seat: %,d choices%n", CHOICE_THEIR_SEAT.get())
                + String.format("  CHOICE SEARCH (our cards at resolution, on copies up to %d): %,d asked, %,d searched "
                        + "(%,d changed the policy's pick), %,d left to the policy; LIBRARY SEARCH (overlays): %,d searched "
                        + "(%,d changed the policy's pick), %,d reveal-and-split plans (%,d later picks answered), %,d of "
                        + "their cards exiled by dominance, %,d unvalued%n",
                CHOICE_MAX_CANDIDATES, CHOICE_ASKED.get(), CHOICE_SEARCHED.get(), CHOICE_CHANGED.get(), CHOICE_LEFT.get(),
                LIB_SEARCHED.get(), LIB_CHANGED.get(), LIB_PLANNED.get(), LIB_PLAN_ANSWERED.get(), LIB_DOMINANT.get(),
                LIB_FAILED.get())
                + String.format("  MODE SEARCH (a trigger's mode, on copies): %,d asked, %,d searched (%,d changed the"
                        + " policy's pick)%n", MODE_ASKED.get(), MODE_SEARCHED.get(), MODE_CHANGED.get())
                + String.format("  COLOUR SEARCH (a colour chosen at resolution, on copies): %,d asked, %,d searched"
                        + " (%,d changed the policy's pick)%n", COLOUR_ASKED.get(), COLOUR_SEARCHED.get(),
                COLOUR_CHANGED.get())
                + String.format("  ANSWER SEARCH (our answer to a generic choice at resolution): %,d asked, %,d searched on"
                        + " copies, %,d answered by pruning alone, %,d placements valued by the next draw (%,d changed the"
                        + " policy's pick); NEXT DRAW on probe copies: %,d mean, %,d known top, %,d best of a tutor; %,d"
                        + " cards our searches chose made known on copies%n", ANSWER_ASKED.get(), ANSWER_SEARCHED.get(),
                ANSWER_PRUNED.get(), ANSWER_PLACED.get(), ANSWER_CHANGED.get(), DRAW_MEAN.get(), DRAW_TOP.get(),
                DRAW_BEST.get(), Determinization.CHOSEN_KNOWN.get())
                + String.format("  TYPE SEARCH (a type chosen at resolution, on copies): %,d asked, %,d searched"
                        + " (%,d changed the policy's pick), %,d our deck's most common (none in play); NAME SEARCH (a"
                        + " name that stops activated abilities, on overlays): %,d valued (%,d by removing the cards: no censored rows), %,d with one"
                        + " candidate, %,d unvalued%n", TYPE_ASKED.get(), TYPE_SEARCHED.get(), TYPE_CHANGED.get(),
                ExternalController.TYPE_BY_DECK.get(), PIN_SEARCHED.get(), PIN_PROXY.get(), PIN_SINGLE.get(),
                PIN_FAILED.get())
                + String.format("  RE-AIM (new targets for an item already on the stack): %,d options valued on copies%n",
                RETARGETS.get())
                + String.format("  JOINT CHAIN SEARCH (one target per link, every link aimed at once): %,d chains planned"
                        + " (%,d by climbing past the budget of %d), %,d assignments valued%n", JOINT_PLANNED.get(),
                JOINT_CLIMBED.get(), JOINT_BUDGET, JOINT_COPIES.get())
                + unresolved();
    }

    private static String unresolved() {
        final List<Map.Entry<String, AtomicLong>> es = new ArrayList<>(UNRESOLVED.entrySet());
        es.sort((a, b) -> Long.compare(b.getValue().get(), a.getValue().get()));
        final StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, AtomicLong> e : es) {
            sb.append(String.format("    no option resolved x%,d: %s%n", e.getValue().get(), e.getKey()));
        }
        return sb.toString();
    }
}
