package forge.azbridge;

import forge.game.Game;
import forge.game.GameEntity;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** A FIGHT SPELL IS OFFERED BY WHAT IT EATS. *** Prey Upon, Hunt the Weak, Rabid Bite: a first link aims at a creature
 * of ours (with a buff for it: a Pump's +N/+N, a +1/+1 counter), a later link at a creature of theirs, which ours fights
 * (each deals damage equal to its power to the other) or bites (ours deals it, takes none). Such a spell is offered once
 * per creature of theirs that some creature of ours EATS -- kills it and survives (a bite always survives) -- and never
 * for a fight that kills nothing. A TRADE (ours kills theirs and dies) is a second option on that victim, SEARCH-ONLY
 * (ExternalDecisionOption.searchOnly): greedy play never picks it, since a trade is a two-for-one an untrained policy
 * cannot be trusted with; the searches that read the board (pre-combat's root, lethal) weigh it like any option, and
 * sampled play and rollouts may pick it, which is how the policy learns it. Which of ours fights is the
 * search's: the board after the fight, each eater
 * in turn (the victim gone, the eater's damage and counters as the fight leaves them), valued by the judge in one batch;
 * the best eater is the option's fighter, staged for the cast with the victim (ExternalController.spellChoiceFromMoveId)
 * and applied with it wherever the option is cast on a copy (applyOptionTargets).
 *
 * <p>"Eats" is read in fight rules: no first strike, both damages at once, noncombat. Damage that lands through
 * prevention and protection is Forge's own prediction (ComputerUtilCombat.predictDamageTo); a kill needs it to cover the
 * toughness left, or any of it with deathtouch, and is stopped by indestructible or a regeneration shield up; survival
 * is the same test the other way, with the spell's buff on our creature. The answers are a MAINTAINED table per game,
 * kept by the card deltas of what they read (Deltas.FIGHTS): a delta drops the rows of its card; a change to any card's
 * statics or replacements drops them all, since a prevention or protection effect can come from any card. Whether the
 * victim's controller can still pay a regeneration depends on their mana, so it is asked at the query, never kept.
 */
final class FightSearch {
    private FightSearch() {
    }

    static final AtomicLong SPELLS = new AtomicLong();
    static final AtomicLong VICTIMS = new AtomicLong();
    static final AtomicLong EATEN = new AtomicLong();
    static final AtomicLong TRADED = new AtomicLong();
    static final AtomicLong JUDGED = new AtomicLong();
    static final AtomicLong ROWS_BUILT = new AtomicLong();
    static final AtomicLong ROWS_DROPPED = new AtomicLong();

    /**
     * A fight or bite spell's shape: its first link (aimed at ours), its fight or bite link (aimed at theirs), and the
     * buff the first link gives our creature before it fights.
     */
    record Shape(SpellAbility fighterLink, SpellAbility victimLink, boolean bite, int buffP, int buffT, int counters,
                 boolean deathtouch, boolean indestructible) {
        String key() {
            return (bite ? "b" : "f") + buffP + "/" + buffT + (deathtouch ? "d" : "") + (indestructible ? "i" : "");
        }
    }

    /** {@code sa}'s fight shape, or null when it is no fight or bite of this kind (it is then offered as before). */
    static Shape shape(SpellAbility sa) {
        try {
            if (sa == null || !sa.usesTargeting() || !String.valueOf(sa.getParam("ValidTgts")).contains("YouCtrl")) {
                return null;
            }
            int p = 0;
            int t = 0;
            int counters = 0;
            boolean dt = false;
            boolean ind = false;
            final ApiType api = sa.getApi();
            final boolean buffApplies = sa.metConditions();          // Savage Punch's ferocious +2/+2
            if (api == ApiType.Pump) {
                final Integer a = fixed(sa.getParam("NumAtt"));
                final Integer d = fixed(sa.getParam("NumDef"));
                if (a == null || d == null) {
                    return null;                                     // a variable buff: not read here
                }
                if (buffApplies) {
                    p = a;
                    t = d;
                    final String kw = String.valueOf(sa.getParam("KW"));
                    dt = kw.contains("Deathtouch");
                    ind = kw.contains("Indestructible");
                }
            } else if (api == ApiType.PutCounter) {
                // *** NO CounterNum IS ONE COUNTER. *** Forge's PutCounter defaults to 1 (Felling Blow's script names none);
                // read as 0, the fighter's power was its own and every bite that needed the counter was missed
                final String cn = sa.getParam("CounterNum");
                final Integer n = cn == null ? Integer.valueOf(1) : fixed(cn);
                if (!"P1P1".equals(sa.getParam("CounterType")) || n == null) {
                    return null;
                }
                if (buffApplies) {
                    p = n;
                    t = n;
                    counters = n;
                }
            } else {
                return null;
            }
            final SpellAbility link = sa.getSubAbility();
            // "another target creature" (Pit Fight, Ulvenwald Tracker) aims there too: the victims are
            // still only theirs (options keeps the creatures we do not control)
            final boolean another = link != null && "True".equals(link.getParam("TargetUnique"))
                    && "Creature".equals(link.getParam("ValidTgts"));
            // *** "OppCtrl" IS "YouDontCtrl" IN A TWO-PLAYER GAME. *** Scripts spell the victim either way (Felling Blow,
            // Ambuscade: "target creature an opponent controls"); reading only one sent those down the plain targeting
            // path, the victim picked without knowing what the fighter kills
            final String victims = String.valueOf(link == null ? "" : link.getParam("ValidTgts"));
            if (link == null || !link.usesTargeting()
                    || !(victims.contains("YouDontCtrl") || victims.contains("OppCtrl") || another)) {
                return null;
            }
            if (link.getApi() == ApiType.Fight && "ParentTarget".equals(link.getParam("Defined"))) {
                return new Shape(sa, link, false, p, t, counters, dt, ind);
            }
            if (link.getApi() == ApiType.DealDamage && "ParentTarget".equals(link.getParam("DamageSource"))
                    && "ParentTargeted$CardPower".equals(sa.getHostCard().getSVar(String.valueOf(link.getParam("NumDmg"))))) {
                return new Shape(sa, link, true, p, t, counters, dt, ind);
            }
            return null;
        } catch (RuntimeException e) {
            Failures.fail("FightSearch.shape", e);
            return null;
        }
    }

    private static Integer fixed(String s) {
        if (s == null) {
            return 0;
        }
        try {
            return Integer.parseInt(s.trim().replace("+", ""));
        } catch (NumberFormatException e) {
            return null;
        }
    }

    // ------------------------------------------------------------------ the maintained table

    /** What a fight does: kills nothing, trades (both die), or eats (theirs dies, ours lives). */
    static final int NONE = 0, TRADE = 1, EAT = 2;

    /** One game's rows: (fighter, victim, shape) -> NONE / TRADE / EAT, and each card's rows for the deltas to drop. */
    private static final class State {
        final Map<String, Integer> rows = new HashMap<>();
        final Map<Integer, Set<String>> byCard = new HashMap<>();
    }

    private static State state(Game g) {
        State s = g.azFights instanceof State st ? st : null;
        if (s == null) {
            s = new State();
            g.azFights = s;                                  // the game's own field: no map keyed by games
        }
        final State fs = s;
        final Deltas.Sink sink = Deltas.sink(g, Deltas.FIGHTS);
        final boolean[] all = {false};
        sink.drainCards((id, kinds) -> {
            if ((kinds & (Deltas.STATIC_LIST | Deltas.REPLACEMENT_LIST)) != 0) {
                all[0] = true;
                return;
            }
            final Set<String> ks = fs.byCard.remove(id);
            if (ks != null) {
                for (String k : ks) {
                    if (fs.rows.remove(k) != null) {
                        ROWS_DROPPED.incrementAndGet();
                    }
                }
            }
        });
        if (all[0]) {
            ROWS_DROPPED.addAndGet(s.rows.size());
            s.rows.clear();
            s.byCard.clear();
        }
        return s;
    }

    /** Does {@code fighter} eat {@code victim} with this spell: kill it and survive (a bite always survives)? */
    static boolean eats(Game g, Card fighter, Card victim, Shape sh) {
        return outcome(g, fighter, victim, sh) == EAT;
    }

    /** What {@code fighter} fighting {@code victim} with this spell does: NONE, TRADE or EAT. */
    static int outcome(Game g, Card fighter, Card victim, Shape sh) {
        final State s = state(g);
        final String k = fighter.getId() + ":" + victim.getId() + ":" + sh.key();
        Integer v = s.rows.get(k);
        if (v == null) {
            v = computeOutcome(fighter, victim, sh);
            s.rows.put(k, v);
            s.byCard.computeIfAbsent(fighter.getId(), x -> new HashSet<>()).add(k);
            s.byCard.computeIfAbsent(victim.getId(), x -> new HashSet<>()).add(k);
            ROWS_BUILT.incrementAndGet();
        }
        // whether their controller can still pay a regeneration depends on their mana: asked now, never kept
        return v != NONE && forge.ai.ComputerUtil.canRegenerate(victim.getController(), victim) ? NONE : v;
    }

    private static int computeOutcome(Card fighter, Card victim, Shape sh) {
        final int power = Math.max(0, fighter.getNetPower() + sh.buffP());
        final boolean fDeath = sh.deathtouch() || fighter.hasKeyword(Keyword.DEATHTOUCH);
        final int dealt = power <= 0 ? 0 : forge.ai.ComputerUtilCombat.predictDamageTo(victim, power, fighter, false);
        final int victimLeft = victim.getNetToughness() - victim.getDamage();
        final boolean kills = dealt > 0 && (dealt >= victimLeft || fDeath)
                && !victim.hasKeyword(Keyword.INDESTRUCTIBLE) && victim.getShieldCount() == 0;
        if (!kills) {
            return NONE;
        }
        if (sh.bite()) {
            return EAT;
        }
        if (sh.indestructible() || fighter.hasKeyword(Keyword.INDESTRUCTIBLE) || fighter.getShieldCount() > 0) {
            return EAT;
        }
        final int back = victim.getNetPower() <= 0 ? 0
                : forge.ai.ComputerUtilCombat.predictDamageTo(fighter, victim.getNetPower(), victim, false);
        if (back <= 0) {
            return EAT;
        }
        final int fighterLeft = fighter.getNetToughness() + sh.buffT() - fighter.getDamage();
        return !victim.hasKeyword(Keyword.DEATHTOUCH) && back < fighterLeft ? EAT : TRADE;
    }

    /** The damage {@code victim} deals {@code fighter} in the fight (0 for a bite). */
    static int backDamage(Card fighter, Card victim, Shape sh) {
        if (sh.bite() || victim.getNetPower() <= 0) {
            return 0;
        }
        return forge.ai.ComputerUtilCombat.predictDamageTo(fighter, victim.getNetPower(), victim, false);
    }

    // ------------------------------------------------------------------ the options

    /**
     * The options for fight spell {@code sa}: {victim key, fighter key, search-only} per creature of theirs some creature
     * of ours eats, the fighter the judge's pick among the eaters (search-only 0); then, per creature of theirs some
     * creature of ours trades with, the judge's pick among the traders (search-only 1). Empty when nothing can be killed
     * (the spell is then not offered).
     */
    static List<int[]> options(ExternalController ctl, SpellAbility sa, Shape sh) {
        final List<int[]> out = new ArrayList<>();
        final NetAgent agent = ctl.solverAgent();
        final Player me = ctl.getPlayer();
        final Game g = ctl.getGame();
        if (agent == null || me == null || g == null) {
            return out;
        }
        SPELLS.incrementAndGet();
        sh.fighterLink().setActivatingPlayer(me);
        sh.victimLink().setActivatingPlayer(me);
        final List<Card> fighters = new ArrayList<>();
        for (GameEntity e : ExternalDecisionSupport.filterTargetCandidates(sh.fighterLink(),
                sh.fighterLink().getTargetRestrictions())) {
            if (e instanceof Card c && me.equals(c.getController())) {
                fighters.add(c);
            }
        }
        final List<Card> victims = new ArrayList<>();
        for (GameEntity e : ExternalDecisionSupport.filterTargetCandidates(sh.victimLink(),
                sh.victimLink().getTargetRestrictions())) {
            if (e instanceof Card c && !me.equals(c.getController())) {
                victims.add(c);
            }
        }
        VICTIMS.addAndGet(victims.size());
        final List<Card[]> pairs = new ArrayList<>();
        final List<CombatOverlay> boards = new ArrayList<>();
        final List<Card[]> trades = new ArrayList<>();
        for (Card v : victims) {
            for (Card f : fighters) {
                if (f == v) {
                    continue;
                }
                final int oc = outcome(g, f, v, sh);
                if (oc == TRADE) {
                    trades.add(new Card[]{v, f});
                }
                if (oc != EAT) {
                    continue;
                }
                final CombatOverlay o = new CombatOverlay();
                o.postCombat = false;
                o.phase = null;
                o.kill(v);
                final int back = backDamage(f, v, sh);
                if (back > 0) {
                    o.damage.put(f.getId(), f.getDamage() + back);
                }
                if (sh.counters() > 0) {
                    o.counters.merge(f.getId(), sh.counters(), Integer::sum);
                }
                pairs.add(new Card[]{v, f});
                boards.add(o);
            }
        }
        if (!pairs.isEmpty()) {
            final float[] val = agent.valuer().handValues(g, ctl.seatIndex(), boards, "spell");
            if (val == null) {
                Failures.fail("FightSearch.options", "the judge valued none of the fight boards");
            } else {
                JUDGED.addAndGet(boards.size());
                for (int[] o : bestPerVictim(pairs, val, 0)) {
                    out.add(o);
                    EATEN.incrementAndGet();
                }
            }
        }
        // *** THE TRADES ARE JUDGED IN THEIR OWN BATCH. *** The eaters' batch holds the same boards as before trades were
        // offered, so the eat options are exactly what they were; the trades only add options after them.
        if (!trades.isEmpty()) {
            final List<CombatOverlay> tb = new ArrayList<>();
            for (Card[] vf : trades) {
                final CombatOverlay o = new CombatOverlay();
                o.postCombat = false;
                o.phase = null;
                o.kill(vf[0]);
                o.kill(vf[1]);
                tb.add(o);
            }
            final float[] tv = agent.valuer().handValues(g, ctl.seatIndex(), tb, "spell");
            if (tv == null) {
                Failures.fail("FightSearch.options", "the judge valued none of the trade boards");
            } else {
                JUDGED.addAndGet(tb.size());
                for (int[] o : bestPerVictim(trades, tv, 1)) {
                    out.add(o);
                    TRADED.incrementAndGet();
                }
            }
        }
        return out;
    }

    /** {victim key, the judge's best fighter for it, searchOnly} per victim, in first-seen victim order. */
    private static List<int[]> bestPerVictim(List<Card[]> pairs, float[] val, int searchOnly) {
        final Map<Card, Integer> best = new java.util.LinkedHashMap<>();
        for (int i = 0; i < pairs.size(); i++) {
            final Card v = pairs.get(i)[0];
            final Integer b = best.get(v);
            if (b == null || val[i] > val[b]) {
                best.put(v, i);
            }
        }
        final List<int[]> out = new ArrayList<>();
        for (Map.Entry<Card, Integer> e : best.entrySet()) {
            out.add(new int[]{ExternalController.targetKey(e.getKey()),
                    ExternalController.targetKey(pairs.get(e.getValue())[1]), searchOnly});
        }
        return out;
    }

    /** The pairing context of a fight option's features: its victim link, fighter and buff (CandidateFeatures.spellPairing). */
    record Ctx(SpellAbility victimLink, Card fighter, Card victim, int buffP, boolean deathtouch) {}

    static String report() {
        return String.format("FIGHT SEARCH: %,d fight-spell queries, %,d victims seen, %,d offered (eaten), %,d search-only "
                        + "trades, %,d boards judged; table rows built %,d, dropped by deltas %,d",
                SPELLS.get(), VICTIMS.get(), EATEN.get(), TRADED.get(), JUDGED.get(), ROWS_BUILT.get(), ROWS_DROPPED.get());
    }
}
