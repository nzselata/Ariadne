package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BooleanSupplier;

/**
 * Memoise Forge's PAIRWISE combat predictions -- "can this attacker destroy that
 * blocker", "can that blocker destroy this attacker" -- keyed on the two cards and nothing they do
 * not read.
 *
 * <h2>Why pairwise</h2>
 * In a long board stall the AI's block simulation dominates CPU, and it is built from thousands of
 * these pair questions (canDestroyBlocker, canDestroyAttacker) asked over a board that barely
 * changes. A whole-board memo has to throw
 * everything away when anything changes; a pair memo does not. When a 1/1 enters, every existing
 * pair's answer is still valid and only the new card's pairs are computed. That is the incremental
 * version of "don't rescan the board for a 1/1".
 *
 * <h2>The key: exactly what the pair reads</h2>
 * <ul>
 *   <li>each card's combat state -- Card.azSemanticFp: identity, state, zone, P/T, damage, counters,
 *       tapped/sick/phased-out, controller, attachments and its keyword SET by text. Semantic, not the
 *       trait tables' (timestamp, id) keys: the AI's hypotheticals are fresh copies stamped with new
 *       timestamps each time, so two identical "what if I pump this" copies must key the same;</li>
 *   <li>the combat context the prediction reads: the attackers, the attacker's blockers, the other
 *       attackers this blocker is blocking;</li>
 *   <li>the EFFECTS environment (effectsEnv) -- only third-card traits a pair prediction can consult:
 *       combat-mode triggers, damage-relevant statics, non-ETB replacements. Tapped state only where a
 *       trait mentions it; the whole board only where a trait's amount or condition can read it;</li>
 *   <li>the PAYABILITY environment (payEnv) -- canPayCost (and canPlay for Regenerate) of every
 *       non-mana activated ability on the battlefield, which is the only way resources reach the
 *       prediction. Raw life / mana / hand / untapped lands only where that table cannot be computed
 *       faithfully (planeswalker abilities roll dice; a null activator would be SET).</li>
 * </ul>
 * All environments are computed ONCE per decision (EnumScope), not per call. Outside an open scope
 * nothing is memoised and the stock computation runs. -Daz.pairmemoprobe ranks the key components by
 * the hits each costs (counterfactual: "would this miss have hit without component i?").
 *
 * <h2>Correctness bar</h2>
 * A fixed-seed single-threaded run with the memo must produce games identical to stock; the semantic
 * card key, payEnv and the narrowed effects environment are what make the hit rate worth having.
 *
 * <h2>The dice</h2>
 * Stock never caches these, so every stock call computes and rolls whatever it rolls; the memo
 * records the draw count on a miss and replays it on every hit (MyRandom.burn), which leaves the
 * RNG stream exactly where stock would. -Daz.pairmemoaudit recomputes every hit and compares both
 * the answer and the draw count.
 */
public final class PairMemo {

    public static final boolean AUDIT = AzFlags.on("pairmemoaudit");
    public static final AtomicLong HITS = new AtomicLong();
    public static final AtomicLong MISSES = new AtomicLong();
    public static final AtomicLong BYPASS = new AtomicLong();
    public static final AtomicLong AUDITED = new AtomicLong();
    public static final AtomicLong STALE = new AtomicLong();
    public static final AtomicLong DRAWS_DIFFER = new AtomicLong();

    /** Per game: key -> {answer 0/1, draws}. Weak on the game. Cleared if it grows past CAP. */
    private static final ConcurrentMap<Game, Map<Long, long[]>> STORE =
            new com.google.common.collect.MapMaker().weakKeys().concurrencyLevel(16).makeMap();
    private static final int CAP = 400_000;
    private static final ThreadLocal<Boolean> AUDITING = ThreadLocal.withInitial(() -> false);

    private PairMemo() {
    }

    private static long mix(long h, long v) {
        return (h ^ v) * 1099511628211L;
    }

    /**
     * @param tag 0 = canDestroyBlocker, 1 = canDestroyAttacker
     */
    public static boolean destroy(int tag, Player ai, Card blocker, Card attacker, Combat combat,
                                  boolean withoutAbilities, boolean withoutAttackerStatics,
                                  BooleanSupplier upstream) {
        if (AUDITING.get() || attacker == null || blocker == null) {
            BYPASS.incrementAndGet();
            MemoWhere.bypassed("pairmemo", "other");
            return upstream.getAsBoolean();
        }
        final Game g = attacker.getGame();
        if (g == null || !MutationEpoch.isTracked(g)) {
            BYPASS.incrementAndGet();
            MemoWhere.bypassed("pairmemo", "untracked game");
            return upstream.getAsBoolean();            // a simulator copy: stock
        }
        if (!EnumScope.covers(g)) {
            // a game copy reached while another game's scope is open (the solver's roll-forwards): no environment
            BYPASS.incrementAndGet();
            MemoWhere.bypassed("pairmemo", "other game's scope");
            return upstream.getAsBoolean();
        }
        long h = 1469598103934665603L;
        h = mix(h, tag);
        h = mix(h, ai.getId());
        h = mix(h, blocker.azSemanticFp());       // semantic: hypothetical copies carry fresh timestamps
        h = mix(h, attacker.azSemanticFp());
        h = mix(h, (withoutAbilities ? 1 : 0) | (withoutAttackerStatics ? 2 : 0));
        h = mix(h, combatContext(combat, attacker, blocker));
        final long[] fx = effectsEnv(g);
        h = mix(mix(mix(h, fx[0]), fx[1]), fx[2]);
        // Resources reach a pair prediction ONLY through canPayCost / canPlay of activated abilities on the
        // battlefield (the two cards' own pumps, canGainKeyword's scan, canRegenerate, canTransform) --
        // and canRegenerate runs even withoutAbilities. So the key carries their PAYABILITY, not raw
        // life / mana / hand / untapped lands, which churn on every land drop and draw: keying on raw
        // resources turns most of a stall's lookups into misses.
        h = mix(h, payEnv(g, blocker, attacker, withoutAbilities));
        if (PROBE) {
            probe(tag, ai, blocker, attacker, withoutAbilities, withoutAttackerStatics, combat, g);
        }
        final Map<Long, long[]> m = STORE.computeIfAbsent(g, k -> new HashMap<>());
        final long[] e;
        synchronized (m) {
            e = m.get(h);
        }
        if (e != null) {
            HITS.incrementAndGet();
            forge.util.MyRandom.burn(e[1]);
            if (AUDIT) {
                audit(tag, e, upstream, attacker, blocker, withoutAbilities);
            }
            return e[0] == 1;
        }
        MISSES.incrementAndGet();
        final long d0 = forge.util.MyRandom.draws();
        final boolean r = upstream.getAsBoolean();
        final long drawn = d0 < 0 ? 0L : forge.util.MyRandom.draws() - d0;
        synchronized (m) {
            if (m.size() > CAP) {
                m.clear();
            }
            m.put(h, new long[]{r ? 1 : 0, drawn});
        }
        return r;
    }

    private static void audit(int tag, long[] e, BooleanSupplier upstream, Card attacker, Card blocker,
                              boolean withoutAbilities) {
        AUDITED.incrementAndGet();
        AUDITING.set(true);
        final long d0 = forge.util.MyRandom.draws();
        final boolean fresh;
        try {
            fresh = upstream.getAsBoolean();
        } finally {
            AUDITING.set(false);
        }
        final long drawn = d0 < 0 ? 0L : forge.util.MyRandom.draws() - d0;
        if (drawn != e[1]) {
            DRAWS_DIFFER.incrementAndGet();
        }
        if (fresh != (e[0] == 1) && STALE.incrementAndGet() <= 20) {
            final Game g = attacker.getGame();
            System.out.println("[pairmemoaudit] STALE " + (tag == 0 ? "canDestroyBlocker" : "canDestroyAttacker")
                    + " attacker=" + attacker + " blocker=" + blocker + " withoutAbilities=" + withoutAbilities
                    + " cached=" + (e[0] == 1) + " fresh=" + fresh + " turn=" + g.getPhaseHandler().getTurn()
                    + " phase=" + g.getPhaseHandler().getPhase() + " stack=" + g.getStack().size());
        }
    }

    /** What the prediction reads from the combat: the attackers, and the two cards' block links. */
    private static long combatContext(Combat combat, Card attacker, Card blocker) {
        if (combat == null) {
            return 0L;
        }
        long a = 0L;
        for (final Card c : combat.getAttackers()) {
            a += c.getId() * 0x9E3779B97F4A7C15L;
        }
        long b = 0L;
        for (final Card c : combat.getBlockers(attacker)) {
            b += c.getId() * 0xC2B2AE3D27D4EB4FL;
        }
        long x = 0L;
        for (final Card c : combat.getAttackersBlockedBy(blocker)) {
            x += c.getId() * 0x165667B19E3779F9L;
        }
        long h = mix(1469598103934665603L, a);
        h = mix(h, b);
        h = mix(h, x);
        h = mix(h, entityKey(combat.getDefenderByAttacker(attacker)));
        return h;
    }

    public static final AtomicLong PAY_FALLBACK = new AtomicLong(), PAY_EXACT = new AtomicLong();
    /** Why a decision's payability table was inexact: pw, no activator, other activator, X amount, off-board copy. */
    static final AtomicLong[] INEXACT_WHY = {new AtomicLong(), new AtomicLong(), new AtomicLong(), new AtomicLong(), new AtomicLong()};
    static final java.util.Map<String, AtomicLong> INEXACT_CARDS = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * The payability environment. Once per decision: for every non-mana activated (or SetState) ability
     * on the battlefield, (card, ability, canPayCost by its controller, and canPlay for Regenerate) --
     * exactly the calls the pair prediction can make. Where computing that speculatively would not be
     * faithful, the decision is marked INEXACT and the raw resource environment is keyed instead:
     * planeswalker abilities (canPayCost rolls MyRandom for them), an ability with no activator or one
     * other than its controller (canPayCost / canRegenerate would set it -- a mutation stock may not
     * make), and amounts that are not plain integers (an X can read hand size or anything else).
     */
    private static long payEnv(Game g, Card blocker, Card attacker, boolean withoutAbilities) {
        final PayTable t = EnumScope.memo(g, "pairPayTable", g, null, () -> new PayTable(g));
        if (t == null) {
            return withoutAbilities ? 0L : resourceEnv(g);
        }
        final long[] v = t.lookup();
        boolean inexact = v[1] != 0;
        // A hypothetical copy (a pumped or LKI combatant) is not on the battlefield, so its own abilities
        // are not in the table: if it has any, key the raw resources.
        if (!inexact && !withoutAbilities && (offBoardWithAbilities(g, blocker) || offBoardWithAbilities(g, attacker))) {
            inexact = true;
            INEXACT_WHY[4].incrementAndGet();
        }
        if (!inexact) {
            PAY_EXACT.incrementAndGet();
            return v[0];
        }
        PAY_FALLBACK.incrementAndGet();
        return withoutAbilities ? v[0] : mix(v[0], resourceEnv(g));
    }

    /**
     * One decision's payability table. The relevant abilities are fixed for the decision (the board
     * does not change inside one), but their ACTIVATORS are not: AI scans re-point them mid-decision,
     * and canPayCost reads the activator. So the answers are memoised per activator fingerprint --
     * recomputed with whatever activator each ability has NOW, exactly the state a stock call would see.
     */
    private static final class PayTable {
        final forge.game.spellability.SpellAbility[] sas;
        final Player[] ctrls;
        final int[] ids;
        final boolean inexactAlways;
        final Map<Long, long[]> byActivators = new HashMap<>();

        PayTable(Game g) {
            final java.util.List<forge.game.spellability.SpellAbility> l = new java.util.ArrayList<>();
            final java.util.List<Player> cl = new java.util.ArrayList<>();
            final java.util.List<Integer> il = new java.util.ArrayList<>();
            boolean inexact = false;
            for (final Player p : g.getPlayers()) {
                for (final Card c : p.getCardsIn(ZoneType.Battlefield)) {
                    for (final forge.game.spellability.SpellAbility sa : c.getAllSpellAbilities()) {
                        if (sa.isManaAbility()
                                || !(sa.isActivatedAbility() || sa.getApi() == forge.game.ability.ApiType.SetState)) {
                            continue;
                        }
                        final int why = sa.isPwAbility() ? 0
                                : !plainAmount(sa, "NumAtt") || !plainAmount(sa, "NumDef") || !plainAmount(sa, "CounterNum") ? 3 : -1;
                        if (why >= 0) {
                            note(why, c, sa);
                            inexact = true;
                            continue;
                        }
                        l.add(sa);
                        cl.add(c.getController());
                        il.add(c.getId());
                    }
                }
            }
            sas = l.toArray(new forge.game.spellability.SpellAbility[0]);
            ctrls = cl.toArray(new Player[0]);
            ids = new int[il.size()];
            for (int k = 0; k < ids.length; k++) {
                ids[k] = il.get(k);
            }
            inexactAlways = inexact;
        }

        synchronized long[] lookup() {
            long af = 1469598103934665603L;
            for (final forge.game.spellability.SpellAbility sa : sas) {
                af = mix(af, entityKey(sa.getActivatingPlayer()));
            }
            long[] v = byActivators.get(af);
            if (v == null) {
                v = compute();
                byActivators.put(af, v);
            }
            return v;
        }

        private long[] compute() {
            long h = 1469598103934665603L;
            boolean inexact = inexactAlways;
            for (int k = 0; k < sas.length; k++) {
                final forge.game.spellability.SpellAbility sa = sas[k];
                final Player act = sa.getActivatingPlayer();
                final boolean regen = sa.getApi() == forge.game.ability.ApiType.Regenerate;
                // canPayCost SETS a null activator; canRegenerate forces the controller. Either is a
                // mutation stock may not make here, so neither is computed speculatively.
                if (act == null || (regen && act != ctrls[k])) {
                    note(act == null ? 1 : 2, null, sa);
                    inexact = true;
                    continue;
                }
                int bits = forge.ai.ComputerUtilCost.canPayCost(sa, ctrls[k], false) ? 1 : 0;
                if (regen && sa.canPlay()) {
                    bits |= 2;
                }
                h = mix(mix(mix(h, ids[k]), sa.getId()), bits);   // the ANSWER, not the activator that produced it
            }
            return new long[]{h, inexact ? 1 : 0};
        }
    }

    private static void note(int why, Card c, forge.game.spellability.SpellAbility sa) {
        INEXACT_WHY[why].incrementAndGet();
        if (PROBE) {
            final Card host = c != null ? c : sa.getHostCard();
            INEXACT_CARDS.computeIfAbsent(why + ":" + (host == null ? "?" : host.getName()) + ":" + sa.getApi(),
                    k -> new AtomicLong()).incrementAndGet();
        }
    }

    private static boolean offBoardWithAbilities(Game g, Card c) {
        if (g.getCardState(c, null) == c && c.isInZone(ZoneType.Battlefield)) {
            return false;
        }
        for (final forge.game.spellability.SpellAbility sa : c.getAllSpellAbilities()) {
            if (sa.isActivatedAbility() && !sa.isManaAbility()) {
                return true;
            }
        }
        return false;
    }

    private static boolean plainAmount(forge.game.spellability.SpellAbility sa, String param) {
        final String x = sa.getParam(param);
        return x == null || org.apache.commons.lang3.StringUtils.isNumeric(x.startsWith("+") || x.startsWith("-") ? x.substring(1) : x);
    }

    /**
     * The EFFECTS environment: what a pair prediction reads from cards other than the two combatants.
     * Once per decision, as three parts (kept apart so the probe can rank them):
     * <ol>
     *   <li>TRAITS -- every battlefield / command card carrying statics, replacement effects or TRIGGERS
     *       (predictPowerBonusOf* scans every card's triggers and its "attacking"/"blocking" statics;
     *       isCombatDamagePrevented reads the replacements): id, state, zone, trait tables, controller;</li>
     *   <li>TAPPED -- the tapped state of those cards, but only where some trait's text mentions
     *       "tapped" (a condition like "as long as ~ is untapped"). Keying every static-bearing
     *       creature's tapped bit invalidated every pair each time they attacked;</li>
     *   <li>BOARD -- when any such trait has an amount that is not a plain integer (an X that counts
     *       creatures, cards in hand...), the whole battlefield's identity, tapped and P/T plus each
     *       player's hand size, since the amount can read any of it.</li>
     * </ol>
     */
    private static long[] effectsEnv(Game g) {
        final long[] v = EnumScope.memo(g, "pairFxEnv", g, null, () -> {
            long traits = 0L, tapped = 0L;
            boolean variable = false;
            final Map<Integer, String> members = PROBE ? new HashMap<>() : null;
            for (final Player p : g.getPlayers()) {
                for (final ZoneType z : ENV_ZONES) {
                    for (final Card c : p.getCardsIn(z)) {
                        final java.util.List<forge.game.CardTraitBase> rel = combatTraits(c);
                        if (rel.isEmpty()) {
                            continue;
                        }
                        traits += c.azEffectsFp() * 0x9E3779B97F4A7C15L;  // no tapped bit: that is part 2
                        if (members != null) {
                            members.put(c.getId(), c.getName() + "|" + c.getCurrentState().getStateName() + "|"
                                    + c.getZone().getZoneType() + "|" + entityKey(c.getController()) + "|"
                                    + c.azEffectsFp() + "|" + rel.stream().map(t -> t.getClass().getSimpleName() + ":"
                                    + (t instanceof forge.game.trigger.Trigger ? ((forge.game.trigger.Trigger) t).getMode()
                                    : t instanceof forge.game.staticability.StaticAbility ? ((forge.game.staticability.StaticAbility) t).getParam("Mode")
                                    : ((forge.game.replacement.ReplacementEffect) t).getMode())).collect(java.util.stream.Collectors.joining(",")));
                        }
                        final int text = traitText(rel);
                        if ((text & 1) != 0) {
                            tapped += (c.getId() * 2L + (c.isTapped() ? 1 : 0)) * 0xC2B2AE3D27D4EB4FL;
                        }
                        variable |= (text & 2) != 0;
                    }
                }
            }
            long board = 0L;
            if (variable) {
                board = mix(mix(board, entityKey(g.getPhaseHandler().getPlayerTurn())),
                        g.getPhaseHandler().getPhase() == null ? -1 : g.getPhaseHandler().getPhase().ordinal());
                for (final Player p : g.getPlayers()) {
                    board = mix(board, p.getCardsIn(ZoneType.Hand).size());
                    long b = 0L;
                    for (final Card c : p.getCardsIn(ZoneType.Battlefield)) {
                        b += mix(mix(mix(c.getId(), c.isTapped() ? 1 : 0), c.getNetPower()), c.getNetToughness())
                                * 0x165667B19E3779F9L;
                    }
                    board = mix(board, b);
                }
            }
            if (members != null) {
                final Map<Integer, String> prev = LAST_MEMBERS.put(g, members);
                if (prev != null && !prev.equals(members)) {
                    for (final Map.Entry<Integer, String> e : members.entrySet()) {
                        final String was = prev.get(e.getKey());
                        final String[] nw = e.getValue().split("[|]");
                        if (was == null) {
                            ENV_DIFF.computeIfAbsent("enter " + nw[0] + " [" + nw[5] + "]", k -> new AtomicLong()).incrementAndGet();
                        } else if (!was.equals(e.getValue())) {
                            final String[] o = was.split("[|]");
                            final String part = !o[1].equals(nw[1]) ? "state" : !o[2].equals(nw[2]) ? "zone"
                                    : !o[3].equals(nw[3]) ? "controller" : !o[5].equals(nw[5]) ? "traitset" : "tables";
                            ENV_DIFF.computeIfAbsent("change(" + part + ") " + nw[0], k -> new AtomicLong()).incrementAndGet();
                        }
                    }
                    for (final Map.Entry<Integer, String> e : prev.entrySet()) {
                        if (!members.containsKey(e.getKey())) {
                            ENV_DIFF.computeIfAbsent("leave " + e.getValue().split("[|]")[0], k -> new AtomicLong()).incrementAndGet();
                        }
                    }
                }
            }
            return new long[]{traits, tapped, variable ? mix(board, 1) : 0L};
        });
        return v == null ? new long[3] : v;
    }

    private static final String[] AMOUNT_PARAMS = {"AddPower", "AddToughness", "NumAtt", "NumDef", "Amount", "CounterNum"};

    private static final java.util.EnumSet<forge.game.trigger.TriggerType> COMBAT_TRIGGERS = java.util.EnumSet.of(
            forge.game.trigger.TriggerType.Attacks, forge.game.trigger.TriggerType.AttackerUnblocked,
            forge.game.trigger.TriggerType.Blocks, forge.game.trigger.TriggerType.AttackerBlocked,
            forge.game.trigger.TriggerType.AttackerBlockedByCreature, forge.game.trigger.TriggerType.DamageDone);

    /**
     * The traits of a third card that a pair prediction can consult -- anything else on it cannot change
     * the answer, so a creature with only an ETB trigger entering play leaves every pair valid:
     * <ul>
     *   <li>triggers of the six modes ComputerUtilCombat.combatTriggerWillTrigger can return true for
     *       (every trigger scan in the pair path goes through it);</li>
     *   <li>statics in any non-Continuous mode (StaticAbilityAssignCombatDamageAsUnblocked, CantRegenerate,
     *       PreventDamage...), and Continuous ones whose Affected names attacking or blocking creatures --
     *       the only Continuous statics predictPowerBonusOf* reads. Every other Continuous static is
     *       already APPLIED to the combatants, so their fingerprints carry it;</li>
     *   <li>every replacement effect except an ETB one (Moved to the battlefield).</li>
     * </ul>
     */
    static java.util.List<forge.game.CardTraitBase> combatTraits(Card c) {
        java.util.List<forge.game.CardTraitBase> out = java.util.Collections.emptyList();
        for (final forge.game.trigger.Trigger t : c.getTriggers()) {
            if (COMBAT_TRIGGERS.contains(t.getMode())) {
                out = add(out, t);
            }
        }
        for (final forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
            if (!st.checkMode(forge.game.staticability.StaticAbilityMode.Continuous)) {
                if (!onlyLegalityModes(st)) {
                    out = add(out, st);
                }
            } else {
                final String aff = st.getParam("Affected");
                if (aff != null && (aff.contains("attacking") || aff.contains("blocking"))) {
                    out = add(out, st);
                }
            }
        }
        for (final forge.game.replacement.ReplacementEffect re : c.getReplacementEffects()) {
            if (re.getMode() == forge.game.replacement.ReplacementType.Moved
                    && "Battlefield".equals(re.getParam("Destination"))) {
                continue;
            }
            out = add(out, re);
        }
        return out;
    }

    /**
     * Static modes that decide who MAY attack or block, what may be cast or played and what it costs --
     * never whether a declared attacker/blocker pair kills. Forge stamps a CantBlockBy static on nearly
     * every creature (evasion is implemented that way), so keeping these made every creature entering
     * play invalidate every pair. Cost changes still reach the key: payEnv's canPayCost applies them.
     */
    private static final java.util.Set<String> LEGALITY_MODES = java.util.Set.of(
            "CantAttackUnless", "CantBlockUnless", "OptionalAttackCost", "OptionalCost", "AlternativeCost",
            "CantBeCast", "CantPlayLand", "CantAttack", "CanAttackDefender", "CantBlock", "CantBlockBy",
            "CanAttackIfHaste", "CanBlockIfReach", "MinMaxBlocker", "BlockTapped", "AttackVigilance", "MustAttack",
            "PlayerMustAttack", "MustBlock", "BlockRestrict", "AttackRestrict", "AttackRequirement", "CastWithFlash",
            "IgnoreLandwalk", "IgnoreLegendRule", "RaiseCost", "ReduceCost", "SetCost");

    private static boolean onlyLegalityModes(forge.game.staticability.StaticAbility st) {
        final String m = st.getParam("Mode");
        if (m == null) {
            return false;
        }
        for (final String one : org.apache.commons.lang3.StringUtils.split(m, ',')) {
            if (!LEGALITY_MODES.contains(one.trim())) {
                return false;
            }
        }
        return true;
    }

    private static java.util.List<forge.game.CardTraitBase> add(java.util.List<forge.game.CardTraitBase> l,
                                                                forge.game.CardTraitBase t) {
        if (l.isEmpty()) {
            l = new java.util.ArrayList<>(4);
        }
        l.add(t);
        return l;
    }

    /** bit 1: some trait mentions "tapped"; bit 2: some trait has a non-integer amount. */
    static int traitText(java.util.List<forge.game.CardTraitBase> traits) {
        int r = 0;
        {
            for (final forge.game.CardTraitBase t : traits) {
                for (final Map.Entry<String, String> e : t.getMapParams().entrySet()) {
                    final String val = e.getValue();
                    if (val != null && val.toLowerCase(java.util.Locale.ROOT).contains("tapped")) {
                        r |= 1;
                    }
                    if (isConditionKey(e.getKey())) {
                        r |= 2;              // requirementsCheck reads the board / phase / turn
                    }
                }
                for (final String a : AMOUNT_PARAMS) {
                    final String val = t.getMapParams().get(a);
                    if (val != null && !isPlainInt(val)) {
                        r |= 2;
                    }
                }
                // A trigger's pump lives on its ability, not the trigger's own params. NOT ensureAbility():
                // that builds the ability on first use, drawing a fresh id from the global counter -- a
                // mutation stock would not make here. Read an existing one, else the Execute SVar's text.
                if (t instanceof forge.game.trigger.Trigger) {
                    final forge.game.spellability.SpellAbility sa = ((forge.game.trigger.Trigger) t).getOverridingAbility();
                    if (sa != null) {
                        for (forge.game.spellability.SpellAbility s = sa; s != null; s = s.getSubAbility()) {
                            for (final String a : AMOUNT_PARAMS) {
                                final String val = s.getParam(a);
                                if (val != null && !isPlainInt(val)) {
                                    r |= 2;
                                }
                            }
                        }
                    } else if (t.hasParam("Execute")) {
                        final String text = t.getSVar(t.getParam("Execute"));
                        if (text != null && amountsVariable(text)) {
                            r |= 2;
                        }
                    }
                }
            }
        }
        return r;
    }

    /** An ability script "DB$ Pump | NumAtt$ +X | ...": does any amount parameter hold a non-integer? */
    private static boolean amountsVariable(String script) {
        for (final String part : org.apache.commons.lang3.StringUtils.split(script, '|')) {
            final int d = part.indexOf('$');
            if (d < 0) {
                continue;
            }
            final String k = part.substring(0, d).trim();
            for (final String a : AMOUNT_PARAMS) {
                if (a.equals(k) && !isPlainInt(part.substring(d + 1).trim())) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Parameters through which a trait's requirements read state beyond the two combatants. */
    static boolean isConditionKey(String k) {
        return k.startsWith("IsPresent") || k.startsWith("Present") || k.startsWith("CheckSVar")
                || k.startsWith("CheckSecondSVar") || k.contains("Compare") || k.startsWith("Condition")
                || k.equals("Phases") || k.contains("PlayerTurn") || k.contains("OpponentTurn")
                || k.startsWith("LifeTotal") || k.equals("Threshold") || k.equals("Metalcraft")
                || k.equals("Hellbent") || k.equals("Delirium") || k.equals("Revolt") || k.equals("Bloodthirst")
                || k.startsWith("ActivatorThisTurn") || k.equals("CheckDefinedPlayer");
    }

    private static boolean isPlainInt(String x) {
        return org.apache.commons.lang3.StringUtils.isNumeric(x.startsWith("+") || x.startsWith("-") ? x.substring(1) : x);
    }

    /** The old name, kept for the attack memo: the effects environment folded to one number. */
    private static long preventionEnv(Game g) {
        final long[] v = effectsEnv(g);
        return mix(mix(v[0], v[1]), v[2]);
    }

    private static final Map<Game, Map<Integer, String>> LAST_MEMBERS = new java.util.concurrent.ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> ENV_DIFF = new java.util.concurrent.ConcurrentHashMap<>();

    private static final ZoneType[] ENV_ZONES = {ZoneType.Battlefield, ZoneType.Command};

    /** Life, mana pool, hand size and untapped permanents per player. Once per decision. */
    private static long resourceEnv(Game g) {
        final Long v = EnumScope.memo(g, "pairResEnv", g, null, () -> {
            long h = 1469598103934665603L;
            for (final Player p : g.getPlayers()) {
                h = mix(h, p.getLife());
                h = mix(h, p.getManaPool().totalMana());
                h = mix(h, p.getCardsIn(ZoneType.Hand).size());
                // Only permanents that can PAY or ACT: mana sources and anything with an activated
                // ability. A vanilla creature tapping to attack changes neither what can be paid nor
                // what can be activated, and hashing it invalidated every ability-considering pair
                // each combat. Once per decision, so the ability lookup is affordable here.
                long u = 0L;
                for (final Card c : p.getCardsIn(ZoneType.Battlefield)) {
                    if (!c.isTapped() && canPayOrAct(c)) {
                        u += c.getId() * 0x9E3779B97F4A7C15L;
                    }
                }
                h = mix(h, u);
            }
            return h;
        });
        return v == null ? 0L : v;
    }

    /**
     * -Daz.pairmemoprobe: COUNTERFACTUAL -- for every lookup whose full key is new, would it have hit had
     * component i been left out of the key? Ranks the components by the hits each one costs.
     */
    static final boolean PROBE = AzFlags.on("pairmemoprobe");
    static final String[] PARTS = {"blockerFp", "attackerFp", "attackerSet", "blockersOfAttacker",
            "attackersBlockedBy", "defender", "envTraits", "envTapped", "envBoard", "payEnv"};
    static final AtomicLong[] CF = new AtomicLong[PARTS.length];
    static final AtomicLong PROBED = new AtomicLong(), PROBE_NEW = new AtomicLong();
    static {
        for (int i = 0; i < CF.length; i++) {
            CF[i] = new AtomicLong();
        }
    }
    private static final java.util.Set<Long> SEEN = java.util.concurrent.ConcurrentHashMap.newKeySet();

    private static long idSum(Iterable<Card> cs, long m) {
        long a = 0L;
        for (final Card c : cs) {
            a += c.getId() * m;
        }
        return a;
    }

    /**
     * A key part naming a player or a card by its id (players and cards in separate ranges), never an identity hash: an
     * identity hash depends on the JVM's allocation history and two objects can share one.
     */
    static long entityKey(Object o) {
        if (o instanceof forge.game.player.Player p) {
            return -1L - p.getId();
        }
        if (o instanceof forge.game.GameEntity e) {
            return e.getId();
        }
        return o == null ? Long.MIN_VALUE : 0x7fffffffL;
    }

    private static void probe(int tag, Player ai, Card blocker, Card attacker, boolean wa, boolean was,
                              Combat combat, Game g) {
        final long base = mix(mix(mix(mix(mix(g.getId(), tag), ai.getId()),
                (wa ? 1 : 0) | (was ? 2 : 0)), attacker.getId()), blocker.getId());
        final long[] now = {blocker.azSemanticFp(), attacker.azSemanticFp(),
                combat == null ? 0 : idSum(combat.getAttackers(), 0x9E3779B97F4A7C15L),
                combat == null ? 0 : idSum(combat.getBlockers(attacker), 0xC2B2AE3D27D4EB4FL),
                combat == null ? 0 : idSum(combat.getAttackersBlockedBy(blocker), 0x165667B19E3779F9L),
                combat == null ? 0 : entityKey(combat.getDefenderByAttacker(attacker)),
                effectsEnv(g)[0], effectsEnv(g)[1], effectsEnv(g)[2], payEnv(g, blocker, attacker, wa)};
        PROBED.incrementAndGet();
        long full = base;
        for (final long v : now) {
            full = mix(full, v);
        }
        final boolean isNew = SEEN.add(full);
        if (isNew) {
            PROBE_NEW.incrementAndGet();
        }
        for (int d = 0; d < now.length; d++) {
            long k = mix(base, 1000 + d);
            for (int i = 0; i < now.length; i++) {
                k = mix(k, i == d ? 0 : now[i]);
            }
            if (!SEEN.add(k) && isNew) {
                CF[d].incrementAndGet();
            }
        }
    }

    private static boolean canPayOrAct(Card c) {
        if (c.isLand() || !c.getManaAbilities().isEmpty()) {
            return true;
        }
        for (final forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
            if (sa.isActivatedAbility()) {
                return true;
            }
        }
        return false;
    }

    public static String report() {
        if (PROBE) {
            final StringBuilder b = new StringBuilder("pairmemo probe (" + PROBED.get() + " calls, " + PROBE_NEW.get()
                    + " with a new full key): would have HIT had this component been dropped:");
            for (int i = 0; i < PARTS.length; i++) {
                b.append(' ').append(PARTS[i]).append('=').append(CF[i].get());
            }
            System.out.println(b);
            System.out.println("pairmemo env member diffs: " + ENV_DIFF.entrySet().stream()
                    .sorted((x, y) -> Long.compare(y.getValue().get(), x.getValue().get())).limit(25)
                    .map(e -> e.getKey() + "=" + e.getValue()).collect(java.util.stream.Collectors.joining("; ")));
            System.out.println("pairmemo inexact causes: pw=" + INEXACT_WHY[0] + " noActivator=" + INEXACT_WHY[1]
                    + " otherActivator=" + INEXACT_WHY[2] + " xAmount=" + INEXACT_WHY[3] + " offBoardCopy=" + INEXACT_WHY[4]
                    + " | top: " + INEXACT_CARDS.entrySet().stream().sorted((x, y) -> Long.compare(y.getValue().get(), x.getValue().get()))
                    .limit(12).map(e -> e.getKey() + "=" + e.getValue()).collect(java.util.stream.Collectors.joining(", ")));
        }
        return String.format("pairmemo: %d hits, %d misses, %d bypassed (payability key exact %d, raw-resource fallback %d)%s",
                HITS.get(), MISSES.get(), BYPASS.get(), PAY_EXACT.get(), PAY_FALLBACK.get(), !AUDIT ? "" : String.format(" | audit: %d re-checked, %d STALE, %d draw-count diffs",
                        AUDITED.get(), STALE.get(), DRAWS_DIFFER.get()));
    }

    /** Drop every entry. LeakProbe bisection, and generation-end teardown in serve mode. */
    public static void azClear() {
        STORE.clear();
        LAST_MEMBERS.clear();
    }
}
