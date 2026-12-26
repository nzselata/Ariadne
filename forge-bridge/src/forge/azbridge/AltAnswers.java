package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.phase.PhaseHandler;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.spellability.TargetRestrictions;
import forge.game.zone.ZoneType;

/**
 * *** THE OTHER ANSWERS IN OUR HAND TO WHAT A CANDIDATE AIMS AT. *** Three EXTRA candidate columns
 * (CandidateFeatures.ALT_NAMES) on a targeted spell or ability option whose target is an opponent's card (their spell on
 * the stack, or their permanent):
 *
 * <ul>
 * <li>{@code alt_answers_now}: other cards in our hand that ANSWER the same object now (see {@link #answers}) and can be
 *     cast now (instant speed, or our main phase with the stack empty) with our untapped lands;</li>
 * <li>{@code alt_answers_after_pay}: of those, the ones still affordable once this candidate's mana is paid;</li>
 * <li>{@code alt_answers_on_resolve}: when the target is a PERMANENT spell on the stack, other cards in our hand that
 *     answer that card once it resolves.</li>
 * </ul>
 *
 * Each is a count capped at 3, divided by 3. *** AN ANSWER REMOVES THE OBJECT; BEING ABLE TO TARGET IT IS NOT ENOUGH. ***
 * Counted by legal targeting alone, -3/-3 aimed at a 4/5 was "another answer" to it, which is noise in exactly the
 * comparison these columns exist for. Recognised by the effect's kind and amount against the target, never by card
 * name. The hand holds these cards already, but whether a card in hand answers THIS object is a rules question over two
 * cards' texts, and across zones (a creature spell now, a creature later) one the net would learn from outcomes alone.
 * A charm's modes are not read (they are not in the ability chain), so a charm never counts as another answer.
 *
 * <p>Deterministic in the game state, so a rollout replay reproduces it. Only our own hand is read.
 * The count is mana by land count, colours ignored: a hint about the choice, not a payability rule.
 */
final class AltAnswers {
    private AltAnswers() {
    }

    static final int CAP = 3;
    static final java.util.concurrent.atomic.AtomicLong SET = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FAILED = new java.util.concurrent.atomic.AtomicLong();
    /** The first few failure messages, for the readout: a failed check counts the card as no answer. */
    private static final java.util.Set<String> FAIL_SAMPLES = java.util.concurrent.ConcurrentHashMap.newKeySet();

    private static void failed(RuntimeException e, Card c) {
        FAILED.incrementAndGet();
        if (FAIL_SAMPLES.size() < 6) {
            FAIL_SAMPLES.add((c == null ? "?" : c.getName()) + ": " + e);
        }
    }

    static String report() {
        return String.format("ALT ANSWERS: %,d targeted candidates with another answer in hand, "
                + "%,d targeting checks failed | answer breadth: %,d computed, %,d estimated cards with no card "
                + "template | threat columns on %,d opponent cards | %,d printed-card answers computed%s%n",
                SET.get(), FAILED.get(), BREADTH.get(), TEMPLATE_MISSING.get(), THREAT.get(), PRINTED_ASKED.get(),
                FAIL_SAMPLES.isEmpty() ? "" : " | failures e.g. " + FAIL_SAMPLES);
    }

    /** The opponent estimate of the decision being scored (ZoneEncode.oppPool), set by NetAgent after the encode. */
    static final ThreadLocal<java.util.Map<String, Double>> POOL = new ThreadLocal<>();
    static final java.util.concurrent.atomic.AtomicLong BREADTH = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TEMPLATE_MISSING = new java.util.concurrent.atomic.AtomicLong();
    /**
     * Template cards by name, per thread, for the game being played: built once per game, only read (types, mana value,
     * toughness, keywords). *** IN THE GAME, BUT OUTSIDE IT. *** A card built with no game breaks Forge's property
     * checks that read the game (combat), and every such failure read as "no answer"; one built the ordinary way takes
     * the game's next card id and changes the game it measures. So each is built against this game with its own id,
     * below every id the game hands out, and is never put in a zone.
     */
    private static final ThreadLocal<Object[]> TEMPLATES = ThreadLocal.withInitial(() -> new Object[2]);
    private static final java.util.concurrent.atomic.AtomicInteger TEMPLATE_ID = new java.util.concurrent.atomic.AtomicInteger(-1_000_000);

    /**
     * One breadth per spell PER DECISION. *** CLEARED AT EVERY DECISION, NOT KEYED ON THE ESTIMATE. *** The estimator
     * hands back one map object for equal inputs across decisions and games, and a damage amount is read live, so a
     * memo that outlived its decision would make a value depend on what the thread played before -- and a rollout
     * replay, on another thread, would then see a different feature than its base game.
     */
    private static final ThreadLocal<java.util.IdentityHashMap<SpellAbility, Float>> BREADTH_MEMO =
            ThreadLocal.withInitial(java.util.IdentityHashMap::new);

    /** Whose estimate POOL is: a candidate of any other player reads no breadth from it. */
    private static final ThreadLocal<Player> POOL_OWNER = new ThreadLocal<>();

    /** A decision of {@code owner}'s is being scored under this estimate of their opponent (null: none). */
    static void newDecision(java.util.Map<String, Double> pool, Player owner) {
        POOL.set(pool);
        POOL_OWNER.set(owner);
        BREADTH_MEMO.get().clear();
    }

    @SuppressWarnings("unchecked")
    private static Card template(String name, Player owner) {
        final Object[] slot = TEMPLATES.get();
        final forge.game.Game g = owner.getGame();
        if (slot[0] != g) {
            slot[0] = g;
            slot[1] = new java.util.HashMap<String, Card>();
        }
        final java.util.Map<String, Card> m = (java.util.Map<String, Card>) slot[1];
        if (m.containsKey(name)) {
            return m.get(name);
        }
        Card c = null;
        try {
            c = CardTemplates.build(name, owner, TEMPLATE_ID.decrementAndGet());
        } catch (RuntimeException e) {
            Failures.fail("AltAnswers.template", e);
            c = null;
        }
        if (c == null) {
            TEMPLATE_MISSING.incrementAndGet();
        }
        m.put(name, c);
        return c;
    }

    /**
     * answer_breadth: of the opponent's estimated unseen NONLAND cards (expected copies, the estimate this decision
     * encoded), the share this candidate's own targeting effect answers ({@link #answers}): a counter, any spell it may
     * target; removal, any permanent it may target and removes. Of two answers to one object, the less general one has
     * the smaller breadth, measured against what THIS opponent has left, so it changes with their deck.
     * 0 when the candidate does not target or there is no estimate.
     */
    private static Player opponentOf(Player me) {
        for (Player p : me.getGame().getPlayers()) {
            if (!p.equals(me)) {
                return p;
            }
        }
        return null;
    }

    static float breadth(SpellAbility sa) {
        final java.util.Map<String, Double> pool = POOL.get();
        if (sa == null || pool == null || pool.isEmpty() || sa.getHostCard() == null) {
            return 0f;
        }
        final Float memo = BREADTH_MEMO.get().get(sa);
        if (memo != null) {
            return memo;
        }
        float out = 0f;
        final SpellAbility x = targeting(sa);
        final Player me = sa.getHostCard().getController();
        final Player them = me == null ? null : opponentOf(me);
        if (x != null && me != null && them != null && me.equals(POOL_OWNER.get())) {
            final TargetRestrictions tr = x.getTargetRestrictions();
            final boolean counters = tr.getZone() != null && tr.getZone().contains(ZoneType.Stack);
            double tot = 0.0;
            double hit = 0.0;
            for (java.util.Map.Entry<String, Double> e : pool.entrySet()) {
                final Card t = template(e.getKey(), them);
                if (t == null || t.isLand()) {
                    continue;
                }
                tot += e.getValue();
                if (answersPrinted(x, t, me, counters)) {
                    hit += e.getValue();
                }
            }
            out = tot > 0.0 ? (float) (hit / tot) : 0f;
            BREADTH.incrementAndGet();
        }
        BREADTH_MEMO.get().put(sa, out);
        return out;
    }

    /**
     * The share of the opponent's estimated unseen nonland cards that have a colour in {@code colourMask}, read from the
     * decision's estimate (POOL), so protection named before the threat is cast is named against what is coming.
     */
    static float colourShare(Player me, int colourMask) {
        final java.util.Map<String, Double> pool = POOL.get();
        if (me == null || pool == null || pool.isEmpty() || !me.equals(POOL_OWNER.get())) {
            return 0f;
        }
        final Player them = opponentOf(me);
        if (them == null) {
            return 0f;
        }
        double tot = 0.0;
        double hit = 0.0;
        for (java.util.Map.Entry<String, Double> e : pool.entrySet()) {
            final Card t = template(e.getKey(), them);
            if (t == null || t.isLand()) {
                continue;
            }
            tot += e.getValue();
            if ((t.getColor().getColor() & colourMask) != 0) {
                hit += e.getValue();
            }
        }
        return tot > 0.0 ? (float) (hit / tot) : 0f;
    }

    private static int manaCost(SpellAbility sa) {
        final forge.game.cost.Cost c = sa.getPayCosts();
        return c == null || c.getTotalMana() == null ? 0 : Math.max(0, c.getTotalMana().getCMC());
    }

    /** The first ability in the chain that targets: the one whose restrictions say what the card may aim at. */
    /** The targeting part of {@code sa} (itself or a sub-ability), or null. */
    static SpellAbility targetingOf(SpellAbility sa) {
        return targeting(sa);
    }

    private static SpellAbility targeting(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.usesTargeting() && x.getTargetRestrictions() != null) {
                return x;
            }
        }
        return null;
    }

    /**
     * Does targeting ability {@code x} take {@code target} out of the game? On the stack ({@code asSpell}): it counters
     * it. Otherwise: it destroys it (not indestructible), deals damage covering its toughness left, shrinks its toughness
     * to 0 (a -N/-N spell or aura, indestructible or not), or exiles it or puts it into the library or graveyard from the
     * battlefield. A bounce, a tap or a smaller -N/-N is not an answer. For a permanent spell judged "once it resolves",
     * the card's own toughness stands in for the permanent's.
     */
    static boolean answers(SpellAbility x, Card target, boolean asSpell) {
        if (removes(x, target, asSpell)) {
            return true;
        }
        // *** THE REMOVAL CAN BE A LATER STEP ON THE SAME TARGETS. *** Silence the Believers targets with a Pump and
        // exiles in its ChangeZoneAll sub-ability ("the targeted"): reading only the targeting step missed it.
        for (SpellAbility sub = x.getSubAbility(); sub != null; sub = sub.getSubAbility()) {
            if (onTargets(sub) && removes(sub, target, asSpell)) {
                return true;
            }
        }
        return false;
    }

    /** Does this step act on the chain's targets ("Defined$ Targeted", or a ChangeType naming them)? */
    private static boolean onTargets(SpellAbility sub) {
        final String d = sub.getParam("Defined");
        final String t = sub.getParam("ChangeType");
        return (d != null && (d.contains("Targeted") || d.contains("Remembered")))
                || (t != null && (t.contains("Targeted") || t.contains("IsRemembered")));
    }

    private static boolean removes(SpellAbility x, Card target, boolean asSpell) {
        final forge.game.ability.ApiType api = x.getApi();
        if (api == null) {
            return false;
        }
        if (asSpell) {
            return api == forge.game.ability.ApiType.Counter;
        }
        final int tl = target.getNetToughness() - target.getDamage();
        final boolean ind = target.hasKeyword(forge.game.keyword.Keyword.INDESTRUCTIBLE);
        final Card host = x.getHostCard();
        switch (api) {
            case Destroy:
            case DestroyAll:
                return !ind;
            case DealDamage: {
                final int dmg = CandidateFeatures.liveAmount(host, x.getParam("NumDmg"), x);
                return !ind && dmg > 0 && dmg >= tl;
            }
            case Pump: {
                final int dd = CandidateFeatures.liveAmount(host, x.getParam("NumDef"), x);
                return dd < 0 && tl + dd <= 0;
            }
            case Attach: {
                final int[] d = CandidateFeatures.attachDelta(x);
                return d[1] < 0 && tl + d[1] <= 0;
            }
            case ChangeZone:
            case ChangeZoneAll: {
                final String origin = x.getParam("Origin");
                final String dest = x.getParam("Destination");
                return (origin == null || origin.contains("Battlefield")) && dest != null
                        && (dest.equals("Exile") || dest.equals("Library") || dest.equals("Graveyard"));
            }
            default:
                return false;
        }
    }

    static final java.util.concurrent.atomic.AtomicLong THREAT = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Whether an effect answers a card as printed is asked every time: the target restrictions can read the target's
     * relation to the chooser and to the host (who controls it, a shared colour, an X), which no key of names holds.
     */
    static final java.util.concurrent.atomic.AtomicLong PRINTED_ASKED = new java.util.concurrent.atomic.AtomicLong();

    /** {@code t} (as printed) is a legal target of {@code x} and {@code x} answers it. */
    static boolean answersPrinted(SpellAbility x, Card t, Player chooser, boolean counters) {
        PRINTED_ASKED.incrementAndGet();
        boolean r;
        try {
            final String[] valid = x.getTargetRestrictions().getValidTgts();
            final boolean legal = valid == null || t.isValid(valid, chooser, x.getHostCard(), x);
            r = legal && (counters ? answers(x, t, true) : t.isPermanent() && answers(x, t, false));
        } catch (RuntimeException e) {
            Failures.fail("AltAnswers.answersPrinted", e);
            failed(e, t);
            r = false;
        }
        return r;
    }
    /** One threat per target card per option build: every candidate aimed at it shares it. */
    private static final ThreadLocal<java.util.IdentityHashMap<Card, float[]>> THREAT_MEMO =
            ThreadLocal.withInitial(java.util.IdentityHashMap::new);

    /** A spell decision's options are being built: targets are read afresh. */
    static void newOptions() {
        THREAT_MEMO.get().clear();
    }

    /** {@link #threat} for the target of one of our options, when it is the opponent's card (their spell on the stack,
     *  their permanent); null for our own. */
    static float[] threatOfTarget(Player me, Card target) {
        if (me == null || target == null) {
            return null;
        }
        final SpellAbility onStack = target.isInZone(ZoneType.Stack) && target.getGame() != null
                ? stackSpellOf(target) : null;
        final boolean theirs = onStack != null ? !me.equals(onStack.getActivatingPlayer()) : !me.equals(target.getController());
        if (!theirs) {
            return null;
        }
        // the maintained sums (Threats), not a walk of our hand, library and battlefield per target
        return THREAT_MEMO.get().computeIfAbsent(target, t -> Threats.threat(me, t));
    }

    private static SpellAbility stackSpellOf(Card c) {
        for (SpellAbilityStackInstance si : c.getGame().getStack()) {
            final SpellAbility t = si.getSpellAbility();
            if (t != null && c.equals(t.getHostCard())) {
                return t;
            }
        }
        return null;
    }

    /**
     * CandidateFeatures.THREAT_NAMES for an opponent's card {@code theirs}: {threat_to_hand, threat_to_deck,
     * our_answers_in_hand, our_answers_in_deck}. The threats are the shares of our own nonland cards that its targeting
     * effect answers ({@link #answers}) -- in our hand, and in our library (our own deck, which we know) and battlefield
     * -- a counter answering every spell of ours it may counter, removal every permanent of ours it may target and
     * removes. Our answers to it: a permanent once it resolves, an instant or sorcery only by countering it; in hand a
     * count (capped at 3, /3), in the library the share of its cards.
     */
    static float[] threat(Player me, Card theirs) {
        if (me == null || theirs == null) {
            return null;
        }
        final Player them = theirs.getOwner();
        double tot = 0.0, hit = 0.0, totH = 0.0, hitH = 0.0;
        for (SpellAbility s : theirs.getSpells()) {
            final SpellAbility x = targeting(s);
            if (x == null) {
                continue;
            }
            try {
                s.setActivatingPlayer(them);
                x.setActivatingPlayer(them);
                final TargetRestrictions tr = x.getTargetRestrictions();
                final boolean counters = tr.getZone() != null && tr.getZone().contains(ZoneType.Stack);
                final String[] valid = tr.getValidTgts();
                tot = hit = totH = hitH = 0.0;
                for (ZoneType z : new ZoneType[]{ZoneType.Hand, ZoneType.Library, ZoneType.Battlefield}) {
                    final boolean inHand = z == ZoneType.Hand;
                    for (Card c : me.getCardsIn(z)) {
                        if (c.isLand()) {
                            continue;
                        }
                        if (inHand) {
                            totH += 1.0;
                        } else {
                            tot += 1.0;
                        }
                        if (z == ZoneType.Battlefield && counters) {
                            continue;                // what is already on the battlefield cannot be countered
                        }
                        final boolean ans = z == ZoneType.Battlefield
                                ? (valid == null || c.isValid(valid, them, theirs, x))
                                  && (counters ? answers(x, c, true) : c.isPermanent() && answers(x, c, false))
                                : answersPrinted(x, c, them, counters);
                        if (ans) {
                            if (inHand) {
                                hitH += 1.0;
                            } else {
                                hit += 1.0;
                            }
                        }
                    }
                }
                if (hit + hitH > 0) {
                    break;                           // the card's first ability that answers anything
                }
            } catch (RuntimeException e) {
                Failures.fail("AltAnswers.threat", e);
                FAILED.incrementAndGet();
            }
        }
        int ours = 0;
        int libAns = 0;
        final int libN = me.getCardsIn(ZoneType.Library).size();
        for (ZoneType z : new ZoneType[]{ZoneType.Hand, ZoneType.Library}) {
          for (Card c : me.getCardsIn(z)) {
            for (SpellAbility s : c.getSpells()) {
                final SpellAbility x = targeting(s);
                if (x == null) {
                    continue;
                }
                try {
                    s.setActivatingPlayer(me);
                    x.setActivatingPlayer(me);
                    final TargetRestrictions tr = x.getTargetRestrictions();
                    final String[] valid = tr.getValidTgts();
                    final boolean zoneOk = theirs.isPermanent()
                            ? tr.getZone() == null || tr.getZone().contains(ZoneType.Battlefield)
                            : tr.getZone() != null && tr.getZone().contains(ZoneType.Stack);
                    final boolean ok = zoneOk && (theirs.isInZone(ZoneType.Battlefield)
                            ? (valid == null || theirs.isValid(valid, me, c, x)) && answers(x, theirs, false)
                            : answersPrinted(x, theirs, me, !theirs.isPermanent()));
                    if (ok) {
                        if (z == ZoneType.Hand) {
                            ours++;
                        } else {
                            libAns++;
                        }
                        break;
                    }
                } catch (RuntimeException e) {
                    Failures.fail("AltAnswers.threat.ability", e);
                    failed(e, s.getHostCard());
                }
            }
          }
        }
        THREAT.incrementAndGet();
        return new float[]{totH > 0 ? (float) (hitH / totH) : 0f, tot > 0 ? (float) (hit / tot) : 0f,
                Math.min(ours, CAP) / (float) CAP, libN > 0 ? (float) libAns / libN : 0f};
    }

    /** The values for a candidate {@code sa} aimed at {@code target}, or null when there is nothing to say. */
    static float[] of(Player me, SpellAbility sa, Card target) {
        if (me == null || sa == null || target == null || sa.getHostCard() == null) {
            return null;
        }
        final Game g = me.getGame();
        if (g == null) {
            return null;
        }
        final Card self = sa.getHostCard();
        SpellAbility onStack = null;
        if (target.isInZone(ZoneType.Stack)) {
            for (SpellAbilityStackInstance si : g.getStack()) {
                final SpellAbility t = si.getSpellAbility();
                if (t != null && target.equals(t.getHostCard())) {
                    onStack = t;
                    break;
                }
            }
        }
        // Only THEIR objects: "another answer" to our own creature is removal that could legally target it, which says
        // nothing about the choice a pump or an aura makes.
        if (onStack != null ? me.equals(onStack.getActivatingPlayer()) : me.equals(target.getController())) {
            return null;
        }
        final boolean permanentSpell = onStack != null && target.isPermanent();
        final PhaseHandler ph = g.getPhaseHandler();
        final boolean sorceryWindow = ph != null && me.equals(ph.getPlayerTurn()) && ph.getPhase() != null
                && ph.getPhase().isMain() && g.getStack().isEmpty();
        final int mana = CombatSolver.untappedLands(me);
        final int left = mana - manaCost(sa);
        int now = 0;
        int after = 0;
        int onResolve = 0;
        for (Card c : me.getCardsIn(ZoneType.Hand)) {
            if (c.equals(self)) {
                continue;
            }
            int costNow = Integer.MAX_VALUE;
            boolean later = false;
            for (SpellAbility s : c.getSpells()) {
                final SpellAbility x = targeting(s);
                if (x == null) {
                    continue;
                }
                try {
                    s.setActivatingPlayer(me);
                    x.setActivatingPlayer(me);
                    final TargetRestrictions tr = x.getTargetRestrictions();
                    final boolean timing = HoldOptions.instantSpeed(s, me) || sorceryWindow;
                    if (onStack != null) {
                        if (timing && tr.getZone() != null && tr.getZone().contains(ZoneType.Stack)
                                && x.canTargetSpellAbility(onStack) && answers(x, target, true)) {
                            costNow = Math.min(costNow, manaCost(s));
                        }
                        if (permanentSpell && (tr.getZone() == null || tr.getZone().contains(ZoneType.Battlefield))
                                && tr.getValidTgts() != null && target.isValid(tr.getValidTgts(), me, c, x)
                                && answers(x, target, false)) {
                            later = true;
                        }
                    } else if (timing && x.canTarget(target) && answers(x, target, false)) {
                        costNow = Math.min(costNow, manaCost(s));
                    }
                } catch (RuntimeException e) {
                    Failures.fail("AltAnswers.of", e);
                    failed(e, s.getHostCard());
                }
            }
            if (costNow <= mana) {
                now++;
                if (costNow <= left) {
                    after++;
                }
            }
            if (later) {
                onResolve++;
            }
        }
        if (now == 0 && onResolve == 0) {
            return null;
        }
        SET.incrementAndGet();
        return new float[]{Math.min(now, CAP) / (float) CAP, Math.min(after, CAP) / (float) CAP,
                Math.min(onResolve, CAP) / (float) CAP};
    }
}
