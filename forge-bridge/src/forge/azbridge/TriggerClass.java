package forge.azbridge;

import forge.game.card.Card;
import forge.game.trigger.Trigger;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Which combat triggers the solver's overlay can carry itself instead of sending the outcome to the
 * engine, decided by WHAT THE TRIGGER DOES (its mode and its effect chain as Forge parses them), never by card name.
 *
 * <h2>Classes</h2>
 * <ul>
 *   <li>NONE: every effect in the chain changes nothing the encoder reads -- revealing or looking at cards, scry. Hidden
 *       cards a copy reveals are encoded as means, and library order is never encoded, so the rolled board and the
 *       overlay's are the same board.</li>
 *   <li>MODEL: every effect is a fixed change the overlay already represents -- a fixed life gain or loss for the
 *       trigger's controller or its opponent, and fixed +1/+1 counters on the trigger's own card. Counters only from a
 *       trigger that fires after combat damage (a counter before damage changes who dies, which the overlay's damage
 *       step does not take); life from any trigger, since life alters no combat arithmetic.</li>
 *   <li>MODEL, damage to its controller: "whenever this is dealt damage, it deals that much damage to you" (the
 *       DamageYou effect). The amount is the damage that lands on the card in this outcome, which
 *       the caller reads off the combat's own prediction; a life change, so it alters no combat arithmetic.</li>
 *   <li>MODEL, the attacker's own attack pump: "whenever CARDNAME attacks, it gets +N/+0", N fixed or a count of the
 *       other attacking creatures of a kind (the AttackPump effect). It resolves before blocks, so
 *       the caller predicts that attacker's combat (its bands, its unblocked damage) with the pump on it.</li>
 *   <li>ENGINE: anything else, and any trigger or effect with a choice, a condition, a cost or a variable amount.</li>
 * </ul>
 * The caller decides what the outcome needs: an ENGINE trigger still sends it to the roll-forward.
 */
public final class TriggerClass {
    /** -Daz.trigclassaudit: modelled outcomes are still rolled, and rolled minus overlay is recorded per class. */
    public static final boolean AUDIT = AzFlags.on("trigclassaudit");
    private static final java.util.Set<String> PUMP_PARAMS = java.util.Set.of("Defined", "NumAtt", "NumDef",
            "StackDescription", "SpellDescription");

    public enum Kind { NONE, MODEL, ENGINE }

    /** One modelled effect. who: 0 = the trigger's controller, 1 = its opponent; self: counters on the host. */
    public record Effect(String api, int who, int amount) {
    }

    public record Result(Kind kind, List<Effect> effects, String label) {
    }

    public static final AtomicLong NONE_SKIPPED = new AtomicLong();
    public static final AtomicLong MODELLED = new AtomicLong();
    public static final Map<String, AtomicLong> BY_LABEL = new ConcurrentHashMap<>();

    private static final Pattern API = Pattern.compile("^\\s*(?:DB|AB|SP)\\$\\s*(\\w+)");
    private static final Pattern PARAM = Pattern.compile("(\\w+)\\$\\s*([^|]*)");
    private static final java.util.Set<String> NO_EFFECT = java.util.Set.of(
            "Reveal", "RevealHand", "Peek", "PeekAndReveal", "LookAt", "Scry",
            // a surveil's mill is a choice the overlay does not make: the card stays on the library
            "Surveil");
    /** Trigger or effect parameters that make the outcome depend on a choice, a condition or a payment. */
    private static final java.util.Set<String> UNSAFE = java.util.Set.of(
            "OptionalDecider", "Optional", "UnlessCost", "UnlessPayer", "CheckSVar", "IsPresent", "Condition",
            "ConditionCheckSVar", "ConditionPresent", "ConditionDefined", "ConditionCompare", "TargetType", "ValidTgts",
            "TgtPrompt", "TargetMin", "TargetMax", "RememberObjects", "ChoiceTitle", "Choices");
    /** Modes that fire after combat damage is dealt: a counter from one of these cannot change this combat's deaths. */
    private static final java.util.Set<String> POST_DAMAGE = java.util.Set.of(
            "DamageDone", "DamageDoneOnce", "DamageAll", "DamageDealtOnce", "ChangesZone", "ChangesZoneAll");

    private TriggerClass() {
    }

    /** Never throws: an unreadable trigger is ENGINE. */
    public static Result classify(Card host, Trigger t) {
        try {
            return classify0(host, t);
        } catch (RuntimeException e) {
            Failures.fail("TriggerClass.classify", e);
            return new Result(Kind.ENGINE, List.of(), "unreadable");
        }
    }

    private static Result classify0(Card host, Trigger t) {
        final String mode0 = t.getMode() == null ? "" : t.getMode().name();
        try {
            final String vc = t.getParam("ValidCard");
            if (mode0.startsWith("ChangesZone") && vc != null && vc.startsWith("Card.Self+")
                    && !t.matchesValidParam("ValidCard", host)) {
                // its own condition on the card ("if it wasn't a Demon", "if it had a revival counter") is false now
                return new Result(Kind.NONE, List.of(), mode0 + " (its card does not qualify)");
            }
        } catch (RuntimeException e) {
            return new Result(Kind.ENGINE, List.of(), "unreadable ValidCard");
        }
        final String exec0 = t.hasParam("Execute") ? host.getSVar(t.getParam("Execute")) : null;
        if (exec0 != null && laterPhaseOnly(exec0)) {
            // a delayed trigger for a later step (the next end step): nothing changes on the board combat leaves
            return new Result(Kind.NONE, List.of(), mode0 + ":DelayedTrigger (later phase)");
        }
        final Integer back = returnsSelf(host, t, exec0);
        if (back != null) {
            return new Result(Kind.MODEL, List.of(new Effect("ReturnSelf", 0, back)), mode0 + ":ChangeZone (returns)");
        }
        if (attackPump(host, t) != null || targetedAttackPump(host, t) != null) {
            return new Result(Kind.MODEL, List.of(new Effect("AttackPump", 0, 0)), mode0 + ":AttackPump");
        }
        for (String p : UNSAFE) {
            if (t.hasParam(p) && !("OptionalDecider".equals(p) && mayDraw(host, t))) {
                return new Result(Kind.ENGINE, List.of(), "trigger " + p);
            }
        }
        final String mode = t.getMode() == null ? "" : t.getMode().name();
        final boolean postDamage = POST_DAMAGE.contains(mode);
        String name = t.getParam("Execute");
        if (name == null) {
            return new Result(Kind.ENGINE, List.of(), "no Execute");
        }
        final List<Effect> effects = new ArrayList<>();
        final StringBuilder label = new StringBuilder(mode).append(':');
        boolean anyModel = false;
        for (int hop = 0; name != null; hop++) {
            if (hop >= 6) {
                return new Result(Kind.ENGINE, List.of(), "long chain");
            }
            final String sv = host.getSVar(name);
            if (sv == null || sv.isEmpty()) {
                return new Result(Kind.ENGINE, List.of(), "missing SVar");
            }
            final Matcher am = API.matcher(sv);
            if (!am.find()) {
                return new Result(Kind.ENGINE, List.of(), "no API");
            }
            final String api = am.group(1);
            final Map<String, String> params = new java.util.HashMap<>();
            final Matcher pm = PARAM.matcher(sv);
            while (pm.find()) {
                params.put(pm.group(1), pm.group(2).trim());
            }
            for (String p : UNSAFE) {
                if (params.containsKey(p)) {
                    return new Result(Kind.ENGINE, List.of(), api + " " + p);
                }
            }
            label.append(hop == 0 ? "" : ">").append(api);
            if (NO_EFFECT.contains(api)) {
                // nothing the encoder reads
            } else if ("GainLife".equals(api) || "LoseLife".equals(api)) {
                final Integer n = fixedInt(params.get("LifeAmount"));
                final int who = player(params.get("Defined"), "GainLife".equals(api));
                if (n == null && who >= 0 && hop == 0 && mode.startsWith("Attacks")
                        && attackingSpec(host, params.get("LifeAmount")) != null) {
                    // "for each attacking [creature] you control": a count of the attack the outcome is of
                    effects.add(new Effect(api + "Attacking", who, "GainLife".equals(api) ? 1 : -1));
                    anyModel = true;
                    label.append("(attacking)");
                    final Matcher sm0 = Pattern.compile("SubAbility\\$\\s*(\\w+)").matcher(sv);
                    name = sm0.find() ? sm0.group(1) : null;
                    continue;
                }
                if (n == null || who < 0) {
                    return new Result(Kind.ENGINE, List.of(), label + " (variable)");
                }
                effects.add(new Effect(api, who, "GainLife".equals(api) ? n : -n));
                anyModel = true;
            } else if (hop == 0 && attackPump(host, t) != null) {
                effects.add(new Effect("AttackPump", 0, 0));
                anyModel = true;
            } else if (hop == 0 && "DealDamage".equals(api) && damageYou(host, t, params)) {
                effects.add(new Effect("DamageYou", 0, 0));
                anyModel = true;
            } else if ("Draw".equals(api) && drawCount(params) != null) {
                // the trigger's controller draws: a placeholder card of their library's mean (CombatSolver.drawOnto)
                effects.add(new Effect("Draw", 0, drawCount(params)));
                anyModel = true;
            } else if ("Token".equals(api) && plainToken(params) != null) {
                // a fixed number of one token, for the trigger's controller: it enters after combat damage
                effects.add(new Effect("Token:" + params.get("TokenScript"), 0, plainToken(params)));
                anyModel = true;
            } else if ("PutCounter".equals(api)) {
                final Integer n = fixedInt(params.getOrDefault("CounterNum", "1"));
                final String type = params.get("CounterType");
                final String def = params.get("Defined");
                if (!postDamage || n == null || !"P1P1".equals(type) || !(def == null || "Self".equals(def))) {
                    return new Result(Kind.ENGINE, List.of(), label + " (not a fixed post-damage +1/+1 on itself)");
                }
                effects.add(new Effect(api, 0, n));
                anyModel = true;
            } else {
                return new Result(Kind.ENGINE, List.of(), label.toString());
            }
            final Matcher sm = Pattern.compile("SubAbility\\$\\s*(\\w+)").matcher(sv);
            name = sm.find() ? sm.group(1) : null;
        }
        return new Result(anyModel ? Kind.MODEL : Kind.NONE, effects, label.toString());
    }

    /**
     * *** A BOARD WATCHER THE OVERLAY CARRIES INSTEAD OF THE ENGINE. *** Read off the script like {@link #classify}, by
     * what the trigger does, never by card name; one effect, no condition, choice, cost or variable amount:
     * <ul>
     *   <li>a death draw: "whenever [a creature it names] dies, draw N" -- {@code Draw} for the trigger's controller;</li>
     *   <li>a death dig for a creature: "you may reveal until a creature card, put it into your hand, the rest on the
     *       bottom" ({@code DigUntil}, Valid Creature, to hand, the rest to the library) -- a creature card drawn. The
     *       "may" is always taken: a card into hand and the rest under the library, whose order is never encoded;</li>
     *   <li>a life-gain counter: "whenever you gain life, put N +1/+1 counters on this" -- per gain event, after damage;</li>
     *   <li>a life-gain effect the encoder does not read: a scry, a look, a surveil. A surveil's mill is a choice the
     *       overlay does not make: the card stays where it is.</li>
     * </ul>
     * Null for anything else: that watcher still sends the outcome to the engine.
     */
    public static Result watcherCarry(Card host, Trigger t) {
        try {
            return watcherCarry0(host, t);
        } catch (RuntimeException e) {
            Failures.fail("TriggerClass.watcherCarry", e);
            return null;
        }
    }

    private static Result watcherCarry0(Card host, Trigger t) {
        final String mode = t.getMode() == null ? "" : t.getMode().name();
        final boolean death = "ChangesZone".equals(mode) && String.valueOf(t.getParam("Origin")).contains("Battlefield")
                && String.valueOf(t.getParam("Destination")).contains("Graveyard");
        final boolean gain = "LifeGained".equals(mode) && "You".equals(t.getParam("ValidPlayer"));
        final boolean counter = mode.startsWith("CounterAdded") && "P1P1".equals(t.getParam("CounterType"))
                && t.getParam("ValidCard") != null && t.getParam("ValidCard").contains("Other");
        final boolean hit = "DamageDone".equals(mode) && "True".equals(t.getParam("CombatDamage"))
                && "Player".equals(t.getParam("ValidTarget")) && t.getParam("ValidSource") != null
                && !t.getParam("ValidSource").contains("Self") && host.isPlaneswalker();
        if (!death && !gain && !counter && !hit) {
            return null;
        }
        final boolean may = t.hasParam("OptionalDecider") && "You".equals(t.getParam("OptionalDecider"));
        for (String p : UNSAFE) {
            if (t.hasParam(p) && !("OptionalDecider".equals(p) && may)) {
                return null;
            }
        }
        final String name = t.getParam("Execute");
        final String sv = name == null ? null : host.getSVar(name);
        if (sv == null || sv.isEmpty() || sv.contains("SubAbility$")) {
            return null;
        }
        final Matcher am = API.matcher(sv);
        if (!am.find()) {
            return null;
        }
        final String api = am.group(1);
        final Map<String, String> params = new java.util.HashMap<>();
        final Matcher pm = PARAM.matcher(sv);
        while (pm.find()) {
            params.put(pm.group(1), pm.group(2).trim());
        }
        for (String p : UNSAFE) {
            if (params.containsKey(p)) {
                return null;
            }
        }
        if (death) {
            if ("Draw".equals(api) && !may) {
                final Integer n = fixedInt(params.getOrDefault("NumCards", "1"));
                final String def = params.get("Defined");
                if (n == null || n <= 0 || !(def == null || "You".equals(def))) {
                    return null;
                }
                return new Result(Kind.MODEL, List.of(new Effect("Draw", 0, n)), mode + ":Draw (watcher)");
            }
            if ("DigUntil".equals(api) && "Creature".equals(params.get("Valid"))
                    && "Hand".equals(params.get("FoundDestination")) && "Library".equals(params.get("RevealedDestination"))
                    && Integer.valueOf(1).equals(fixedInt(params.getOrDefault("Amount", "1")))) {
                return new Result(Kind.MODEL, List.of(new Effect("DrawCreature", 0, 1)), mode + ":DigUntil creature (watcher)");
            }
            return null;
        }
        if (may) {
            return null;
        }
        if (counter || hit) {
            final Integer n = fixedInt(params.getOrDefault("CounterNum", "1"));
            final String def = params.get("Defined");
            final String type = counter ? "P1P1" : "LOYALTY";
            if (!"PutCounter".equals(api) || n == null || n <= 0 || !type.equals(params.get("CounterType"))
                    || !(def == null || "Self".equals(def))) {
                return null;
            }
            return counter
                    ? new Result(Kind.MODEL, List.of(new Effect("CounterCounter", mode.endsWith("Once") ? 1 : 0, n)),
                    mode + ":PutCounter (watcher)")
                    : new Result(Kind.MODEL, List.of(new Effect("LoyaltyOnHit", 0, n)), mode + ":PutCounter LOYALTY (watcher)");
        }
        if ("PutCounter".equals(api) && !t.hasParam("FirstTime")) {
            final Integer n = fixedInt(params.getOrDefault("CounterNum", "1"));
            final String def = params.get("Defined");
            if (n == null || n <= 0 || !"P1P1".equals(params.get("CounterType")) || !(def == null || "Self".equals(def))) {
                return null;
            }
            return new Result(Kind.MODEL, List.of(new Effect("GainCounter", 0, n)), mode + ":PutCounter (watcher)");
        }
        if ("Surveil".equals(api) || NO_EFFECT.contains(api)) {
            return new Result(Kind.NONE, List.of(), mode + ":" + api + " (watcher)");
        }
        return null;
    }

    /** A delayed trigger whose own trigger is a later phase (an end step's), with no other effect in its chain. */
    private static boolean laterPhaseOnly(String sv) {
        final Matcher am = API.matcher(sv);
        if (!am.find() || !"DelayedTrigger".equals(am.group(1)) || sv.contains("SubAbility")) {
            return false;
        }
        final Map<String, String> params = new java.util.HashMap<>();
        final Matcher pm = PARAM.matcher(sv);
        while (pm.find()) {
            params.put(pm.group(1), pm.group(2).trim());
        }
        final String ph = params.get("Phase");
        return "Phase".equals(params.get("Mode")) && ph != null && (ph.contains("End of Turn") || ph.contains("Cleanup"));
    }

    /** Params a dying card's "return it to the battlefield" may carry. */
    private static final java.util.Set<String> RETURN_PARAMS = java.util.Set.of("DB", "Origin", "Destination",
            "Defined", "WithCountersType", "WithCountersAmount", "StaticEffect", "SpellDescription", "StackDescription");

    /**
     * "When this dies, return it to the battlefield [with N +1/+1 counters]" on its own death trigger, unconditional
     * once its card qualifies, with at most a type added by its static effect: N, or null for anything else.
     */
    private static Integer returnsSelf(Card host, Trigger t, String sv) {
        if (sv == null || !"ChangesZone".equals(t.getMode() == null ? "" : t.getMode().name())
                || !"Battlefield".equals(t.getParam("Origin")) || !"Graveyard".equals(t.getParam("Destination"))
                || t.getParam("ValidCard") == null || !t.getParam("ValidCard").startsWith("Card.Self")) {
            return null;
        }
        for (String p : UNSAFE) {
            if (t.hasParam(p)) {
                return null;
            }
        }
        final Matcher am = API.matcher(sv);
        if (!am.find() || !"ChangeZone".equals(am.group(1))) {
            return null;
        }
        final Map<String, String> params = new java.util.HashMap<>();
        final Matcher pm = PARAM.matcher(sv);
        while (pm.find()) {
            params.put(pm.group(1), pm.group(2).trim());
        }
        for (String k : params.keySet()) {
            if (!RETURN_PARAMS.contains(k)) {
                return null;
            }
        }
        final String def = params.get("Defined");
        if (!"Graveyard".equals(params.get("Origin")) || !"Battlefield".equals(params.get("Destination"))
                || !("TriggeredNewCardLKICopy".equals(def) || "TriggeredCard".equals(def) || "TriggeredNewCard".equals(def))) {
            return null;
        }
        if (params.containsKey("StaticEffect")) {
            final String st = host.getSVar(params.get("StaticEffect"));
            if (st == null || !st.replace(" ", "").matches("Mode\\$Continuous\\|Affected\\$Card\\.IsRemembered\\|AddType\\$\\w+")) {
                return null;
            }
        }
        if (params.containsKey("WithCountersType")) {
            final Integer n = fixedInt(params.get("WithCountersAmount"));
            return "P1P1".equals(params.get("WithCountersType")) && n != null && n > 0 ? n : null;
        }
        return 0;
    }

    /** Params a plain draw may carry. */
    private static final java.util.Set<String> DRAW_PARAMS = java.util.Set.of("DB", "NumCards", "Defined",
            "SubAbility", "SpellDescription", "StackDescription");

    /** The count of a plain draw for the trigger's controller (fixed, no condition), or null. */
    private static Integer drawCount(Map<String, String> params) {
        for (String k : params.keySet()) {
            if (!DRAW_PARAMS.contains(k)) {
                return null;
            }
        }
        final String d = params.get("Defined");
        if (d != null && !"You".equals(d) && !"TriggeredCardController".equals(d)) {
            return null;
        }
        final Integer n = fixedInt(params.getOrDefault("NumCards", "1"));
        return n == null || n <= 0 ? null : n;
    }

    /**
     * "You may draw N": the trigger's own controller decides, and its whole effect is one plain draw. The may is always
     * taken, as a death dig's is (watcherCarry): a card into its controller's hand, its library one smaller, which the
     * overlay gates when the library could run out.
     */
    private static boolean mayDraw(Card host, Trigger t) {
        final String dec = t.getParam("OptionalDecider");
        if (!"You".equals(dec) && !"TriggeredCardController".equals(dec)) {
            return false;
        }
        final String sv = t.hasParam("Execute") ? host.getSVar(t.getParam("Execute")) : null;
        if (sv == null) {
            return false;
        }
        final Matcher am = API.matcher(sv);
        if (!am.find() || !"Draw".equals(am.group(1))) {
            return false;
        }
        final Map<String, String> params = new java.util.HashMap<>();
        final Matcher pm = PARAM.matcher(sv);
        while (pm.find()) {
            params.put(pm.group(1), pm.group(2).trim());
        }
        return !params.containsKey("SubAbility") && drawCount(params) != null;
    }

    /** Params a plain token effect may carry: anything else (tapped, attacking, remembered, pumped) is the engine's. */
    private static final java.util.Set<String> TOKEN_PARAMS = java.util.Set.of("DB", "TokenScript", "TokenAmount",
            "TokenOwner", "SubAbility", "SpellDescription", "StackDescription");

    /** The count of a plain token effect: one script, a fixed amount, for its controller; null for any other. */
    private static Integer plainToken(Map<String, String> params) {
        for (String k : params.keySet()) {
            if (!TOKEN_PARAMS.contains(k)) {
                return null;
            }
        }
        final String script = params.get("TokenScript");
        final String owner = params.get("TokenOwner");
        final Integer n = fixedInt(params.getOrDefault("TokenAmount", "1"));
        if (script == null || script.contains(",") || (owner != null && !"You".equals(owner)) || n == null || n <= 0) {
            return null;
        }
        return n;
    }

    /**
     * The card filter of an amount that counts attacking creatures ("Count$Valid Creature.YouCtrl+Elf+attacking"),
     * without its "attacking" term, or null when the amount is anything else.
     */
    public static String attackingSpec(Card host, String amount) {
        if (amount == null) {
            return null;
        }
        final String sv = host.getSVar(amount.trim());
        if (sv == null || !sv.startsWith("Count$Valid ")) {
            return null;
        }
        final String spec = sv.substring("Count$Valid ".length()).trim();
        if (spec.contains(" ") || spec.contains(",") || !spec.contains("+attacking")) {
            return null;
        }
        return spec.replace("+attacking", "");
    }

    /** The LifeAmount of trigger {@code t}'s first effect on {@code host} (for an attacking count), or null. */
    public static String lifeAmount(Card host, Trigger t) {
        final String sv = t.hasParam("Execute") ? host.getSVar(t.getParam("Execute")) : null;
        if (sv == null) {
            return null;
        }
        final Matcher pm = Pattern.compile("LifeAmount\\$\\s*([^|]*)").matcher(sv);
        return pm.find() ? pm.group(1).trim() : null;
    }

    /**
     * Whether {@code host} draws a card when +1/+1 counters are put on it ("whenever you put one or more +1/+1 counters
     * on this, draw a card", at most once each turn), and has not yet this turn: the draw a carried life-gain counter
     * sets off. Read off the script; anything else of the kind on it answers null (the outcome goes to the engine).
     */
    public static Boolean counterDraw(Card host) {
        try {
            Boolean out = false;
            for (Trigger t : host.getTriggers()) {
                final String mode = t.getMode() == null ? "" : t.getMode().name();
                if (!mode.startsWith("CounterAdded")) {
                    continue;
                }
                final String sv = t.hasParam("Execute") ? host.getSVar(t.getParam("Execute")) : null;
                if (sv == null || !sv.matches("^\\s*DB\\$\\s*Draw\\s*$") || !"Card.Self".equals(t.getParam("ValidCard"))
                        || !"P1P1".equals(t.getParam("CounterType")) || !"1".equals(t.getParam("ActivationLimit"))) {
                    return null;
                }
                if (t.getActivationsThisTurn() == 0) {
                    out = true;
                }
            }
            return out;
        } catch (RuntimeException e) {
            Failures.fail("TriggerClass.counterDraw", e);
            return null;
        }
    }

    /**
     * A board watcher's "whenever a creature you control deals combat damage to a player, put N +1/+1 counters on it":
     * N, or 0 when the trigger is anything else -- another mode or source, a choice, a condition, a cost, a further
     * effect in the chain, a variable count. Read off the script as {@link #classify} reads it. The counter lands
     * after combat damage, on the creature that dealt it, so the caller can put it on the overlay's board for each of
     * the watcher's controller's creatures that hit a player.
     */
    public static int sourceCounters(Card host, Trigger t) {
        try {
            if (t.getMode() == null || !"DamageDone".equals(t.getMode().name())) {
                return 0;
            }
            for (String p : UNSAFE) {
                if (t.hasParam(p)) {
                    return 0;
                }
            }
            if (!"True".equalsIgnoreCase(t.getParam("CombatDamage"))) {
                return 0;
            }
            final String vt = t.getParam("ValidTarget");
            if (vt == null || !(vt.equals("Player") || vt.equals("Opponent") || vt.equals("Player.Opponent"))) {
                return 0;
            }
            if (!"Creature.YouCtrl".equals(t.getParam("ValidSource"))) {
                return 0;
            }
            final String name = t.getParam("Execute");
            final String sv = name == null ? null : host.getSVar(name);
            if (sv == null || sv.isEmpty()) {
                return 0;
            }
            final Matcher am = API.matcher(sv);
            if (!am.find() || !"PutCounter".equals(am.group(1))) {
                return 0;
            }
            final Map<String, String> params = new java.util.HashMap<>();
            final Matcher pm = PARAM.matcher(sv);
            while (pm.find()) {
                params.put(pm.group(1), pm.group(2).trim());
            }
            for (String p : UNSAFE) {
                if (params.containsKey(p)) {
                    return 0;
                }
            }
            final String def = params.get("Defined");
            if (params.containsKey("SubAbility") || !"P1P1".equals(params.get("CounterType"))
                    || !("TriggeredSource".equals(def) || "TriggeredSourceLKICopy".equals(def))) {
                return 0;
            }
            final Integer n = fixedInt(params.getOrDefault("CounterNum", "1"));
            return n == null || n <= 0 ? 0 : n;
        } catch (RuntimeException e) {
            Failures.fail("TriggerClass.sourceCounters", e);
            return 0;
        }
    }

    /**
     * *** A "WHENEVER THIS ATTACKS" EFFECT ON THE ATTACK ITSELF. *** What the trigger does to the attackers before blocks,
     * so every prediction of the combat is made with it on (CombatSolver.attackPump): power {@code att} ("+N", or "+SVar"
     * for "+1 for each attacking [kind]"), toughness {@code def}, +1/+1 counters {@code counters} (they stay after
     * combat), keywords {@code kws} (menace limits the blocks), on the attacker itself or, for {@code all}, on each
     * creature that filter keeps. {@code present}: set when the trigger has a condition ("while you control ...",
     * threshold), which Forge's own requirement check reads on the board as the attack is declared. Null for anything else: a target, a choice, a cost, a chain, a variable.
     */
    public record AttackPump(String att, int def, int counters, List<String> kws, String present, String all) {
    }

    private static final java.util.Set<String> ATTACK_TRIGGER_PARAMS = java.util.Set.of("Mode", "ValidCard", "Execute",
            "TriggerZones", "TriggerDescription", "IsPresent", "PresentCompare", "Threshold", "NoResolvingCheck", "Secondary");
    private static final java.util.Set<String> PUMP_ALL_PARAMS = java.util.Set.of("ValidCards", "NumAtt", "NumDef", "KW",
            "StackDescription", "SpellDescription");
    private static final java.util.Set<String> COUNTER_PARAMS = java.util.Set.of("Defined", "CounterType", "CounterNum",
            "StackDescription", "SpellDescription");

    /** A "whenever you attack" pump or +1/+1 counter on one target creature of yours (targetedAttackPump). */
    public record TargetedPump(AttackPump pump, String validAttackers, String amount) {
    }

    private static final java.util.Set<String> DECLARED_TRIGGER_PARAMS = java.util.Set.of("Mode", "Execute",
            "TriggerZones", "TriggerDescription", "AttackingPlayer", "ValidAttackers", "ValidAttackersAmount");
    private static final java.util.Set<String> TARGET_PUMP_PARAMS = java.util.Set.of("ValidTgts", "TgtPrompt", "NumAtt",
            "NumDef", "KW", "CounterType", "CounterNum", "StackDescription", "SpellDescription");

    /**
     * *** "WHENEVER YOU ATTACK, TARGET CREATURE YOU CONTROL ..." *** (Battlesong Berserker, Armasaur Guide.) An
     * attackers-declared trigger of a permanent of the attacking player whose one effect is a fixed pump (keywords
     * included) or fixed +1/+1 counters on one target creature that player controls. It resolves before blocks: the
     * search makes each target its own attack option, and the target's predictions carry it (CombatSolver.attackPump).
     * {@code validAttackers} / {@code amount}: how many attackers of what kind it needs ("GE3"), null for any attack.
     */
    public static TargetedPump targetedAttackPump(Card host, Trigger t) {
        try {
            if (t.getMode() == null || !"AttackersDeclared".equals(t.getMode().name())
                    || !"You".equals(t.getParam("AttackingPlayer"))) {
                return null;
            }
            for (String p : t.getMapParams().keySet()) {
                if (!DECLARED_TRIGGER_PARAMS.contains(p)) {
                    return null;
                }
            }
            final String name = t.getParam("Execute");
            final String sv = name == null ? null : host.getSVar(name);
            if (sv == null || sv.isEmpty()) {
                return null;
            }
            final Matcher am = API.matcher(sv);
            if (!am.find()) {
                return null;
            }
            final String api = am.group(1);
            final Map<String, String> params = new java.util.HashMap<>();
            final Matcher pm = PARAM.matcher(sv);
            while (pm.find()) {
                params.put(pm.group(1), pm.group(2).trim());
            }
            params.remove("DB");
            for (String k : params.keySet()) {
                if (!TARGET_PUMP_PARAMS.contains(k)) {
                    return null;
                }
            }
            if (!"Creature.YouCtrl".equals(params.get("ValidTgts"))) {
                return null;
            }
            AttackPump ap = null;
            if ("PutCounter".equals(api)) {
                final Integer n = fixedInt(params.get("CounterNum"));
                if ("P1P1".equals(params.get("CounterType")) && n != null && n > 0) {
                    ap = new AttackPump("+0", 0, n, List.of(), null, null);
                }
            } else if ("Pump".equals(api) && !params.containsKey("CounterType")) {
                final Integer p = fixedInt(params.getOrDefault("NumAtt", "+0").replace("+", ""));
                final Integer d = fixedInt(params.getOrDefault("NumDef", "+0").replace("+", ""));
                final List<String> kws = params.containsKey("KW") ? List.of(params.get("KW").split(" & ")) : List.of();
                boolean ok = p != null && d != null;
                for (String kw : kws) {
                    ok &= !kw.contains(":")
                            && forge.game.keyword.Keyword.smartValueOf(kw) != forge.game.keyword.Keyword.UNDEFINED;
                }
                if (ok) {
                    ap = new AttackPump(p >= 0 ? "+" + p : String.valueOf(p), d, 0, kws, null, null);
                }
            }
            return ap == null ? null
                    : new TargetedPump(ap, t.getParam("ValidAttackers"), t.getParam("ValidAttackersAmount"));
        } catch (RuntimeException e) {
            Failures.fail("TriggerClass.targetedAttackPump", e);
            return null;
        }
    }

    public static AttackPump attackPump(Card host, Trigger t) {
        try {
            if (t.getMode() == null || !"Attacks".equals(t.getMode().name())
                    || !("Card.Self".equals(t.getParam("ValidCard")) || "Creature.Self".equals(t.getParam("ValidCard")))) {
                return null;
            }
            for (String p : t.getMapParams().keySet()) {
                if (!ATTACK_TRIGGER_PARAMS.contains(p)) {
                    return null;
                }
            }
            final String present = t.hasParam("IsPresent") || t.hasParam("Threshold") ? "condition" : null;
            final String name = t.getParam("Execute");
            final String sv = name == null ? null : host.getSVar(name);
            if (sv == null || sv.isEmpty()) {
                return null;
            }
            final Matcher am = API.matcher(sv);
            if (!am.find()) {
                return null;
            }
            final String api = am.group(1);
            final Map<String, String> params = new java.util.HashMap<>();
            final Matcher pm = PARAM.matcher(sv);
            while (pm.find()) {
                params.put(pm.group(1), pm.group(2).trim());
            }
            params.remove("DB");
            if ("PutCounter".equals(api)) {
                final Integer n = fixedInt(params.get("CounterNum"));
                return params.keySet().stream().allMatch(COUNTER_PARAMS::contains) && "Self".equals(params.get("Defined"))
                        && "P1P1".equals(params.get("CounterType")) && n != null && n > 0
                        ? new AttackPump("+0", 0, n, List.of(), present, null) : null;
            }
            final boolean all = "PumpAll".equals(api);
            if (!all && !"Pump".equals(api)) {
                return null;
            }
            for (String k : params.keySet()) {
                if (!(all ? PUMP_ALL_PARAMS : PUMP_PARAMS).contains(k) && !"KW".equals(k)) {
                    return null;
                }
            }
            if (!all && !"Self".equals(params.get("Defined"))) {
                return null;
            }
            final String validAll = all ? params.get("ValidCards") : null;
            if (all && (validAll == null || !validAll.startsWith("Creature") || !validAll.contains("YouCtrl"))) {
                return null;
            }
            final Integer def = params.containsKey("NumDef") ? fixedInt(params.get("NumDef").replace("+", "")) : Integer.valueOf(0);
            if (def == null) {
                return null;
            }
            final List<String> kws = params.containsKey("KW") ? List.of(params.get("KW").split(" & ")) : List.of();
            for (String kw : kws) {
                if (kw.contains(":") || forge.game.keyword.Keyword.smartValueOf(kw) == forge.game.keyword.Keyword.UNDEFINED) {
                    return null;
                }
            }
            String att = params.getOrDefault("NumAtt", "+0");
            if (!att.startsWith("+") && !att.startsWith("-")) {
                att = "+" + att;
            }
            if (!att.matches("[+-]\\d+")) {
                if (all || !att.startsWith("+") || att.length() < 2) {
                    return null;
                }
                final String x = host.getSVar(att.substring(1)).trim();
                if (!x.startsWith("Count$Valid ")) {
                    return null;
                }
                final String filter = x.substring("Count$Valid ".length()).trim();
                if (filter.contains(",") || !filter.contains("attacking")) {
                    return null;
                }
            }
            return new AttackPump(att, def, 0, kws, present, validAll);
        } catch (RuntimeException e) {
            Failures.fail("TriggerClass.attackPump", e);
            return null;
        }
    }

    /**
     * "Whenever CARDNAME is dealt damage, it deals that much damage to you": a damage trigger on the card itself whose
     * effect deals the triggering amount to its controller, from the card, and nothing else.
     */
    private static boolean damageYou(Card host, Trigger t, Map<String, String> params) {
        final String mode = t.getMode() == null ? "" : t.getMode().name();
        if (!("DamageDoneOnce".equals(mode) || "DamageDone".equals(mode)) || !"Card.Self".equals(t.getParam("ValidTarget"))
                || t.hasParam("ValidSource") || t.hasParam("CombatDamage")) {
            return false;
        }
        if (!"You".equals(params.get("Defined")) || params.containsKey("DamageSource")
                || params.containsKey("SubAbility")) {
            return false;
        }
        final String n = params.get("NumDmg");
        return n != null && "TriggerCount$DamageAmount".equals(host.getSVar(n).trim());
    }

    /**
     * A number as written, or null. A variable amount (an SVar) is null by design: its trigger is classed ENGINE, and the
     * copy resolves it with Forge's own rules, so nothing about it goes unmodelled.
     */
    private static Integer fixedInt(String v) {
        if (v == null) {
            return null;
        }
        try {
            return Integer.parseInt(v.trim());
        } catch (NumberFormatException e) {
            Failures.expected("TriggerClass.variableAmount", "a variable amount: the trigger resolves on the copy (ENGINE)");
            return null;
        }
    }

    /** 0 = the trigger's controller, 1 = its opponent, -1 = anything else (a target, a triggered player). */
    private static int player(String defined, boolean gainDefaultsToYou) {
        if (defined == null) {
            return gainDefaultsToYou ? 0 : -1;
        }
        switch (defined.trim()) {
            case "You":
                return 0;
            case "Opponent":
            case "Player.Opponent":
            case "Opponents":
                return 1;
            default:
                return -1;
        }
    }

    public static void count(Result r) {
        (r.kind == Kind.NONE ? NONE_SKIPPED : MODELLED).incrementAndGet();
        BY_LABEL.computeIfAbsent(r.kind + " " + r.label, k -> new AtomicLong()).incrementAndGet();
    }

    public static String report() {
        final StringBuilder sb = new StringBuilder(String.format(
                "      trigger classes: %,d no-effect triggers skipped, %,d modelled in the overlay%s%n",
                NONE_SKIPPED.get(), MODELLED.get(), AUDIT ? " (AUDIT: still rolled, see the 'class' rows above)" : ""));
        BY_LABEL.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().get(), a.getValue().get())).limit(15)
                .forEach(e -> sb.append(String.format("        %,9d  %s%n", e.getValue().get(), e.getKey())));
        return sb.toString();
    }
}
