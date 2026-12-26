package forge.azbridge;

import forge.game.Game;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.cost.Cost;
import forge.game.cost.CostPart;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.staticability.StaticAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** WHAT HAPPENS BEFORE COMBAT IS PART OF THE ATTACK. *** The combat solver plays out our actions
 * after blocks; equipping, enchanting, an ability that grants vigilance or a pump that must be used at sorcery speed
 * happen before attackers are declared, and were left to the policy, so the attack was searched on whatever board the
 * policy left. At the end of our precombat main phase (the policy passes toward combat) the solver searches the
 * attack once per pre-combat action as well as once with none: the action is laid on the live board the way the
 * solver lays its after-blocks actions -- a timestamped P/T boost and keyword grant on the creature, an equipment's
 * bonus moved off the creature that wore it, the source tapped for a tap cost, lands tapped for the mana -- so the
 * enumeration sees what the action really changes (a vigilant attacker stays home as a blocker, a creature given
 * flying is blocked only by flyers, a tapped Paragon neither attacks nor blocks, the mana spent is gone for tricks),
 * and is taken off again. The action whose best attack is worth most is played now, if it beats attacking with no
 * action by GAP; after it resolves the question is asked again on the new board.
 *
 * <p>Only activated abilities that cannot wait until after blocks are searched ({@link #cannotWait}), and only those
 * whose whole effect is such a layer: a pump or keyword grant on one of our creatures, or an equip; paid in mana, by
 * tapping the source, or with loyalty. Deterministic in the
 * state (the solver's declarations seed their own generator), so a base game and its replays choose alike.
 */
final class PreCombat {
    private PreCombat() {
    }

    /** how much better the best attack after an action must be than with none for it to be played. */
    static final double GAP = 0.1;
    /** actions searched per decision, the policy's preferred first (each costs one attack search). The
     *  report's candidate histogram (SIZES) shows how often a decision has more than this. */
    static final int MAX = 12;
    /** Pre-combat decisions by the size of their larger candidate list (layers or casts) before the cap; the last bin
     *  holds every size at or past it. */
    static final java.util.concurrent.atomic.AtomicLongArray SIZES = new java.util.concurrent.atomic.AtomicLongArray(33);
    static final AtomicLong CAPPED = new AtomicLong();
    static final AtomicLong CAP_CUT = new AtomicLong();
    /*
     * How a cast before combat is scored against attacking with nothing: the attack after casting it, less what casting
     * it is worth on its own when that is a gain ({@link #charged}; copy with it cast against copy with it held), which
     * assumes the judge's values add.
     */

    /**
     * *** A CAST'S OWN WORTH IS SUBTRACTED ONLY WHEN IT GAINS. *** What casting an option alone does to our board, as the
     * standalone score charges it. A gain alone (a Doom Blade's kill, a creature on the battlefield rather than in hand)
     * is had by casting it after combat too, so before combat the option is credited only with what it adds to the
     * combat: removal is not spent on a blocker for a few points of damage. A loss alone (the mana an effect lasting
     * only this turn spends, which a spell in the second main phase needed) is paid whenever it is cast and is never
     * refunded: subtracted, it would credit Amphin Pathmage's activation with the Air Elemental it strands.
     */
    static float charged(float shift) {
        return Float.isNaN(shift) ? 0f : Math.max(0f, shift);
    }

    /**
     * *** LINES ARE COMPARED ON THE LOGIT SCALE. *** The judge's values are bounded at +-1 and squeezed near the ends: a
     * player far behind (or far ahead) sees a real gain, tapping the attacker that would kill them, as a sliver of value
     * that no fixed margin in value units separates from noise. atanh(v) stretches the ends back out and leaves the
     * middle as it was, so the margins of
     * PreCombat, Ambush and OppPreCombat are in its units, the value clamped just inside +-1 so a terminal line stays
     * finite. NaN stays NaN.
     */
    static float logit(float v) {
        if (Float.isNaN(v)) {
            return v;
        }
        final double c = Math.max(-0.999999, Math.min(0.999999, v));
        return (float) (0.5 * Math.log((1 + c) / (1 - c)));
    }
    /** -Daz.precombattrace (diagnostic): print every search's value, the one with no action included. */
    static final boolean TRACE = AzFlags.on("precombattrace");

    static final AtomicLong ASKED = new AtomicLong();
    static final AtomicLong SEARCHED = new AtomicLong();
    static final AtomicLong PLAYED = new AtomicLong();
    /** Root searches offered a creature cast only because a permanent of ours gives it haste as it enters
     *  (entersWithHaste: Ogre Battledriver), and the times such a cast was played before combat. */
    static final AtomicLong HASTE_GIVEN_OFFERED = new AtomicLong();
    static final AtomicLong HASTE_GIVEN_PLAYED = new AtomicLong();
    static final AtomicLong NANOS = new AtomicLong();
    private static final AtomicInteger LINES = new AtomicInteger();
    /** Timestamps for the layers: far below any the game hands out and apart from the trick leaves', never reused. */
    private static final AtomicLong TS = new AtomicLong(Long.MIN_VALUE / 4);

    /** What one option does to the board, as a layer: the boost and keywords on its creature, and what it costs. */
    static final class Layer {
        final int option;
        final String what;
        Card target;
        int p;
        int t;
        List<String> kws = new ArrayList<>();
        /** An equipment already on another creature takes its bonus off that one. */
        Card from;
        Card tapSource;
        int mana;
        /** Ends with the turn (a pump or keyword grant), unlike an equip's or Aura's bonus. */
        boolean eot;
        /** The ability laid, and the equipment it moves onto {@link #target} (an equip), else null. */
        SpellAbility sa;
        Card moves;
        /** The sources the judge's plan pays it with (CombatTricks.paySet): tapped when laid, paid so live. */
        int[] planIds;

        Layer(int option, String what) {
            this.option = option;
            this.what = what;
        }
    }

    private static int amount(String v) {
        if (v == null) {
            return 0;
        }
        try {
            return Integer.parseInt(v.trim().replace("+", ""));
        } catch (NumberFormatException e) {
            Failures.fail("PreCombat.amount", e);
            return Integer.MIN_VALUE;                      // a variable amount: not modelled
        }
    }

    static List<String> keywords(String v) {
        final List<String> out = new ArrayList<>();
        if (v != null) {
            for (String k : v.split("&")) {
                if (!k.trim().isEmpty()) {
                    out.add(k.trim());
                }
            }
        }
        return out;
    }

    /**
     * Keywords that change which attacks and blocks are possible, so granting one counts only BEFORE blocks. A keyword
     * that changes the damage once blocks are known (first strike, trample, deathtouch, lifelink) is the after-blocks
     * planner's (CombatTricks).
     */
    private static boolean shapesCombat(String kw) {
        final String k = kw.toLowerCase(java.util.Locale.ROOT);
        return k.equals("flying") || k.equals("vigilance") || k.equals("haste") || k.equals("menace")
                || k.equals("intimidate") || k.equals("fear") || k.equals("shadow") || k.equals("horsemanship")
                || k.endsWith("walk") || k.contains("can't be blocked") || k.startsWith("protection");
    }

    private static final String[] COLOUR_NAMES = {"white", "blue", "black", "red", "green"};

    /**
     * *** A COLOUR CHOSEN AS THE SPELL RESOLVES IS A BRANCH PER COLOUR. *** The colours worth trying for {@code sa}'s
     * own colour choice before we attack -- a protection of our creature from a colour of the caster's choice (Stave
     * Off), a colour chosen for a mass protection (Brave the Elements) -- as masks: the offered colours some untapped
     * creature of theirs has, since protection from a colour no possible blocker has changes no block. Empty when the
     * cast chooses no colour, or no colour matters.
     */
    static byte[] colourBranches(SpellAbility sa, Player me) {
        boolean chooses = false;
        java.util.Set<String> offered = null;
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            if ((api == ApiType.Protection || api == ApiType.ProtectionAll) && "Choice".equals(x.getParam("Gains"))) {
                chooses = true;
                offered = offeredColours(x.getParam("Choices"));
            } else if (api == ApiType.ChooseColor) {
                chooses = true;
                offered = offeredColours(x.getParam("Choices"));
            }
        }
        if (!chooses) {
            return new byte[0];
        }
        byte theirs = 0;
        for (Player o : me.getOpponents()) {
            for (Card c : o.getCreaturesInPlay()) {
                if (forge.game.combat.CombatUtil.canBlock(c)) {
                    theirs |= c.getColor().getColor();
                }
            }
        }
        final List<Byte> out = new ArrayList<>();
        for (int i = 0; i < COLOUR_NAMES.length; i++) {
            final byte m = (byte) (forge.card.MagicColor.WHITE << i);
            if (offered.contains(COLOUR_NAMES[i]) && (theirs & m) != 0) {
                out.add(m);
            }
        }
        final byte[] b = new byte[out.size()];
        for (int i = 0; i < b.length; i++) {
            b[i] = out.get(i);
        }
        return b;
    }

    private static java.util.Set<String> offeredColours(String choices) {
        final java.util.Set<String> out = new java.util.HashSet<>();
        if (choices == null || "AnyColor".equals(choices)) {
            out.addAll(List.of(COLOUR_NAMES));
        } else {
            for (String c : choices.split(",")) {
                out.add(c.trim().toLowerCase(java.util.Locale.ROOT));
            }
        }
        return out;
    }

    /** Does {@code sa}'s chain grant creatures of ours a keyword that changes blocking all at once (Brave the Elements'
     *  protection, a mass evasion pump), with no target? */
    private static boolean massShapes(SpellAbility sa, Player me) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final String valid = String.valueOf(x.getParam("ValidCards"));
            if (!valid.contains("YouCtrl")) {
                continue;
            }
            if (x.getApi() == ApiType.ProtectionAll) {
                return colourBranches(sa, me).length > 0 || fixedProtectionShapes(x, me);
            }
            if ((x.getApi() == ApiType.PumpAll || x.getApi() == ApiType.PutCounterAll) && sorcerySpeed(sa)) {
                return true;                               // a mass pump only castable now (Overwhelm, Garruk Wildspeaker's
                                                           // -4, Ajani Goldmane's -1): never after blocks
            }
            if (x.getApi() == ApiType.PumpAll) {
                for (String k : keywords(x.getParam("KW"))) {
                    if (shapesCombat(k)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /** A rule that changes which blocks are possible: a creature that can't block or can't be blocked, one that must
     *  block, a lure ("all creatures able to block it do so"). Matched against keywords granted and statics' text. */
    private static final java.util.regex.Pattern BLOCK_RULE = java.util.regex.Pattern.compile(
            "can't block|CantBlock|MustBlock|MustBeBlocked|All creatures able to block", java.util.regex.Pattern.CASE_INSENSITIVE);

    /**
     * *** ON A CREATURE OF THEIRS, ONLY A RULE ON ITS BLOCKING. *** A creature of theirs changes this combat by blocking,
     * so only "can't block" or "must block" matters there; "can't be blocked" (Rogue's Passage's CantBlockBy) or a lure
     * on it shapes its own attack, not ours.
     */
    private static final java.util.regex.Pattern THEIR_BLOCK_RULE = java.util.regex.Pattern.compile(
            "can't block|CantBlock(?!By)|MustBlock", java.util.regex.Pattern.CASE_INSENSITIVE);

    private static boolean chainRulesBlocking(SpellAbility sa, Player me, Game g, ExternalDecisionOption o) {
        return chainRulesBlocking(sa, me, g, o, BLOCK_RULE);
    }

    /** Does a link of {@code sa}'s chain impose a {@code rule} (a granted keyword, or an effect's static), steal a
     *  creature, or tap the opponent's creatures all at once (Sleep)? */
    private static boolean chainRulesBlocking(SpellAbility sa, Player me, Game g, ExternalDecisionOption o,
                                              java.util.regex.Pattern rule) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            if (api == ApiType.GainControl) {
                return true;                               // a creature of theirs taken: one blocker fewer, one attacker more
            }
            if (api == ApiType.TapAll && String.valueOf(x.getParam("ValidCards")).contains("Creature")) {
                final boolean atThem = o.secondaryIsPlayerEntity && !me.equals(playerOf(g, o.secondaryEntityId));
                if (atThem || String.valueOf(x.getParam("ValidCards")).contains("OppCtrl")) {
                    return true;
                }
            }
            if (rule.matcher(String.valueOf(x.getParam("KW"))).find()) {
                return true;
            }
            if (api == ApiType.Effect && x.hasParam("StaticAbilities")) {
                for (String n : x.getParam("StaticAbilities").split(",")) {
                    if (rule.matcher(String.valueOf(x.getSVar(n.trim()))).find()) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /** The player {@code key} names (ExternalController.targetKey), or null. */
    private static Player playerOf(Game g, int key) {
        for (Player p : g.getPlayers()) {
            if (ExternalController.targetKey(p) == key) {
                return p;
            }
        }
        return null;
    }

    /** Does Aura or Equipment {@code host} give what it is attached to a {@link #BLOCK_RULE} (Invisibility, Whispersilk
     *  Cloak, Lure, Crippling Blight) through a static that is not a granted keyword? */
    static boolean attachRulesBlocking(Card host) {
        for (StaticAbility st : host.getStaticAbilities()) {
            final String text = st.getParam("Mode") + "|" + st.getParam("AddHiddenKeyword");
            final String on = st.getParam("ValidCard") + "|" + st.getParam("ValidAttacker") + "|" + st.getParam("Affected");
            if (BLOCK_RULE.matcher(text).find() && (on.contains("EnchantedBy") || on.contains("EquippedBy")
                    || on.contains("AttachedBy"))) {
                return true;
            }
        }
        return false;
    }

    /** A fixed protection grant (Gains$ red): does some creature of theirs that could block have that colour? */
    private static boolean fixedProtectionShapes(SpellAbility x, Player me) {
        final String gains = x.getParam("Gains");
        if (gains == null || "Choice".equals(gains) || "ChosenColor".equals(gains)) {
            return false;
        }
        byte want = 0;
        for (String c : gains.split(",")) {
            try {
                want |= forge.card.MagicColor.fromName(c.trim().toLowerCase(java.util.Locale.ROOT));
            } catch (RuntimeException e) {
                Failures.expected("PreCombat.fixedProtectionShapes.notAColour", e);
            }
        }
        for (Player o : me.getOpponents()) {
            for (Card c : o.getCreaturesInPlay()) {
                if (forge.game.combat.CombatUtil.canBlock(c) && (c.getColor().getColor() & want) != 0) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * *** ONLY WHAT CANNOT WAIT UNTIL AFTER BLOCKS. *** An action is searched before combat only if doing it after blocks
     * is impossible or too late: an ability usable only at sorcery speed (equip, a planeswalker's), one that taps its
     * source (tapped in combat, the creature has already attacked or failed to), or one granting a keyword that
     * changes which attacks and blocks are possible. Spells from hand and repeatable mana pumps (firebreathing) are
     * not: the after-blocks planner plays them once the opponent has committed, which showing them first gives away.
     */
    private static boolean cannotWait(SpellAbility sa, Card host, Cost cost, List<String> kws) {
        if (sa.hasParam("SorcerySpeed") || sa.isPwAbility() || (sa.hasParam("ActivationPhases")
                && sa.getParam("ActivationPhases").toLowerCase(java.util.Locale.ROOT).contains("main"))) {
            return true;
        }
        if (sa.getApi() == ApiType.Attach && host.isEquipment()) {
            return true;                                   // equip is sorcery speed
        }
        if (cost != null && cost.hasTapCost()) {
            return true;
        }
        for (String k : kws) {
            if (shapesCombat(k)) {
                return true;
            }
        }
        return false;
    }

    /** The layer {@code o} lays on the board, or null if its effect or cost is not one the search models. */
    static Layer layerOf(int index, ExternalDecisionOption o, Game g, Player me) {
        if (o.isPass || o.sourceAbility == null || o.sourceAbility.isLandAbility()
                || !o.sourceAbility.isActivatedAbility()) {
            return null;                                   // a spell is the after-blocks planner's or the policy's
        }
        final SpellAbility sa = o.sourceAbility;
        final Card host = sa.getHostCard();
        if (host == null || sa.getSubAbility() != null) {
            return null;                                   // a chained effect is more than a layer
        }
        final Layer l = new Layer(index, o.description);
        l.sa = sa;
        final Cost cost = sa.getPayCosts();
        if (cost != null) {
            for (CostPart cp : cost.getCostParts()) {
                if (cp instanceof forge.game.cost.CostPartMana || cp instanceof forge.game.cost.CostTap
                        || (host.isPlaneswalker() && (cp instanceof forge.game.cost.CostPutCounter
                        || cp instanceof forge.game.cost.CostRemoveCounter))) {
                    continue;
                }
                return null;                               // sacrifice, discard, life...: a cost the layer does not pay
            }
            l.mana = cost.getTotalMana() == null ? 0 : cost.getTotalMana().getCMC();
            l.tapSource = cost.hasTapCost() ? host : null;
        }
        final Card aimed = o.secondaryIsPlayerEntity ? null : g.findById(o.secondaryEntityId);
        if (ExternalController.heldByOpponent(aimed, me)) {
            return null;                                   // freeing it is resolved on a copy (shapesTheAttack)
        }
        final ApiType api = sa.getApi();
        if (api == ApiType.Pump) {
            l.eot = !sa.hasParam("Duration") || "UntilEndOfTurn".equals(sa.getParam("Duration"));
            l.p = amount(sa.getParam("NumAtt"));
            l.t = amount(sa.getParam("NumDef"));
            l.kws = keywords(sa.getParam("KW"));
            if (sa.usesTargeting()) {
                l.target = aimed;
            } else {
                final String d = sa.getParam("Defined");
                l.target = d == null || "Self".equals(d) ? host
                        : ("Equipped".equals(d) || "Enchanted".equals(d)) ? CombatTricks.attachedTo(host) : null;
            }
        } else if (api == ApiType.Attach && (host.isEquipment() || host.isAura())) {
            if (attachRulesBlocking(host)) {
                return null;                               // a rule a layer cannot lay: the option is cast on a copy
            }
            l.target = aimed;
            for (StaticAbility st : host.getStaticAbilities()) {
                final String aff = st.getParam("Affected");
                if (!"Continuous".equals(st.getParam("Mode")) || aff == null
                        || !(aff.contains("EquippedBy") || aff.contains("EnchantedBy"))) {
                    continue;
                }
                final int dp = amount(st.getParam("AddPower"));
                final int dt = amount(st.getParam("AddToughness"));
                if (dp == Integer.MIN_VALUE || dt == Integer.MIN_VALUE) {
                    return null;
                }
                l.p += dp;
                l.t += dt;
                l.kws.addAll(keywords(st.getParam("AddKeyword")));
            }
            final Card on = host.isEquipment() ? CombatTricks.attachedTo(host) : null;
            if (on != null && on != l.target) {
                l.from = on;
            }
            if (host.isEquipment()) {
                l.moves = host;                            // the equipment itself moves, as the encoder reads it
            }
        } else {
            return null;
        }
        if (!cannotWait(sa, host, cost, l.kws)) {
            return null;
        }
        if (l.p == Integer.MIN_VALUE || l.t == Integer.MIN_VALUE || l.p < 0 || l.t < 0 || l.target == null
                || !l.target.isCreature() || !me.equals(l.target.getController())
                || (l.p == 0 && l.t == 0 && l.kws.isEmpty())) {
            return null;
        }
        return l;
    }

    /**
     * *** AN END-OF-TURN EFFECT IS PART OF THIS COMBAT ONLY. *** The layers a pump or keyword grant lays down, each
     * {card, timestamp, power, toughness, keywords}, while they are on. They stay on while the attack is enumerated
     * and combat is predicted, and come off ({@link #withoutEot}) wherever the solver looks past the turn -- valuing a
     * board, building the race, the crack-back -- as the solver's after-blocks pumps are taken off before a leaf is
     * valued: the judge credits a pump marked as ending this turn with much of a permanent one's value, and a pump
     * that ends tonight blocks nothing tomorrow. An equip's or an Aura's bonus lasts and stays on.
     */
    static final ThreadLocal<List<Object[]>> EOT_ON = ThreadLocal.withInitial(ArrayList::new);

    /** {@code body} with every end-of-turn layer of this thread lifted, put back after exactly as it was. */
    static <T> T withoutEot(java.util.function.Supplier<T> body) {
        final List<Object[]> on = EOT_ON.get();
        if (on.isEmpty()) {
            return body.get();
        }
        // lifted inside the try: a failure part way still puts back every layer lifted so far
        final List<Object[]> lifted = new ArrayList<>(on.size());
        try {
            for (Object[] e : on) {
                final Card c = (Card) e[0];
                final long ts = (Long) e[1];
                lifted.add(e);
                c.removePTBoost(ts, 0L);
                if (!((List<?>) e[4]).isEmpty()) {
                    c.removeChangedCardKeywords(ts, 0L, false);
                    c.updateKeywordsCache();
                }
            }
            return body.get();
        } finally {
            for (Object[] e : lifted) {
                final Card c = (Card) e[0];
                final long ts = (Long) e[1];
                c.addPTBoost((Integer) e[2], (Integer) e[3], ts, 0L);
                @SuppressWarnings("unchecked") final List<String> kws = (List<String>) e[4];
                if (!kws.isEmpty()) {
                    c.addChangedCardKeywords(new ArrayList<>(kws), null, false, ts, null, false);
                    c.updateKeywordsCache();
                }
            }
        }
    }

    /** A roll-forward copy inherits the end-of-turn layers; once its combat has resolved they come off it for good. */
    static void stripEotOnCopy(Game copy) {
        for (Object[] e : EOT_ON.get()) {
            final Card c = copy.findById(((Card) e[0]).getId());
            if (c == null) {
                continue;
            }
            final long ts = (Long) e[1];
            c.removePTBoost(ts, 0L);
            c.removeChangedCardKeywords(ts, 0L, false);
            c.updateKeywordsCache();
        }
    }

    /**
     * Lay {@code l} on the live board; the returned undos, run in reverse, take it off exactly. *** A WRITE TO A LIVE CARD
     * IS ALWAYS TAKEN OFF. *** Each write registers its undo as it is made, and a failure part way runs the undos made so
     * far before it propagates: nothing laid here can outlive the search that laid it.
     */
    static List<Runnable> apply(Layer l, Player me) {
        final List<Runnable> undo = new ArrayList<>();
        try {
            return apply0(l, me, undo);
        } catch (RuntimeException e) {
            for (int k = undo.size() - 1; k >= 0; k--) {
                undo.get(k).run();
            }
            throw e;
        }
    }

    private static List<Runnable> apply0(Layer l, Player me, List<Runnable> undo) {
        final long ts = TS.incrementAndGet();
        final Card c = l.target;
        c.addPTBoost(l.p, l.t, ts, 0L);
        undo.add(() -> c.removePTBoost(ts, 0L));
        if (!l.kws.isEmpty()) {
            c.addChangedCardKeywords(new ArrayList<>(l.kws), null, false, ts, null, false);
            c.updateKeywordsCache();
            undo.add(() -> {
                c.removeChangedCardKeywords(ts, 0L, false);
                c.updateKeywordsCache();
            });
        }
        if (l.eot) {
            final Object[] entry = {c, ts, l.p, l.t, new ArrayList<>(l.kws)};
            EOT_ON.get().add(entry);
            undo.add(() -> EOT_ON.get().remove(entry));
        }
        if (l.from != null) {
            final Card f = l.from;
            final long fts = TS.incrementAndGet();
            f.addPTBoost(-l.p, -l.t, fts, 0L);
            undo.add(() -> f.removePTBoost(fts, 0L));
            if (!l.kws.isEmpty()) {
                f.addChangedCardKeywords(null, new ArrayList<>(l.kws), false, fts, null, false);
                f.updateKeywordsCache();
                undo.add(() -> {
                    f.removeChangedCardKeywords(fts, 0L, false);
                    f.updateKeywordsCache();
                });
            }
        }
        if (l.moves != null) {
            final int eq = l.moves.getId();
            CombatOverlay.ATTACH_LIVE.get().put(eq, c.getId());
            undo.add(() -> CombatOverlay.ATTACH_LIVE.get().remove(eq));
        }
        final List<Card> tapped = new ArrayList<>();
        if (l.tapSource != null && !l.tapSource.isTapped()) {
            tapped.add(l.tapSource);
        }
        // the judge's plan pays it, as the live activation will (staged when it wins): its sources, else the first lands
        int need = l.planIds != null ? 0 : l.mana;
        if (need > 0) {
            Failures.fail("PreCombat.apply.firstLands", "no plan paid " + l.what + ": the first untapped lands tap");
        }
        if (l.planIds != null) {
            for (int id : l.planIds) {
                final Card src = me.getGame().findById(id);
                if (src != null && src.isInZone(ZoneType.Battlefield) && !src.isTapped() && !tapped.contains(src)) {
                    tapped.add(src);
                }
            }
        }
        for (Card land : me.getCardsIn(ZoneType.Battlefield)) {
            if (need <= 0) {
                break;
            }
            if (land.isLand() && !land.isTapped() && !tapped.contains(land)) {
                tapped.add(land);
                need--;
            }
        }
        final List<Card> done = new ArrayList<>(tapped.size());
        undo.add(() -> {
            for (Card x : done) {
                x.setTapped(false);
            }
        });
        for (Card x : tapped) {
            x.setTapped(true);
            done.add(x);
        }
        return undo;
    }

    /**
     * The option to play now instead of passing toward combat, or -1. Called only when the policy passes in our
     * precombat main phase with the stack empty.
     */
    static int pick(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options, float[] logits) {
        final Player me = ctl.getPlayer();
        final List<Layer> layers = new ArrayList<>();
        for (int i = 0; i < options.size(); i++) {
            final Layer l = layerOf(i, options.get(i), g, me);
            if (l != null) {
                layers.add(l);
            }
        }
        final List<Integer> creatures = new ArrayList<>();
        final java.util.Set<Integer> hasteGiven = new java.util.HashSet<>();
        final java.util.Set<Integer> laid = new java.util.HashSet<>();
        for (Layer l : layers) {
            laid.add(l.option);
        }
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            // Creatures whose casting can change this combat are weighed too, cast on a game copy
            // (creatureScore); so is every other option that can change which attacks and blocks are possible
            // (shapesTheAttack): removing, tapping, shrinking or bouncing a creature of theirs, an Aura cast on
            // a creature, animating a land of ours, a keyword that changes blocking granted to a creature of ours.
            if (!o.isPass && o.sourceAbility != null && o.sourceAbility.isSpell()
                    && o.sourceAbility.getHostCard() != null && o.sourceAbility.getHostCard().isInZone(ZoneType.Hand)
                    && (creatureMatters(o.sourceAbility.getHostCard())
                    || entersWithHaste(o.sourceAbility.getHostCard(), me))) {
                creatures.add(i);
                if (!creatureMatters(o.sourceAbility.getHostCard())) {
                    hasteGiven.add(i);
                }
            } else if (!laid.contains(i) && shapesTheAttack(o, g, me)) {
                creatures.add(i);                          // scored as a creature is: on a copy, what doing it FIRST adds
            } else if (!laid.contains(i) && combatOnly(ctl, agent, g, me, o)) {
                creatures.add(i);                          // a combat action: only this combat can use it
            }
        }
        if (TRACE) {
            System.out.printf("  [precombat] asked: %d layers, %d casts among %d options%n", layers.size(), creatures.size(),
                    options.size());
        }
        if (layers.isEmpty() && creatures.isEmpty()) {
            return -1;
        }
        agent.windowOpened("precombat");
        SIZES.incrementAndGet(Math.min(Math.max(layers.size(), creatures.size()), SIZES.length() - 1));
        if (!hasteGiven.isEmpty()) {
            HASTE_GIVEN_OFFERED.incrementAndGet();
        }
        if (layers.size() > MAX || creatures.size() > MAX) {
            CAPPED.incrementAndGet();
            CAP_CUT.addAndGet(Math.max(0, layers.size() - MAX) + Math.max(0, creatures.size() - MAX));
        }
        layers.sort((x, y) -> Float.compare(logits[y.option], logits[x.option]));
        while (layers.size() > MAX) {
            layers.remove(layers.size() - 1);
        }
        creatures.sort((x, y) -> Float.compare(logits[y], logits[x]));
        // *** A SEARCH-ONLY OPTION IS NEVER CUT BY THE CAP. *** The policy gives it probability 0, so ranked by the policy it
        // is always last; the cap keeps the policy's preferred, and the search-only ones are searched besides them.
        final List<Integer> searchOnly = new ArrayList<>();
        for (int k = creatures.size() - 1; k >= 0; k--) {
            if (options.get(creatures.get(k)).searchOnly) {
                searchOnly.add(0, creatures.remove(k));
            }
        }
        while (creatures.size() > MAX) {
            creatures.remove(creatures.size() - 1);
        }
        creatures.addAll(searchOnly);
        {
            final List<Integer> kids = new ArrayList<>(creatures);
            for (Layer l : layers) {
                kids.add(l.option);
            }
            countVariants(0, options, kids, g, me);
        }
        final List<Integer> walkerCands = new ArrayList<>(creatures);
        for (Layer l : layers) {
            walkerCands.add(l.option);
        }
        final boolean[] planned = new boolean[options.size()];
        final float[] walker = walkerCharges(agent, ctl, g, options, walkerCands, planned);
        final float[] main2 = mainTwoCharges(agent, ctl, g, me, options, walkerCands,
                (long) g.getPhaseHandler().getTurn() * 1_000_003L + g.getRegisteredPlayers().indexOf(me) + 7L);
        for (int i = 0; i < walker.length; i++) {
            walker[i] += main2[i];                         // both are what the branch's action gives up after combat
        }
        final long t0 = System.nanoTime();
        ASKED.incrementAndGet();
        try {
            // *** ONE DECLARATION SEARCH, THE PRE-COMBAT CHOICE AT ITS ROOT (CombatSolver.searchRoot). *** Its branches:
            // nothing done, each layer, each candidate that is a trick laid before the attack. A candidate that is not a
            // trick (a creature cast, an Aura that changes control, X damage, a land animated) keeps its game copy.
            final List<CombatSolver.Branch> branches = new ArrayList<>();
            branches.add(new CombatSolver.Branch(-1, "nothing", null, null));
            for (Layer l : layers) {
                final List<Card> paid = l.mana > 0 ? CombatTricks.paySet(List.of(new CombatTricks.Use(l.sa, null, 1)),
                        CombatTricks.sources(me, l.tapSource == null ? java.util.Set.of()
                                : java.util.Set.of(l.tapSource.getId())), null) : null;
                if (paid != null) {
                    l.planIds = paid.stream().mapToInt(Card::getId).toArray();
                } else if (l.mana > 0) {
                    // a layer the judge cannot pay is no branch: laying it would tap lands no plan chose
                    if (UntapRamp.stepOf(l.sa) != null) {
                        // payable only through an untap step (Arbor Elf untapping the Forest), which UntapRamp plays
                        // live and an overlay layer cannot: the option stays the policy's
                        Failures.expected("PreCombat.layerUntapStep", "a layer payable only through an untap step");
                        continue;
                    }
                    Failures.fail("PreCombat.layerNoPlan", "a layer the judge cannot pay: " + l.what);
                    if (LAYER_NO_PLAN_PRINTED.incrementAndGet() <= 30) {
                        System.out.println("  [layer-noplan] " + l.what + " | sources "
                                + CombatTricks.sources(me, java.util.Set.of()).stream().map(x -> x.card() + (x.tapOnly()
                                ? "(tap-only)" : "")).toList() + LogTag.where(g));
                    }
                    continue;
                }
                branches.add(new CombatSolver.Branch(l.option, l.what, null, l));
            }
            final List<Integer> copies = new ArrayList<>();
            long lap = t0;
            for (int i : creatures) {
                final List<CombatTricks.Sel> sets = trickSets(ctl, options.get(i), g, me);
                if (sets == null) {
                    copies.add(i);                         // not a trick the overlay lays: its child's board is a copy
                    continue;
                }
                if (sets.isEmpty()) {
                    UNPAYABLE.incrementAndGet();           // a trick that cannot be paid: not castable, not a child
                    continue;
                }
                for (CombatTricks.Sel set : sets) {
                    branches.add(new CombatSolver.Branch(i, options.get(i).description + extraText(g, set), set, null));
                    IN_PLACE.incrementAndGet();
                }
            }
            lap = part(PART_SET, lap);
            // each set's own term first: the node's bound for it is shifted by it
            final float[] held = {Float.NaN};
            lap = System.nanoTime();
            for (CombatSolver.Branch br : branches) {
                if (br.set != null) {
                    br.shift = castShift(ctl, agent, me, br.set, held);
                }
            }
            part(PART_BOARD, lap);
            CombatSolver.searchRoot(ctl, agent, me, false, branches, GAP);
            final CombatSolver.Branch nothing = branches.get(0);
            final float none = nothing.score;
            PART_NANOS[PART_NONE].addAndGet(nothing.nanos);
            if (TRACE) {
                System.out.printf("  [precombat] turn %d, %d actions; attacking with none: %+.4f%n",
                        g.getPhaseHandler().getTurn(), layers.size(), none);
            }
            float bestV = Float.NEGATIVE_INFINITY;
            CombatSolver.Branch best = null;
            int bestOption = -1;
            String bestWhat = null;
            final long seed = (long) g.getPhaseHandler().getTurn() * 1_000_003L + g.getRegisteredPlayers().indexOf(me);
            for (CombatSolver.Branch br : branches.subList(1, branches.size())) {
                PART_NANOS[br.layer != null ? PART_LAYERS : PART_ATTACK].addAndGet(br.nanos);
                final float v = br.option >= 0 ? br.score - walker[br.option] : br.score;
                SEARCHED.incrementAndGet();
                if (TRACE) {
                    System.out.printf("  [precombat]   %s%s: %+.4f%s%n", br.what, br.layer != null ? " (layer)" : " (in place)",
                            v, br.cut ? " (cut: at most this)" : "");
                }
                if (br.set != null && VERIFY) {
                    lap = System.nanoTime();
                    verify(agent, ctl, g, "precombat", br.what, v,
                            creatureScore(ctl, agent, g, me, options.get(br.option), seed + br.option * 7_919L,
                                    Float.NEGATIVE_INFINITY));
                    part(PART_VERIFY, lap);
                }
                if (ROOT_AUDIT) {
                    rootAudit(ctl, agent, me, br);
                }
                if (!Float.isNaN(v) && v > bestV) {
                    bestV = v;
                    best = br;
                    bestOption = br.option;
                    bestWhat = br.what;
                }
            }
            if (ROOT_AUDIT) {
                rootAudit(ctl, agent, me, nothing);
            }
            // the node's further children, on copy boards: each against the bound its siblings set
            float bar = Float.isNaN(none) ? Float.NEGATIVE_INFINITY : (float) (none + GAP);
            if (bestV > bar) {
                bar = bestV;
            }
            // *** NO GAP FOR WHAT THE PLAN AFTER COMBAT DOES ANYWAY. *** GAP keeps an action from being played on a margin
            // the two valuations (the overlay's, the copy's) cannot tell from noise, because acting early can cost. A
            // walker's activation that is its best use after combat anyway (planned: walkerCharges) costs nothing to move
            // before combat -- the same loyalty, the same effect -- and before combat it can only add to the attack
            // (Kaito's +1 making an attacker unblockable). So it is played whenever it is at least as good as attacking
            // without it: its bar is the siblings' best and nothing, not nothing plus GAP.
            final float barPlanned = Float.isNaN(none) ? Float.NEGATIVE_INFINITY : Math.max(none, bestV);
            boolean bestPlanned = false;
            byte bestColour = 0;
            ManaPlans.Commitment bestPlan = null;
            for (int i : copies) {
                final byte[] colours = colourBranches(options.get(i).sourceAbility, me);
                final List<ManaPlans.Commitment> plans = convokePlans(options.get(i), g, me);
                if (plans != null) {
                    CONVOKE_SEARCHED.incrementAndGet();
                }
                for (int pi = 0; pi < (plans == null ? 1 : plans.size()); pi++) {
                final ManaPlans.Commitment pp = plans == null ? null : plans.get(pi);
                final String paid = pp == null ? "" : " convoking " + convokeNames(g, pp);
                for (int ci = 0; ci < Math.max(1, colours.length); ci++) {
                    final byte colour = colours.length == 0 ? 0 : colours[ci];
                    lap = System.nanoTime();
                    if (pp != null) {
                        PLAN_OVERRIDE.set(pp);
                    }
                    final float v;
                    try {
                        v = creatureScore(ctl, agent, g, me, options.get(i), seed + i * 7_919L + ci + pi * 104_729L,
                                (planned[i] ? Math.max(barPlanned, bestV) : bar) + walker[i], colour)
                                - walker[i];
                    } finally {
                        PLAN_OVERRIDE.remove();
                    }
                    part(PART_COPY, lap);
                    if (TRACE) {
                        System.out.printf("  [precombat]   %s%s (copy): %+.4f after a walker charge of %.4f, against the bar"
                                + " %+.4f (nothing %+.4f, gap %.3f)%n", options.get(i).description, paid, v, walker[i],
                                planned[i] ? Math.max(barPlanned, bestV) : bar, none, planned[i] ? 0.0 : GAP);
                    }
                    SEARCHED.incrementAndGet();
                    if (TRACE && colour != 0) {
                        System.out.printf("  [precombat]   %s choosing %s: %+.4f%n", options.get(i).description,
                                forge.card.MagicColor.toLongString(colour), v);
                    }
                    if (Float.isNaN(v)) {
                        continue;
                    }
                    final float myBar = planned[i] ? Math.max(barPlanned, bestV) : bar;
                    if (planned[i] ? v < myBar : v <= myBar) {
                        COPY_CUT.incrementAndGet();        // cut by its siblings' bound: at most the bar, never played
                        continue;
                    }
                    bar = Math.max(bar, v);
                    if (!Float.isNaN(v) && (v > bestV || (planned[i] && v >= bestV && bestOption < 0))) {
                        bestV = v;
                        bestPlanned = planned[i];
                        best = null;
                        bestOption = i;
                        bestColour = colour;
                        bestPlan = pp;
                        bestWhat = options.get(i).description + paid + (colour == 0 ? ""
                                : " choosing " + forge.card.MagicColor.toLongString(colour));
                    }
                }
                }
            }
            final int turn = g.getPhaseHandler().getTurn();
            if (bestOption < 0 || Float.isNaN(none) || bestV - none < (bestPlanned ? 0 : GAP)) {
                // nothing wins: the line is to attack as the nothing branch found, and that search is the declaration
                ctl.preLine = new Line(turn, -1, -1, nothing.search, boardStamp(g));
                agent.lineAt(-1);
                return -1;
            }
            PLAYED.incrementAndGet();
            if (bestPlan != null && best == null) {
                // the convoke set the attack search kept its attackers with is the one the live cast pays
                if (bestPlan != ctl.spellPlanFor(options.get(bestOption).moveId)) {
                    CONVOKE_CHANGED.incrementAndGet();
                }
                ctl.replaceSpellPlan(options.get(bestOption).moveId, bestPlan);
            }
            if (walker[bestOption] > main2[bestOption]) {
                WALKER_CHARGED_PLAYED.incrementAndGet();
            }
            if (main2[bestOption] > 0f) {
                MAIN2_CHARGED_PLAYED.incrementAndGet();
            }
            if (hasteGiven.contains(bestOption)) {
                HASTE_GIVEN_PLAYED.incrementAndGet();
            }
            fired(agent.gameId(), ctl.seatIndex(), turn, "precombat", bestWhat, bestV, none);
            if (LINES.incrementAndGet() <= 60) {
                System.out.printf("PRECOMBAT game %d turn %d: %s before attacking (%+.3f) over attacking with none (%+.3f)%n",
                        agent.gameId(), turn, bestWhat, bestV, none);
            }
            // a branch of the root: its search is the declaration once the cast has resolved; a copy candidate's search
            // ran on a copy, so its line declares by a fresh search
            final Card host = options.get(bestOption).sourceAbility.getHostCard();
            ctl.preLine = new Line(turn, bestOption, host == null ? -1 : host.getId(), best == null ? null : best.search, null);
            if (best != null && host != null) {
                stageChoices(ctl, agent, host.getId(), best.set);
            }
            if (best == null && host != null && bestColour != 0) {
                ctl.stageColour(host.getId(), bestColour);  // the colour this branch was valued with, for its resolution
            }
            if (ROOT_AUDIT && best != null) {
                ctl.preLine.what = bestWhat;
                ctl.preLine.model = modelRead(ctl, agent, me, g, best);
                if (best.set != null) {
                    final CombatOverlay m = new CombatSolver(ctl, agent, me).modelBoard(best.set);
                    ctl.preLine.modelInput = m.apply(() -> agent.judgeInput(g, ctl.seatIndex()));
                }
            }
            agent.lineAt(bestOption);
            return bestOption;
        } finally {
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    // ---- MEASUREMENT: target variants among a window's children, and those a plain dominance check orders

    /** Per window (0 ours, 1 theirs): windows, children, children whose ability has other targets here, dominated ones. */
    static final java.util.concurrent.atomic.AtomicLongArray VAR = new java.util.concurrent.atomic.AtomicLongArray(8);

    private static final forge.game.keyword.Keyword[] COMBAT_KW = {forge.game.keyword.Keyword.FLYING,
            forge.game.keyword.Keyword.REACH, forge.game.keyword.Keyword.FIRST_STRIKE,
            forge.game.keyword.Keyword.DOUBLE_STRIKE, forge.game.keyword.Keyword.DEATHTOUCH,
            forge.game.keyword.Keyword.LIFELINK, forge.game.keyword.Keyword.TRAMPLE, forge.game.keyword.Keyword.VIGILANCE,
            forge.game.keyword.Keyword.INDESTRUCTIBLE, forge.game.keyword.Keyword.MENACE};

    /** A creature whose combat is its power, toughness and these keywords alone: no triggers, statics or abilities. */
    static boolean plainCreature(Card c) {
        if (c == null || !c.isCreature() || !c.getTriggers().isEmpty() || !c.getStaticAbilities().isEmpty()) {
            return false;
        }
        for (SpellAbility sa : c.getSpellAbilities()) {
            if (sa.isActivatedAbility() && !sa.isManaAbility()) {
                return false;
            }
        }
        int known = 0;
        for (forge.game.keyword.Keyword k : COMBAT_KW) {
            if (c.hasKeyword(k)) {
                known++;
            }
        }
        int all = 0;
        for (forge.game.keyword.KeywordInterface k : c.getKeywords()) {
            all++;
        }
        return all == known;
    }

    /** Y at least X in every combat respect: power, toughness, and every combat keyword X has. */
    private static boolean atLeast(Card y, Card x) {
        if (y.getNetPower() < x.getNetPower() || y.getNetToughness() < x.getNetToughness()) {
            return false;
        }
        for (forge.game.keyword.Keyword k : COMBAT_KW) {
            if (x.hasKeyword(k) && !y.hasKeyword(k)) {
                return false;
            }
        }
        return true;
    }

    static void countVariants(int w, List<ExternalDecisionOption> options, List<Integer> kids, Game g, Player me) {
        VAR.incrementAndGet(4 * w);
        VAR.addAndGet(4 * w + 1, kids.size());
        final java.util.Map<String, List<Card>> byAbility = new java.util.HashMap<>();
        for (int i : kids) {
            final ExternalDecisionOption o = options.get(i);
            if (o.sourceAbility == null || o.secondaryIsPlayerEntity || o.secondaryEntityId < 0) {
                continue;
            }
            final Card host = o.sourceAbility.getHostCard();
            final Card t = g.findById(o.secondaryEntityId);
            if (host == null || t == null) {
                continue;
            }
            byAbility.computeIfAbsent(host.getId() + "|" + o.sourceAbility.getDescription(), k -> new ArrayList<>()).add(t);
        }
        for (List<Card> ts : byAbility.values()) {
            if (ts.size() < 2) {
                continue;
            }
            VAR.addAndGet(4 * w + 2, ts.size());
            for (int a = 0; a < ts.size(); a++) {
                final Card x = ts.get(a);
                if (me.equals(x.getController()) || !plainCreature(x)) {
                    continue;
                }
                for (int b = 0; b < ts.size(); b++) {
                    final Card y = ts.get(b);
                    if (b == a || y == x || me.equals(y.getController()) || !plainCreature(y) || !atLeast(y, x)) {
                        continue;
                    }
                    if (atLeast(x, y) && b > a) {
                        continue;                          // equal in every respect: the first of them is kept
                    }
                    VAR.incrementAndGet(4 * w + 3);
                    break;
                }
            }
        }
    }

    static String variantReport() {
        final StringBuilder b = new StringBuilder();
        for (int w = 0; w < 2; w++) {
            b.append(String.format("  TARGET VARIANTS (%s window): %,d windows, %,d children, %,d of them one ability aimed at"
                            + " several creatures, %,d of those dominated by another target (plain creatures: power,"
                            + " toughness, combat keywords)%n", w == 0 ? "our" : "their", VAR.get(4 * w), VAR.get(4 * w + 1),
                    VAR.get(4 * w + 2), VAR.get(4 * w + 3)));
        }
        return b.toString();
    }

    /**
     * What laying {@code set} alone does to our board, on the logit scale: a set's score is the attack after it less
     * this, so it is credited only with what it does to the combat . {@code held}: our board
     * with nothing laid, valued once per window. Each board is valued by a solver of its own: the value memo's key does
     * not tell a spent card from a kept one.
     */
    static float castShift(ExternalController ctl, NetAgent agent, Player me, CombatTricks.Sel set, float[] held) {
        if (Float.isNaN(held[0])) {
            held[0] = new CombatSolver(ctl, agent, me).dryBoardValue(null);
        }
        final float cast = new CombatSolver(ctl, agent, me).dryBoardValue(set);
        final float shift = charged(logit(cast) - logit(held[0]));
        if (TRACE) {
            System.out.printf("  [precombat]   %s: laying it alone %+.4f (held %+.4f), shift %+.4f%n", set.describe(), cast,
                    held[0], shift);
        }
        return shift;
    }

    /**
     * -Daz.precombatrootaudit (MEASUREMENT): each branch of the root searched again the old way, by a solver of its own
     * with nothing shared, and the two attack values compared. Equal unless a live-card answer the branches share
     * (CombatSolver.Live) was not one.
     */
    static final boolean ROOT_AUDIT = AzFlags.on("precombatrootaudit");
    static final AtomicLong ROOT_AUDITED = new AtomicLong();
    static final AtomicLong ROOT_MISMATCH = new AtomicLong();

    // ---- -Daz.precombatrootaudit: the board a played branch modelled against the real one after it

    static final AtomicLong MODEL_AUDITED = new AtomicLong();
    static final AtomicLong MODEL_DIFFERED = new AtomicLong();

    /** The board the winning branch modelled, read as boardRead reads it: its overlay installed, or its layer on. */
    private static java.util.Map<String, String> modelRead(ExternalController ctl, NetAgent agent, Player me, Game g,
                                                           CombatSolver.Branch best) {
        try {
            if (best.layer != null) {
                final List<Runnable> undo = apply(best.layer, me);
                try {
                    return boardRead(g);
                } finally {
                    for (int k = undo.size() - 1; k >= 0; k--) {
                        undo.get(k).run();
                    }
                }
            }
            final CombatOverlay m = new CombatSolver(ctl, agent, me).modelBoard(best.set);
            return m.apply(() -> boardRead(g));
        } catch (RuntimeException e) {
            Failures.fail("PreCombat.modelRead", e);
            return null;
        }
    }

    /**
     * What the encoder reads of the board, per player and zone, through the overlay installed now (none: the live
     * board): life, every card of the battlefield (tapped, power/toughness, damage, pinned, what it is attached to),
     * hand, graveyard and exile, and the library's size.
     */
    static java.util.Map<String, String> boardRead(Game g) {
        final java.util.Map<String, String> out = new java.util.TreeMap<>();
        for (Player p : g.getRegisteredPlayers()) {
            final String who = "seat " + g.getRegisteredPlayers().indexOf(p);
            out.put(who + " life", String.valueOf(CombatOverlay.life(p)));
            for (ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Hand, ZoneType.Graveyard, ZoneType.Exile}) {
                final List<String> cs = new ArrayList<>();
                for (Card c : CombatOverlay.cardsIn(p, z)) {
                    final StringBuilder sb = new StringBuilder(c.getName()).append('#').append(c.getId());
                    if (z == ZoneType.Battlefield) {
                        sb.append(CombatOverlay.isTapped(c) ? " T" : "");
                        if (c.isCreature()) {
                            sb.append(' ').append(CombatOverlay.power(c)).append('/').append(CombatOverlay.toughness(c));
                            if (CombatOverlay.damage(c) > 0) {
                                sb.append(" d").append(CombatOverlay.damage(c));
                            }
                        }
                        final Integer moved = CombatOverlay.attachedOverride(c);   // as the encoder reads it
                        final Card on = moved != null ? null : CombatTricks.attachedTo(c);
                        sb.append(moved != null ? " on #" + moved : on == null ? "" : " on #" + on.getId());
                    }
                    cs.add(sb.toString());
                }
                java.util.Collections.sort(cs);
                out.put(who + " " + z, String.join("; ", cs));
            }
            out.put(who + " library", String.valueOf(CombatOverlay.cardsIn(p, ZoneType.Library).size()));
        }
        return out;
    }

    /** Every place the modelled board and the real one read differently, one line each (zones: only the cards that differ). */
    private static void modelDiff(ExternalController ctl, Line l, java.util.Map<String, String> real) {
        MODEL_AUDITED.incrementAndGet();
        final List<String> diffs = new ArrayList<>();
        for (String k : real.keySet()) {
            final String a = l.model.getOrDefault(k, "");
            final String b = real.get(k);
            if (a.equals(b)) {
                continue;
            }
            if (k.endsWith("life") || k.endsWith("library")) {
                diffs.add(k + ": modelled " + a + ", real " + b);
                continue;
            }
            final java.util.Set<String> ma = new java.util.TreeSet<>(a.isEmpty() ? List.of() : List.of(a.split("; ")));
            final java.util.Set<String> mb = new java.util.TreeSet<>(b.isEmpty() ? List.of() : List.of(b.split("; ")));
            final java.util.Set<String> onlyA = new java.util.TreeSet<>(ma);
            onlyA.removeAll(mb);
            final java.util.Set<String> onlyB = new java.util.TreeSet<>(mb);
            onlyB.removeAll(ma);
            diffs.add(k + ": modelled only " + onlyA + ", real only " + onlyB);
        }
        if (!diffs.isEmpty()) {
            MODEL_DIFFERED.incrementAndGet();
            final StringBuilder sb = new StringBuilder("PRECOMBAT MODEL DIFF turn ").append(l.turn).append(" after ")
                    .append(l.what).append(':');
            for (String d : diffs) {
                sb.append(System.lineSeparator()).append("    ").append(d);
            }
            System.out.println(sb);
        }
    }

    static final AtomicLong COMMIT_AUDITED = new AtomicLong();
    static final AtomicLong COMMIT_MISMATCH = new AtomicLong();

    /** The line's declared attack value against a search of the same board made at the declaration. */
    static void commitAudit(float declared, float fresh, int game, int turn) {
        COMMIT_AUDITED.incrementAndGet();
        if (Float.compare(declared, fresh) != 0 && COMMIT_MISMATCH.incrementAndGet() <= 30) {
            System.out.printf("PRECOMBAT COMMIT AUDIT: game %d turn %d: declared %+.6f, searched now %+.6f%n", game, turn,
                    declared, fresh);
        }
    }

    static void rootAudit(ExternalController ctl, NetAgent agent, Player me, CombatSolver.Branch br) {
        final List<Runnable> undo = br.layer == null ? List.of() : apply(br.layer, me);
        final float alone;
        try {
            alone = new CombatSolver(ctl, agent, me).dryAttackValue(br.set);
        } finally {
            for (int k = undo.size() - 1; k >= 0; k--) {
                undo.get(k).run();
            }
        }
        ROOT_AUDITED.incrementAndGet();
        if (br.cut) {
            // a cut child must be one that could not win: searched alone, its score is at most the bound it was cut at
            if (logit(alone) - br.shift > br.bar && ROOT_MISMATCH.incrementAndGet() <= 30) {
                System.out.printf("PRECOMBAT ROOT AUDIT: %s was cut at %+.6f but scores %+.6f alone%n", br.what, br.bar,
                        logit(alone) - br.shift);
            }
            return;
        }
        if (Float.compare(alone, br.attack) != 0) {
            if (ROOT_MISMATCH.incrementAndGet() <= 30) {
                System.out.printf("PRECOMBAT ROOT AUDIT: %s searched in the root %+.6f, alone %+.6f%n", br.what, br.attack, alone);
            }
        }
    }

    // ---- the line

    /**
     * *** THE ROOT'S LINE IS PLAYED, NOT RE-DECIDED. *** What the pre-combat root chose this turn: the option it plays
     * (-1: nothing) and the search whose declaration it is (null: a copy candidate's, declared by a fresh search). Until
     * attackers are declared our seat follows it -- Bind passes our stops before the policy runs ({@link #bindsOurTurn})
     * -- and the declaration is that search's ({@link CombatSolver#commitAttack}), unless something the line did not
     * choose happens first: an item on the stack other than the line's own cast (a response, a trigger), or a board that
     * is no longer the one the line settled on ({@link #boardStamp}: a special action, a mana ability's cost). Then the
     * line is dropped, and the policy and a fresh declaration search take over.
     */
    static final class Line {
        final int turn;
        final int option;
        /** The played option's source card, which the cast's stack item names. */
        final int hostId;
        final CombatSolver decl;
        boolean castSeen;
        /** The board the line settled on: at the window when it plays nothing, once its cast has resolved otherwise. */
        Long stamp;
        boolean valid = true;
        /** -Daz.precombatrootaudit: what its branch modelled, as the encoder reads it (boardRead), and what it plays. */
        java.util.Map<String, String> model;
        /** -Daz.precombatrootaudit: the judge's encoded input of its modelled board (NetAgent.judgeInput). */
        Object[] modelInput;
        String what;

        Line(int turn, int option, int hostId, CombatSolver decl, Long stamp) {
            this.turn = turn;
            this.option = option;
            this.hostId = hostId;
            this.decl = decl;
            this.stamp = stamp;
        }
    }

    static final AtomicLong LINE_PASSED = new AtomicLong();
    static final AtomicLong LINE_DROPPED = new AtomicLong();
    static final AtomicLong LINE_DECLARED = new AtomicLong();
    static final AtomicLong LINE_RESEARCHED = new AtomicLong();

    /** Bind on our turn: true when this stop passes because the line holds; false hands it to the policy. */
    static boolean bindsOurTurn(ExternalController ctl) {
        final Line l = ctl.preLine;
        final Game g = ctl.getGame();
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        if (l == null || !l.valid || ph.getTurn() != l.turn
                || (ph.getPhase() != forge.game.phase.PhaseType.MAIN1 && ph.getPhase() != forge.game.phase.PhaseType.COMBAT_BEGIN)) {
            return false;
        }
        if (!g.getStack().isEmpty()) {
            final forge.game.spellability.SpellAbilityStackInstance top = g.getStack().peek();
            final boolean ours = top != null && ctl.getPlayer().equals(top.getActivatingPlayer())
                    && !top.isTrigger() && top.getSourceCard() != null && top.getSourceCard().getId() == l.hostId;
            if (l.option >= 0 && !l.castSeen && ours && g.getStack().size() == 1) {
                l.castSeen = true;                         // the line's own cast: let it resolve
                LINE_PASSED.incrementAndGet();
                return true;
            }
            l.valid = false;                               // a response or a trigger: not the board the line searched
            LINE_DROPPED.incrementAndGet();
            return false;
        }
        if (l.option >= 0 && !l.castSeen) {
            return false;                                  // the decision that makes the line's cast
        }
        if (l.stamp == null) {
            l.stamp = boardStamp(g);                       // its cast has resolved: this is the board the line goes on
        }
        LINE_PASSED.incrementAndGet();
        return true;
    }

    /**
     * Order-free signature of what a declaration reads that can change without a stack item: every permanent (id,
     * controller, tapped; a creature's power and toughness), life totals, hand sizes, mana pools, and the stack's size.
     */
    static long boardStamp(Game g) {
        long st = 0L;
        for (Card c : g.getCardsIn(ZoneType.Battlefield)) {
            long h = c.getId() * 0x9E3779B97F4A7C15L + (c.getController() == null ? 0 : c.getController().getId())
                    * 0x27D4EB2F165667C5L + (c.isTapped() ? 0x94D049BB133111EBL : 0L);
            if (c.isCreature()) {
                h += c.getNetPower() * 0xC2B2AE3D27D4EB4FL + c.getNetToughness() * 0x165667B19E3779F9L;
            }
            h ^= h >>> 29;
            st += h * 0xBF58476D1CE4E5B9L;
        }
        for (Player p : g.getPlayers()) {
            long h = p.getId() * 0x632BE59BD9B4E019L + p.getLife() * 0x85157AF5L
                    + p.getCardsIn(ZoneType.Hand).size() * 0x9E3779B1L + p.getManaPool().totalMana() * 0x7FEB352DL;
            h ^= h >>> 31;
            st += h * 0x94D049BB133111EBL;
        }
        return st * 31 + g.getStack().size();
    }

    /**
     * At our declaration: the line's own search, if the line still holds on the board it settled on; else null (the
     * declaration is searched afresh). The line is used once.
     */
    static CombatSolver lineDecl(ExternalController ctl, NetAgent agent) {
        final Line l = ctl.preLine;
        ctl.preLine = null;
        final Game g = ctl.getGame();
        if (l == null || l.decl == null) {
            return null;
        }
        if (!l.valid || l.turn != g.getPhaseHandler().getTurn() || (l.option >= 0 && !l.castSeen) || l.stamp == null
                || l.stamp != boardStamp(g)) {
            LINE_RESEARCHED.incrementAndGet();
            return null;
        }
        if (l.model != null) {
            modelDiff(ctl, l, boardRead(g));
        }
        if (l.modelInput != null && agent != null) {
            final Object[] real = agent.judgeInput(g, ctl.seatIndex());
            final String d = real == null ? "" : NetAgent.inputDiff(l.modelInput, real);
            if (!d.isEmpty()) {
                System.out.println("PRECOMBAT INPUT DIFF turn " + l.turn + " after " + l.what + ":" + d);
            }
        }
        LINE_DECLARED.incrementAndGet();
        return l.decl;
    }

    /**
     * *** ONLY WHAT CHANGES THIS COMBAT. *** Can {@code o}, done before attackers are declared, change which attacks and
     * blocks are possible? It takes a creature of theirs that could block out of the combat (a kill, tap, bounce, blink
     * or pin: {@link CombatTricks#preCombat}; a control-changing Aura; X damage, whose X the option carries), animates a
     * land of ours, or grants a creature of ours a keyword that changes blocking ({@link #shapesCombat}), by a spell, an
     * ability or an Aura. Anything else -- damage or a shrink that does not kill, a pump or a shield, an Aura that does
     * not hold the creature out, anything aimed at a creature that cannot block anyway -- does not change this combat:
     * an instant is as good after blocks, and when to cast the rest is the policy's decision, not this window's.
     */
    static boolean shapesTheAttack(ExternalDecisionOption o, Game g, Player me) {
        if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || o.sourceAbility.isLandAbility()
                || o.sourceAbility.isManaAbility()) {
            return false;
        }
        final SpellAbility sa = o.sourceAbility;
        final Card host = sa.getHostCard();
        if (host == null) {
            return false;
        }
        // a land already animated this turn is a creature now: animating it again changes nothing
        if (sa.getApi() == ApiType.Animate && host.isLand() && !host.isCreature() && me.equals(host.getController())
                && sa.hasParam("Types") && sa.getParam("Types").contains("Creature")) {
            return true;
        }
        // a permanent of ours that makes itself a creature (Gideon Jura's 0) attacks this turn unless it arrived this turn
        if (animatesItself(sa) && !host.isCreature() && me.equals(host.getController()) && !host.hasSickness()) {
            return true;
        }
        final Card t = o.secondaryIsPlayerEntity || o.secondaryEntityId < 0 ? null : g.findById(o.secondaryEntityId);
        if (t == null && massShapes(sa, me)) {
            return true;                                   // creatures of ours given evasion or protection all at once
        }
        if (t == null && massShrink(sa)) {
            return true;                                   // a sweeper (Shrivel): its blockers, killed or shrunk
        }
        if (t == null && !reflexiveTargets(sa, g, me).isEmpty()) {
            return true;                                   // a "when you do" tap or kill of a creature that could block
        }
        if (t == null || !t.isCreature() || !t.isInZone(ZoneType.Battlefield)) {
            // no creature aimed at: a rule on many creatures at once (Seismic Stomp, Sleep, Predatory Rampage's must-block)
            // or on its own source (Harbor Bandit), or a creature target in a later link (Tectonic Rift aims at a land)
            return chainRulesBlocking(sa, me, g, o);
        }
        if (!me.equals(t.getController())) {
            // only a creature that could block this combat (a tapped one cannot), and only taken out of it
            // a fight option (FightSearch) is offered only when it kills its victim: it takes a blocker out, as a kill does
            return forge.game.combat.CombatUtil.canBlock(t) && (CombatTricks.preCombat(sa, t, me) != null
                    || soleAnswer(o, g, me) >= 0
                    || o.fighterKey >= 0
                    || (sa.isSpell() && host.isAura() && (auraStatic(host, "GainControl") || attachRulesBlocking(host)))
                    || (sa.getApi() == ApiType.DealDamage && "X".equals(sa.getParam("NumDmg")))
                    || chainRulesBlocking(sa, me, g, o, THEIR_BLOCK_RULE));
        }
        if (ExternalController.heldByOpponent(t, me)) {
            return true;                                   // freeing it (the Aura off, an Ice Cage broken), on a copy
        }
        // *** AIMED AT A CREATURE OF OURS, IT SHAPES THIS COMBAT ONLY THROUGH THAT CREATURE'S ATTACK. *** (Rogue's Passage
        // on a creature that arrived this turn.) One that cannot attack now is changed for nothing this combat can use,
        // unless the option itself gives it haste.
        if (!forge.game.combat.CombatUtil.canAttack(t) && !grantsHaste(sa, host)) {
            return false;
        }
        if (chainRulesBlocking(sa, me, g, o) || ((sa.isSpell() && host.isAura() || equips(sa, host))
                && attachRulesBlocking(host))) {
            return true;                                   // ours made unblockable, or a lure
        }
        if (sa.isSpell() && host.isAura()) {
            for (StaticAbility st : host.getStaticAbilities()) {
                for (String k : keywords(st.getParam("AddKeyword"))) {
                    if (shapesCombat(k)) {
                        return true;
                    }
                }
            }
            return false;
        }
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.Pump || x.getApi() == ApiType.PumpAll) {
                for (String k : keywords(x.getParam("KW"))) {
                    if (shapesCombat(k)) {
                        return true;
                    }
                }
            }
            if (x.getApi() == ApiType.Protection && (fixedProtectionShapes(x, me) || colourBranches(sa, me).length > 0)) {
                return true;                               // a colour some creature of theirs could block with
            }
        }
        // a sorcery-speed pump of a creature of ours that can attack now (Liliana of the Dark Realms' +X/+X, Ajani
        // Steadfast's +1, Ajani, Caller of the Pride's counter): only ever before combat, so only this root can weigh it
        if (sorcerySpeed(sa) && forge.game.combat.CombatUtil.canAttack(t)
                && (raisesOurCreature(sa) || soleAnswer(o, g, me) >= 0)) {
            return true;
        }
        return false;
    }

    /** Does {@code sa}'s chain, or Aura or Equipment {@code host}'s static on what it is attached to, grant haste? */
    private static boolean grantsHaste(SpellAbility sa, Card host) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.Pump || x.getApi() == ApiType.PumpAll) {
                for (String k : keywords(x.getParam("KW"))) {
                    if (k.trim().equalsIgnoreCase("Haste")) {
                        return true;
                    }
                }
            }
        }
        if (host.isAura() || host.isEquipment()) {
            for (StaticAbility st : host.getStaticAbilities()) {
                for (String k : keywords(st.getParam("AddKeyword"))) {
                    if (k.trim().equalsIgnoreCase("Haste")) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /** Can {@code sa} be played only when a sorcery could (a sorcery, a planeswalker's loyalty ability, an ability
     *  restricted to sorcery speed)? Such an option is gone once combat begins: the after-blocks search never sees it. */
    static boolean sorcerySpeed(SpellAbility sa) {
        if (sa == null) {
            return false;
        }
        if (sa.isPwAbility()) {
            return true;
        }
        if (sa.isSpell()) {
            return sa.getHostCard() != null && sa.getHostCard().isSorcery();
        }
        return sa.getRestrictions() != null && sa.getRestrictions().isSorcerySpeed();
    }

    /** Does {@code sa}'s chain raise a creature's power or put +1/+1 counters on it? */
    private static boolean raisesOurCreature(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.Pump || x.getApi() == ApiType.PumpAll) {
                final String a = x.getParamOrDefault("NumAtt", "").trim();
                if (a.startsWith("+") && !a.equals("+0")) {
                    return true;
                }
                for (String k : keywords(x.getParam("KW"))) {
                    if (k.contains("Double Strike") || k.contains("First Strike") || k.contains("Trample")) {
                        return true;
                    }
                }
            }
            if ((x.getApi() == ApiType.PutCounter || x.getApi() == ApiType.PutCounterAll)
                    && "P1P1".equals(x.getParam("CounterType"))) {
                return true;
            }
        }
        return false;
    }

    /**
     * *** A COMBAT ACTION: AN EFFECT THAT CHANGES THIS TURN AND NOTHING AFTER IT. *** (Overrun, Overwhelm, Overwhelming
     * Stampede, Seismic Stomp, Gideon Jura's 0, Liliana of the Dark Realms' +X/+X on our creature.) It is worth only
     * what it changes about this turn's combat, so before combat the attack search decides it (a root branch valued
     * after the turn ends, creatureScore) and the policy's own pick of it goes to the root (NetAgent); after combat it
     * changes nothing and the fizzle veto strikes it. Measured, never read from the script: the option is cast alone on
     * a copy and resolved, the board compared with the live one (Fizzle.change) once now and once after the copy's turn
     * has ended as Forge's cleanup ends it (endTurnOnCopy: pumps, keywords and effect cards gone) -- a combat action
     * changed something now and nothing that is left after cleanup. Sorcery speed only: an instant is the after-blocks
     * search's.
     *
     * <p>Cataloged per ability and the side it is aimed at (CATALOG): what lasts is the ability's, not the board's, once
     * what it killed is left out of the comparison (a -X/-X, a ping: a kill is the board's). Whether it kills HERE is
     * read from the option, never a copy (killsHere): a shrink or ping that kills is removal and not a combat action; one
     * that does not (a blocker shrunk for this combat) is.
     */
    static boolean combatOnly(ExternalController ctl, NetAgent agent, Game live, Player me, ExternalDecisionOption o) {
        if (o == null || o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || !sorcerySpeed(o.sourceAbility)) {
            return false;
        }
        final SpellAbility sa = o.sourceAbility;
        final Card host = sa.getHostCard();
        if (host == null) {
            return false;
        }
        String side = "none";
        if (!o.secondaryIsPlayerEntity && o.secondaryEntityId >= 0) {
            final Card t = live.findById(o.secondaryEntityId);
            side = t == null ? "?" : me.equals(t.getController()) ? "ours" : "theirs";
        }
        final String key = host.getName() + "|" + sa.getDescription() + "|" + side;
        final Boolean known = CATALOG.get(key);
        if (known != null) {
            return known && !killsHere(o, live, me);
        }
        final CopyProbe.Saved saved = CopyProbe.saveSimulating();
        try {
            CopyProbe.simulate();
            CopyProbe.seed(key.hashCode());
            final Fizzle.Snap now = Fizzle.snap(live);
            final Object[] cast = copyWith(ctl, live, me, o);
            if (cast == null) {
                return false;                              // not castable on a copy: not cataloged, the policy's
            }
            final Fizzle.Snap after = Fizzle.snap((Game) cast[0]);
            endTurnOnCopy((Game) cast[0]);
            final Fizzle.Snap afterEnd = Fizzle.snap((Game) cast[0]);
            final java.util.Set<Integer> paid = new java.util.HashSet<>();
            final ManaPlans.Commitment plan = ctl.spellPlanFor(o.moveId);
            if (plan != null) {
                for (int id : plan.cardIds) {
                    paid.add(id);
                }
                for (int id : plan.convokeIds) {
                    paid.add(id);
                }
            }
            // *** ONLY A SHRINK OR DAMAGE KILL IS LEFT OUT. *** Whether a -X/-X or a ping kills depends on the board, and
            // a kill here is read per option (killsHere); anything else that takes a permanent off the battlefield (a
            // bounce: Void Snare, Jace, the Living Guildpact's -3; an exile; a destroy) is a lasting change on every
            // board, and leaving it out made it a combat action that the main-2 veto struck every time.
            final java.util.Set<Integer> killed = killsByStatsOrDamage(sa)
                    ? Fizzle.gone(now, afterEnd, host.getId()) : java.util.Set.of();
            final boolean changedNow = Fizzle.changedAtAll(now, after, host.getId(), paid) || !killed.isEmpty();
            final boolean lasts = Fizzle.change(now, afterEnd, host.getId(), paid, false, killed) != null;
            final boolean verdict = changedNow && !lasts;
            CATALOG.put(key, verdict);
            CATALOGED.incrementAndGet();
            final boolean kills = killsHere(o, live, me);
            if (TRACE) {
                System.out.printf("  [combatonly] %s: %s (now %s, lasting apart from kills %s, kills here %s)%n", key,
                        verdict && !kills ? "a combat action" : verdict ? "a combat action, but it kills here: removal"
                        : "not", changedNow, lasts, kills);
            }
            return verdict && !kills;
        } catch (RuntimeException e) {
            Failures.fail("PreCombat.combatOnly", e);
            return false;
        } finally {
            saved.restore();
        }
    }

    /**
     * Does option {@code o} kill its target on this board? Read from the option itself: its effect's kill feature
     * (CandidateFeatures effect_kills_target, the trick catalogue's reading of its damage and shrink against the target),
     * or, for a shrink that is the one answer meant of a choice its resolution asks (Liliana of the Dark Realms' -X/-X,
     * soleAnswer), X against the target's toughness left.
     */
    static boolean killsHere(ExternalDecisionOption o, Game g, Player me) {
        try {
            final float[] af = o.actionFeatures();
            if (af != null && af[CandidateFeatures.INTERACT_OFF + 15] != 0) {
                return true;
            }
        } catch (RuntimeException e) {
            Failures.fail("PreCombat.killsHere.features", e);
        }
        for (SpellAbility x = o.sourceAbility; x != null; x = x.getSubAbility()) {
            final String nd = x.getParamOrDefault("NumDef", "").trim();
            if (x.getApi() != ApiType.PumpAll || !nd.startsWith("-") || !x.hasParam("ValidCards")) {
                continue;
            }
            final Card host = o.sourceAbility.getHostCard();
            final int amount = forge.game.ability.AbilityUtils.calculateAmount(host, nd.substring(1).trim(), x);
            for (Card c : forge.game.card.CardLists.getValidCards(g.getCardsIn(ZoneType.Battlefield),
                    x.getParam("ValidCards").split(","), me, host, x)) {
                if (c.isCreature() && !c.hasKeyword(forge.game.keyword.Keyword.INDESTRUCTIBLE)
                        && amount >= c.getNetToughness() - c.getDamage()) {
                    return true;                           // a sweeper that kills here: removal
                }
            }
        }
        final int ans = soleAnswer(o, g, me);
        if (ans < 0) {
            return false;
        }
        final Card t = g.findById(o.secondaryEntityId);
        final String script = TargetSearch.ourAnswers(o.sourceAbility).get(ans).script();
        final java.util.regex.Matcher m = java.util.regex.Pattern.compile("NumDef\\$\\s*-\\s*(\\w+)").matcher(script);
        if (t == null || !m.find()) {
            return false;
        }
        final int x = forge.game.ability.AbilityUtils.calculateAmount(o.sourceAbility.getHostCard(), m.group(1),
                o.sourceAbility);
        return x >= t.getNetToughness() - t.getDamage();
    }

    /** Can {@code sa} kill by lowering toughness or dealing damage (a negative-toughness pump, an answer of a choice
     *  that is one -- Liliana of the Dark Realms' -X/-X --, or a damage effect)? Its kills are left out of the
     *  combat-action comparison (combatOnly); nothing else's are. */
    static boolean killsByStatsOrDamage(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            if (api == ApiType.DealDamage || api == ApiType.DamageAll) {
                return true;
            }
            if ((api == ApiType.Pump || api == ApiType.PumpAll) && x.getParamOrDefault("NumDef", "").trim().startsWith("-")) {
                return true;
            }
            if (api == ApiType.GenericChoice) {
                for (TargetSearch.ChoiceAnswer a : TargetSearch.ourAnswers(x)) {
                    if (a.script().matches("(?s).*NumDef\\$\\s*-.*") || a.script().contains("DealDamage")) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /** Ability (host name | description | side aimed at) -> combat action or not: see {@link #combatOnly}. */
    static final java.util.concurrent.ConcurrentHashMap<String, Boolean> CATALOG = new java.util.concurrent.ConcurrentHashMap<>();
    static final AtomicLong CATALOGED = new AtomicLong();
    static final AtomicLong COMBAT_ONLY_TO_ROOT = new AtomicLong();

    /**
     * Does {@code sa} make its own non-land host a creature (Gideon Jura's 0: a 6/6 until end of turn)? Such an ability
     * is the pre-combat root's, as an attacker: before combat it is a line of the attack search, after combat it is
     * nothing (the creature is gone at end of turn), so the walker rule never offers it (NetAgent.PW_MAIN2).
     */
    static boolean animatesItself(SpellAbility sa) {
        return sa != null && sa.getApi() == ApiType.Animate && "Self".equals(sa.getParamOrDefault("Defined", "Self"))
                && sa.hasParam("Types") && sa.getParam("Types").contains("Creature") && sa.getHostCard() != null
                && !sa.getHostCard().isLand();
    }

    /**
     * The one answer meant for {@code o}'s target when its resolution asks us a generic choice (Liliana of the Dark
     * Realms' -3 on a creature of theirs: -X/-X, the pump pruned as helping them, TargetSearch.helpsTheOtherSide), or -1:
     * no such choice, or more than one answer left. A root branch casts the option on a copy with this answer forced
     * (copyWith); left to Forge's AI the copy answered +X/+X.
     */
    static int soleAnswer(ExternalDecisionOption o, Game g, Player me) {
        if (o == null || o.sourceAbility == null || o.secondaryIsPlayerEntity || o.secondaryEntityId < 0) {
            return -1;
        }
        final List<TargetSearch.ChoiceAnswer> as = TargetSearch.ourAnswers(o.sourceAbility);
        if (as.size() < 2) {
            return -1;
        }
        final Card t = g.findById(o.secondaryEntityId);
        int keep = -1;
        int n = 0;
        for (int i = 0; i < as.size(); i++) {
            if (!TargetSearch.helpsTheOtherSide(as.get(i).script(), t, me)) {
                keep = i;
                n++;
            }
        }
        return n == 1 ? keep : -1;
    }

    /**
     * *** THE TURN'S TEMPORARY EFFECTS ENDED ON A COPY, AS FORGE'S CLEANUP ENDS THEM. *** Damage removed, every "until end
     * of turn" command run, state-based actions checked. For a valuation that must not read an effect lasting only this
     * turn as lasting: the judge read Gideon Jura's 0 (a 6/6 until end of turn) as a 6/6 for good.
     */
    static void endTurnOnCopy(Game copy) {
        endTurnOnCopyImpl(copy);
    }

    /**
     * The copy moved to the opponent's upkeep with no one acting: this turn's temporary effects ended
     * ({@link #endTurnOnCopy}), every mana pool emptied, the turn passed. For a valuation of what this turn left on the
     * board: in our own main phase, a castable card in hand with the mana to cast it reads as about the card cast.
     */
    static void toTheirTurn(Game copy, Player me) {
        endTurnOnCopy(copy);
        Player opp = null;
        for (Player p : copy.getPlayers()) {
            if (!p.equals(me) && p.isOpponentOf(me)) {
                opp = p;
                break;
            }
        }
        if (opp == null) {
            return;
        }
        for (Player p : copy.getPlayers()) {
            p.getManaPool().resetPool();
        }
        copy.getPhaseHandler().devModeSet(forge.game.phase.PhaseType.UPKEEP, opp, true,
                copy.getPhaseHandler().getTurn() + 1);
    }

    private static void endTurnOnCopyImpl(Game copy) {
        final Player active = copy.getPhaseHandler().getPlayerTurn();
        RolloutController.runAsOurs(copy, false, () -> {
            for (Card c : copy.getCardsIn(ZoneType.Battlefield)) {
                c.setDamage(0);
            }
            copy.getEndOfTurn().executeUntil(active);
            copy.getEndOfTurn().executeUntil();
            copy.getEndOfTurn().executeUntilEndOfPhase(active);
            copy.getAction().checkStateEffects(true);
        });
    }

    /** The payment a root branch casts its option with on the copy, in place of the option's own (convokePlans). */
    static final ThreadLocal<ManaPlans.Commitment> PLAN_OVERRIDE = new ThreadLocal<>();
    /** Distinct convoke sets a branch is searched with at most. */
    static final int CONVOKE_MAX = 8;
    static final AtomicLong CONVOKE_SEARCHED = new AtomicLong();
    static final AtomicLong CONVOKE_CHANGED = new AtomicLong();

    /**
     * *** WHICH CREATURES CONVOKE IS THE ATTACK SEARCH'S CHOICE. *** A convoke spell before combat (Overwhelm) taps the
     * creatures that pay for it, and a tapped creature does not attack. The option is offered with the one payment the
     * judge ranks best on the board it leaves before any attack; here each payment that taps a different set of our
     * creatures is a branch of its own, cast on a copy with that payment and the attack searched there, so the bodies
     * kept to attack are the ones the attack wants. Null for anything else (the option's own payment). At most
     * {@link #CONVOKE_MAX} sets, the planner's order.
     */
    static List<ManaPlans.Commitment> convokePlans(ExternalDecisionOption o, Game g, Player me) {
        final SpellAbility sa = o.sourceAbility;
        if (sa == null || !ManaPlans.convokes(sa)) {
            return null;
        }
        final List<ManaPlans.Commitment> all;
        try {
            all = ManaPlans.judgePlans(ManaPlans.payableSources(me), sa, me, 4096);
        } catch (RuntimeException e) {
            Failures.fail("PreCombat.convokePlans", e);
            return null;
        }
        if (all == null || all.size() < 2) {
            return null;
        }
        final java.util.Map<java.util.Set<Integer>, ManaPlans.Commitment> bySet = new java.util.LinkedHashMap<>();
        for (ManaPlans.Commitment c : all) {
            final java.util.Set<Integer> tapped = new java.util.TreeSet<>();
            for (int id : c.convokeIds) {
                tapped.add(id);
            }
            for (int id : c.cardIds) {
                final Card x = g.findById(id);
                if (x != null && x.isCreature()) {
                    tapped.add(id);                        // a mana creature tapped for mana does not attack either
                }
            }
            bySet.putIfAbsent(tapped, c);
            if (bySet.size() >= CONVOKE_MAX) {
                break;
            }
        }
        return bySet.size() < 2 ? null : new ArrayList<>(bySet.values());
    }

    static final AtomicLong WALKER_CHARGED = new AtomicLong();
    static final AtomicLong WALKER_CHARGED_PLAYED = new AtomicLong();

    /**
     * *** A PLANESWALKER'S ACTIVATION USED BEFORE COMBAT IS NOT USED AFTER IT. *** A root branch is scored as the
     * attack after its action less what the action gains on its own, because a spell's own gain is had after combat
     * just as well. A walker activates once a turn: a branch that spends the activation (Gideon Jura's 0 to attack, a
     * -3 on a blocker) also gives up the walker's best use of it after combat. So such a branch is charged that
     * difference, on the logit scale: the best one-ply gain over passing among the walker's abilities (never its
     * self-animation, which is nothing after combat), less the lasting gain of the ability the branch uses (none for
     * the self-animation), at least 0. Per option; 0 for an option that is not a loyalty ability. {@code planned[i]} is set
     * for a candidate that is its walker's best use after combat (its own gain over passing positive and at least every
     * other ability's): the plan after combat plays it anyway.
     */
    static float[] walkerCharges(NetAgent agent, ExternalController ctl, Game g, List<ExternalDecisionOption> options,
                                 List<Integer> candidates, boolean[] planned) {
        final float[] charge = new float[options.size()];
        boolean any = false;
        for (int i : candidates) {
            final SpellAbility sa = options.get(i).sourceAbility;
            any |= sa != null && sa.isPwAbility();
        }
        if (!any) {
            return charge;
        }
        final float[] gain = agent.loyaltyGains(ctl, g, options);
        if (gain == null) {
            return charge;
        }
        for (int i : candidates) {
            final SpellAbility sa = options.get(i).sourceAbility;
            if (sa == null || !sa.isPwAbility()) {
                continue;
            }
            float best = 0f;                               // passing: the activation not used at all
            for (int j = 0; j < options.size(); j++) {
                final SpellAbility o = options.get(j).sourceAbility;
                if (o != null && o.isPwAbility() && o.getHostCard() == sa.getHostCard() && !Float.isNaN(gain[j])) {
                    best = Math.max(best, gain[j]);
                }
            }
            final float own = animatesItself(sa) || Float.isNaN(gain[i]) ? 0f : Math.max(0f, gain[i]);
            charge[i] = Math.max(0f, best - own);
            planned[i] = own > 0f && own >= best;
            if (charge[i] > 0f) {
                WALKER_CHARGED.incrementAndGet();
            }
        }
        return charge;
    }

    static final AtomicLong MAIN2_WINDOWS = new AtomicLong();
    static final AtomicLong MAIN2_CHARGED = new AtomicLong();
    static final AtomicLong MAIN2_CHARGED_PLAYED = new AtomicLong();
    static final AtomicLong MAIN2_NANOS = new AtomicLong();

    /**
     * *** MANA SPENT BEFORE COMBAT IS NOT SPENT AFTER IT. *** A root branch is scored as the attack after its action less
     * what the action gains on its own, as if that gain were had after combat just as well; "nothing" is the attack with
     * the mana held. But held mana casts something after combat, and a branch whose payment leaves too little for the
     * best of it (Treetop Snarespinner's counter taking the mana of the Rumbling Baloth the policy was keeping for main
     * 2) gives that up. So each such branch is charged, on the logit scale: the best gain one play could make after
     * combat from all the mana (its own action among the plays), less its own gain, less the best gain one play could
     * still make from what its payment leaves, at least 0. A play's gain is its cast alone on a copy against the copy
     * held, both valued at the start of their turn. One play after combat, never two: a pair the mana covers is not
     * weighed.
     * Per option; 0 for an option whose payment locks nothing out.
     */
    static float[] mainTwoCharges(NetAgent agent, ExternalController ctl, Game g, Player me,
                                  List<ExternalDecisionOption> options, List<Integer> candidates, long seed) {
        final float[] charge = new float[options.size()];
        if (candidates.isEmpty()) {
            return charge;
        }
        final long t0 = System.nanoTime();
        try {
            final List<CombatTricks.Source> all = CombatTricks.sources(me, java.util.Set.of());
            // the plays after combat: every option that pays mana and is payable now
            final List<Integer> plays = new ArrayList<>();
            for (int j = 0; j < options.size(); j++) {
                final ExternalDecisionOption o = options.get(j);
                if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || o.sourceAbility.isLandAbility()
                        || o.sourceAbility.isManaAbility() || o.sourceAbility.getHostCard() == null) {
                    continue;
                }
                if (CombatTricks.paySet(List.of(new CombatTricks.Use(o.sourceAbility, null, 1)), all, null) != null) {
                    plays.add(j);
                }
            }
            // which plays each branch locks out: payable now, not once the branch has paid
            final java.util.Map<Integer, List<Integer>> locked = new java.util.HashMap<>();
            for (int i : candidates) {
                final SpellAbility si = options.get(i).sourceAbility;
                if (si == null) {
                    continue;
                }
                final List<Integer> out = new ArrayList<>();
                for (int j : plays) {
                    final SpellAbility sj = options.get(j).sourceAbility;
                    if (sj.getHostCard() == si.getHostCard() && sj.getDescription().equals(si.getDescription())) {
                        continue;                          // the branch's own action, at another target
                    }
                    if (CombatTricks.paySet(List.of(new CombatTricks.Use(si, null, 1), new CombatTricks.Use(sj, null, 1)),
                            all, null) == null) {
                        out.add(j);
                    }
                }
                if (!out.isEmpty()) {
                    locked.put(i, out);
                }
            }
            if (locked.isEmpty()) {
                return charge;
            }
            MAIN2_WINDOWS.incrementAndGet();
            // each play's gain alone, valued as the branches' own term is: its cast on a copy against the copy held
            final CopyProbe.Saved saved = CopyProbe.saveSimulating();
            final float[] gain = new float[options.size()];
            java.util.Arrays.fill(gain, Float.NaN);
            try {
                CopyProbe.simulate();
                CopyProbe.seed(seed);
                // *** VALUED AT THE START OF THEIR TURN. *** In our main phase the judge reads a castable card in hand
                // with the mana up as about the card cast; on their turn it can no longer be cast, and only what was
                // cast is on the board (toTheirTurn)
                final Object[] held = copyWith(ctl, g, me, null);
                if (held != null) {
                    toTheirTurn((Game) held[0], (Player) held[1]);
                }
                final Float vHeld = held == null ? null : agent.valuer().valueOfGame(ctl, (Game) held[0], (Player) held[1]);
                if (vHeld == null) {
                    return charge;
                }
                final java.util.Set<Integer> need = new java.util.TreeSet<>(plays);
                need.addAll(locked.keySet());
                for (int j : need) {
                    CopyProbe.seed(seed + 31L * (j + 1));
                    final Object[] cast = copyWith(ctl, g, me, options.get(j));
                    if (cast != null) {
                        toTheirTurn((Game) cast[0], (Player) cast[1]);
                    }
                    final Float v = cast == null ? null : agent.valuer().valueOfGame(ctl, (Game) cast[0], (Player) cast[1]);
                    gain[j] = v == null ? Float.NaN : charged(logit(v) - logit(vHeld));
                    if (TRACE) {
                        System.out.printf("  [precombat]   after combat, %s alone: %+.4f against held %+.4f%n",
                                options.get(j).description, v == null ? Float.NaN : v, vHeld);
                    }
                }
            } finally {
                saved.restore();
            }
            for (java.util.Map.Entry<Integer, List<Integer>> e : locked.entrySet()) {
                final int i = e.getKey();
                final float own = Float.isNaN(gain[i]) ? 0f : Math.max(0f, gain[i]);
                float best = own;
                float left = 0f;
                for (int j : plays) {
                    if (Float.isNaN(gain[j])) {
                        continue;
                    }
                    best = Math.max(best, gain[j]);
                    if (!e.getValue().contains(j) && options.get(j).sourceAbility.getHostCard()
                            != options.get(i).sourceAbility.getHostCard()) {
                        left = Math.max(left, gain[j]);
                    }
                }
                charge[i] = Math.max(0f, best - own - left);
                if (charge[i] > 0f) {
                    MAIN2_CHARGED.incrementAndGet();
                }
                if (TRACE) {
                    final StringBuilder b = new StringBuilder();
                    for (int j : e.getValue()) {
                        b.append(b.length() == 0 ? "" : ", ").append(options.get(j).description)
                                .append(String.format(" %+.4f", gain[j]));
                    }
                    System.out.printf("  [precombat]   %s: locks out %s; own %+.4f, best after combat %+.4f, left after it"
                            + " %+.4f -> main-2 charge %.4f%n", options.get(i).description, b, own, best, left, charge[i]);
                }
            }
            return charge;
        } catch (RuntimeException ex) {
            Failures.fail("PreCombat.mainTwoCharges", ex);
            return new float[options.size()];
        } finally {
            MAIN2_NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    /** The creatures a payment taps (convoked, or tapped for mana), by name, for the trace and the line's text. */
    private static String convokeNames(Game g, ManaPlans.Commitment c) {
        final List<String> n = new ArrayList<>();
        for (int id : c.convokeIds) {
            final Card x = g.findById(id);
            n.add(x == null ? "#" + id : x.getName());
        }
        for (int id : c.cardIds) {
            final Card x = g.findById(id);
            if (x != null && x.isCreature()) {
                n.add(x.getName() + " (mana)");
            }
        }
        return String.join(", ", n);
    }

    /** A sorcery-speed shrink of creatures at large (Shrivel, Festergloom, Mutilate): always a root branch, since what
     *  it kills or shrinks is who blocks this combat; its kills are deducted as lasting, as any removal's. */
    static boolean massShrink(SpellAbility sa) {
        if (!sorcerySpeed(sa)) {
            return false;
        }
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.PumpAll && x.getParamOrDefault("NumDef", "").trim().startsWith("-")) {
                return true;
            }
        }
        return false;
    }

    /** Is {@code sa} an Equipment's equip? */
    private static boolean equips(SpellAbility sa, Card host) {
        return sa.getApi() == ApiType.Attach && host.isEquipment() && sa.isActivatedAbility();
    }

    /** Does Aura {@code aura} have a continuous static on what it enchants with parameter {@code param}? */
    private static boolean auraStatic(Card aura, String param) {
        for (StaticAbility st : aura.getStaticAbilities()) {
            final String aff = String.valueOf(st.getParam("Affected"));
            if ("Continuous".equals(st.getParam("Mode")) && st.hasParam(param)
                    && (aff.contains("EnchantedBy") || aff.contains("AttachedBy"))) {
                return true;
            }
        }
        return false;
    }

    // ---- creatures ----

    /**
     * Can casting {@code c} before combat change this combat? Only if it attacks now (haste) or, as it enters, aims at a
     * creature (Aether Adept's bounce, a tap, a removal trigger), which can take a blocker away, or raises a creature of
     * ours that attacks (Felidar Savior's counters). A creature that arrives
     * summoning sick and only pumps itself, or whose arrival does something away from the board (a card to hand, life),
     * cannot attack or change a block this turn: casting it first commits mana and shows it to the opponent for nothing,
     * and the judge's small preferences for "cast it now" are noise that the search would otherwise act on.
     */
    static boolean creatureMatters(Card c) {
        if (!c.isCreature()) {
            return false;
        }
        if (c.hasKeyword(forge.game.keyword.Keyword.HASTE)) {
            return true;
        }
        for (forge.game.trigger.Trigger t : c.getTriggers()) {
            if (t.getMode() == forge.game.trigger.TriggerType.ChangesZone
                    && "Battlefield".equals(t.getParam("Destination")) && t.hasParam("Execute")
                    && ETB_AIMS_AT_CREATURE.matcher(c.getSVar(t.getParam("Execute"))).find()
                    && !ETB_OFF_BOARD.matcher(c.getSVar(t.getParam("Execute"))).find()) {
                // *** AIMED ONLY AT OURS, IT MATTERS ONLY BY RAISING AN ATTACKER. *** Felidar Savior's counters on our
                // creatures change this attack; Mischievous Pup's bounce of our own permanent takes no blocker away and
                // makes no attacker bigger, so casting it first changes nothing this combat can use.
                final SpellAbility ex = c.getSVar(t.getParam("Execute")).contains("YouCtrl") ? t.ensureAbility() : null;
                if (ex == null || raisesOurCreature(ex)) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * Does a permanent of ours give {@code c} haste as it enters (Ogre Battledriver's trigger on another creature
     * entering under our control; a static "creatures you control have haste")? Then it attacks now, as a creature with
     * haste of its own does: cast on the copy, Forge's own trigger or static gives it the haste the attack search reads.
     */
    static boolean entersWithHaste(Card c, Player me) {
        if (!c.isCreature()) {
            return false;
        }
        // its own static too (Blur Sliver: "Sliver creatures you control have haste" covers itself once in play)
        final List<Card> givers = new ArrayList<>(me.getCardsIn(ZoneType.Battlefield));
        givers.add(c);
        for (Card p : givers) {
            if (p != c) {
                for (forge.game.trigger.Trigger t : p.getTriggers()) {
                    if (t.getMode() == forge.game.trigger.TriggerType.ChangesZone
                            && "Battlefield".equals(t.getParam("Destination")) && t.hasParam("ValidCard")
                            && t.hasParam("Execute") && p.getSVar(t.getParam("Execute")).contains("Haste")
                            && coversEntering(c, t.getParam("ValidCard"), me, p)) {
                        return true;
                    }
                }
            }
            for (forge.game.staticability.StaticAbility st : p.getStaticAbilities()) {
                if ("Continuous".equals(st.getParam("Mode")) && String.valueOf(st.getParam("AddKeyword")).contains("Haste")
                        && st.hasParam("Affected") && coversEntering(c, st.getParam("Affected"), me, p)) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * Would {@code c}, cast and in play under {@code me}, be among {@code valid} of {@code source} (Goblin Chieftain's
     * "Creature.Goblin+Other+YouCtrl")? Forge's own validity, read on the card as it stands in hand with us as its
     * controller: a type, a colour and "Other" decide, so a Grizzly Bears under Goblin Chieftain is not a hasted Goblin.
     */
    private static boolean coversEntering(Card c, String valid, Player me, Card source) {
        try {
            return c.isValid(valid.split(","), me, source, null);
        } catch (RuntimeException e) {
            Failures.fail("PreCombat.coversEntering", e);
            return false;
        }
    }

    /** a trigger's effect whose targets may be a creature: "ValidTgts$ Creature...", "...Permanent..." */
    private static final java.util.regex.Pattern ETB_AIMS_AT_CREATURE =
            java.util.regex.Pattern.compile("ValidTgts\\$[^|]*(Creature|Permanent)");

    /** ...unless what it targets is a card off the battlefield (Gravedigger's creature card in a graveyard) */
    private static final java.util.regex.Pattern ETB_OFF_BOARD =
            java.util.regex.Pattern.compile("(Origin|TgtZone)\\$\\s*(Graveyard|Hand|Library|Exile)");

    /** {copy, copy's me}: an exact copy of {@code live} with {@code opt} cast and resolved on it, its bundled target
     *  applied as the live cast applies it, or just the exact copy when {@code opt} is null; null if it could not be cast
     *  there, or if it targets in a way the option does not fix (a second targeted part, a target it does not bundle, a
     *  mode): cast so, it would be the copy's choice, not the net's. */
    static Object[] copyWith(ExternalController ctl, Game live, Player me, ExternalDecisionOption opt) {
        return copyWith(ctl, live, me, opt, (byte) 0);
    }

    /**
     * {copy, copy's me}: an exact copy of {@code live} with untargeted {@code sa} cast on it paid by {@code plan} (its
     * convoke taps included) and the stack resolved; null when the copy would not cast it so. What a payment plan leaves
     * AFTER the spell, for a spell whose effect reads which of our creatures the payment left untapped.
     */
    static Object[] castWithPlan(ExternalController ctl, Game live, Player me, SpellAbility sa, ManaPlans.Commitment plan) {
        final CopyProbe.Copy probe = CopyProbe.copy(live, me);
        final Game copy = probe.game;
        final Player copyMe = probe.me;
        if (copy == null || copyMe == null || sa.usesTargeting()) {
            return null;
        }
        final NetAgent agent = ctl.solverAgent();
        if (agent != null) {
            CopyProbe.hide(ctl, agent, live, me, probe);
        }
        final SpellAbility copySa = XExpand.findSa(probe.copier, sa);
        if (copySa == null) {
            return null;
        }
        copySa.setActivatingPlayer(copyMe);
        copy.copyLastState();
        final boolean[] ok = {false, true};
        RolloutController.COPY_TAPS.set(plan == null ? null : plan.convokeIds);
        RolloutController.COPY_PLAN.set(plan);
        try {
            RolloutController.runAsOurs(copy, true, () -> {
                ok[0] = forge.ai.ComputerUtil.handlePlayingSpellAbility(copyMe, copySa, () -> {
                    if (plan != null && plan.cardIds.length > 0) {
                        ok[1] &= PaymentExecutor.floatPlan(copy, copyMe, plan);
                    }
                });
                ok[1] &= !Boolean.TRUE.equals(RolloutController.COPY_FLOAT_FAILED.get());
                if (ok[0] && ok[1]) {
                    RolloutController.resolveAll(copy);
                }
            });
        } finally {
            RolloutController.COPY_FLOAT_FAILED.remove();
            RolloutController.COPY_TAPS.remove();
            RolloutController.COPY_PLAN.remove();
        }
        return ok[0] && ok[1] ? new Object[]{copy, copyMe} : null;
    }

    /**
     * {@link #copyWith}, the cast's colour choice (a protection colour, "choose a color") answered with {@code colour};
     * null when the copy never asked it, so the board is not that colour's.
     */
    /** copyWith casts whose untap step (UntapRamp) could not be played on the copy: the option is left unvalued. */
    static final java.util.concurrent.atomic.AtomicLong UNTAP_STEP_FAILED = new java.util.concurrent.atomic.AtomicLong();

    static Object[] copyWith(ExternalController ctl, Game live, Player me, ExternalDecisionOption opt, byte colour) {
        final CopyProbe.Copy probe = CopyProbe.copy(live, me);
        final forge.ai.simulation.GameCopier copier = probe.copier;
        final Game copy = probe.game;
        final Player copyMe = probe.me;
        if (copy == null || copyMe == null) {
            return null;
        }
        // *** WHAT THE COPY REVEALS IS VALUED AS WHAT WE COULD KNOW. *** As on every lookahead copy (CopyProbe.hide): a
        // card drawn, milled or revealed on it reaches the net as the mean of where it came from, never by name -- a
        // cantrip cast here would otherwise be valued knowing our real next card.
        final NetAgent agent = ctl.solverAgent();
        if (agent != null) {
            CopyProbe.hide(ctl, agent, live, me, probe);
        }
        if (opt == null) {
            return new Object[]{copy, copyMe};
        }
        final SpellAbility copySa = XExpand.findSa(copier, opt.sourceAbility);
        if (copySa == null) {
            return null;
        }
        copySa.setActivatingPlayer(copyMe);
        SpellAbility tgtSa = null;
        int nTargeted = 0;
        for (SpellAbility x = copySa; x != null; x = x.getSubAbility()) {
            if (x.usesTargeting()) {
                nTargeted++;
                if (tgtSa == null) {
                    tgtSa = x;
                }
            }
        }
        final int key = ctl.spellTargetFor(opt.moveId);
        final int fighterKey = ctl.spellFighterFor(opt.moveId);
        if ((nTargeted > 1 && !(nTargeted == 2 && fighterKey >= 0)) || (nTargeted >= 1 && key < 0)
                || copySa.getApi() == forge.game.ability.ApiType.Charm) {
            return null;
        }
        if (tgtSa != null) {
            ExternalController.resetAllTargets(copySa);
        }
        final SpellAbility tsa = tgtSa;
        final ManaPlans.Commitment optPlan = PLAN_OVERRIDE.get() != null ? PLAN_OVERRIDE.get() : ctl.spellPlanFor(opt.moveId);
        // a cast that adds its own costs, without the option's own plan, is planned when the copy pays it
        final boolean atPay = optPlan == null && ManaPlans.castAddsCosts(copySa, copyMe);
        final ManaPlans.Commitment plan = optPlan != null || atPay ? optPlan : ctl.judgeOnCopy(copySa, copyMe);
        copy.copyLastState();
        final boolean[] ok = {false, true, true};
        RolloutController.COPY_TAPS.set(plan == null ? null : plan.convokeIds);
        RolloutController.COPY_PLAN.set(plan);
        if (atPay) {
            RolloutController.COPY_PLAN_AT_PAY.set(copySa.getHostCard().getId());
        }
        if (colour != 0) {
            RolloutController.FORCED_COLOR.set(colour);
        }
        final int answer = soleAnswer(opt, live, me);
        if (answer >= 0 && copySa.getHostCard() != null) {
            RolloutController.FORCED_SPELL_CHOICE.set(new int[]{copySa.getHostCard().getId(), answer});
        }
        // *** AN UNTAP-STEP OPTION IS CAST WITH ITS STEP, AS NetAgent's PROBE CASTS IT. *** A spell payable only through
        // an untap (Arbor Elf untapping a Forest: UntapRamp) is legal live because the pick plays the untap first; cast
        // here without it, the copy found every land tapped, Forge's payment failed, and the option went unvalued.
        final UntapRamp.Step ust = UntapRamp.stepOf(opt.sourceAbility);
        final SpellAbility untapC = ust == null ? null : XExpand.findSa(copier, ust.untapSa());
        final List<Card> landsC = ust == null ? null : NetAgent.stepLandsOn(ust, copier::find);
        // the lands the step floated: their plan activations are done
        final java.util.Set<Integer> stepDone = new java.util.HashSet<>();
        try {
        RolloutController.runAsOurs(copy, true, () -> {
            if (ust != null) {
                stepDone.addAll(NetAgent.stepFloats(ust, landsC));
            }
            if (ust != null && (untapC == null || landsC == null
                    || !NetAgent.untapStep(copy, copyMe, untapC, landsC, ust.floatColors()))) {
                ok[1] = false;
                UNTAP_STEP_FAILED.incrementAndGet();
                return;
            }
            ok[0] = forge.ai.ComputerUtil.handlePlayingSpellAbility(copyMe, copySa, () -> {
                if (tsa != null) {
                    tsa.setActivatingPlayer(copyMe);
                    ok[2] = ExternalController.applyOptionTargets(tsa, key, fighterKey);
                }
                if (ok[2] && plan != null && plan.cardIds.length > 0) {
                    ok[1] &= PaymentExecutor.floatPlan(copy, copyMe, plan, stepDone);
                }
            });
            ok[1] &= !Boolean.TRUE.equals(RolloutController.COPY_FLOAT_FAILED.get());
            if (ok[0] && ok[1] && ok[2]) {
                RolloutController.resolveAll(copy);
            }
        });
        } finally {
            RolloutController.COPY_PLAN_AT_PAY.remove();
            RolloutController.COPY_FLOAT_FAILED.remove();
            RolloutController.COPY_TAPS.remove();
            RolloutController.COPY_PLAN.remove();
            if (colour != 0 && RolloutController.FORCED_COLOR.get() != null) {
                ok[0] = false;                             // the copy never asked for the colour: not this branch's board
            }
            RolloutController.FORCED_COLOR.remove();
            RolloutController.FORCED_SPELL_CHOICE.remove();
        }
        return ok[0] && ok[1] && ok[2] ? new Object[]{copy, copyMe} : null;
    }

    /**
     * A creature cast before combat, scored on the same scale as an ability's layer: the best attack after casting it
     * (on a copy), less what casting it is worth on its own -- the copy with it cast against the copy with it held,
     * both valued as they stand. Casting it after combat earns the second part too, so what is left is only what
     * casting it FIRST changes about this combat; the judge's liking for a creature in play over one in hand is in both
     * lines and cancels. NaN if it could not be cast.
     */
    /**
     * A child of the node whose board is a game copy (its action cast and resolved there): searched against the bound
     * {@code bar} its siblings set, shifted by its own cast-alone term (computed first), so a child that cannot beat it
     * is cut as an overlay child is. Its score on the logit scale; at most {@code bar} when cut.
     */
    private static float creatureScore(ExternalController ctl, NetAgent agent, Game live, Player me,
                                       ExternalDecisionOption opt, long seed, float bar) {
        return creatureScore(ctl, agent, live, me, opt, seed, bar, (byte) 0);
    }

    /** {@link #creatureScore}, the cast's own colour choice answered with {@code colour} (0: none forced). */
    private static float creatureScore(ExternalController ctl, NetAgent agent, Game live, Player me,
                                       ExternalDecisionOption opt, long seed, float bar, byte colour) {
        // the generator is put back by the decision's scope (NetAgent.preservingDecisionEncoding)
        final CopyProbe.Saved saved = CopyProbe.saveSimulating();
        try {
            CopyProbe.simulate();
            CopyProbe.seed(seed);
            final Object[] cast = copyWith(ctl, live, me, opt, colour);
            if (cast == null) {
                return Float.NaN;
            }
            if (animatesItself(opt.sourceAbility) || combatOnly(ctl, agent, live, me, opt)) {
                // *** A TEMPORARY EFFECT IS WORTH ONLY ITS ATTACK, VALUED AFTER THE TURN ENDS. *** (Gideon Jura's 0, a
                // pump until end of turn.) The attack is searched with the effect in play; then the turn's temporary
                // effects end on the copy (endTurnOnCopy) and the chosen attack's outcomes are valued again: the damage
                // and the kills stay, the 6/6 or the +3/+3 is gone. *** NO CAST-ALONE TERM. *** Another branch is
                // charged what casting it alone gains, since it would gain that after combat as well; a combat action
                // gains nothing after combat, and what casting it alone CHANGES is a cost (the card spent, Liliana of the
                // Dark Realms dead at 0 loyalty): subtracting it would hand that cost back. The board after the turn
                // already carries it. A walker's activation it spends is the walker charge (walkerCharges).
                final CombatSolver s2 = new CombatSolver(ctl, agent, (Player) cast[1]);
                final float during = s2.dryAttackValue();
                final Card hostC = TRACE ? ((Game) cast[0]).findById(opt.sourceAbility.getHostCard().getId()) : null;
                final String before = hostC == null ? "?" : hostC.isCreature() + " " + hostC.getNetPower() + "/"
                        + hostC.getNetToughness();
                final Float gBefore = TRACE ? agent.valuer().valueOfGame(ctl, (Game) cast[0], (Player) cast[1]) : null;
                endTurnOnCopy((Game) cast[0]);
                final float after = s2.revalueChosen();
                if (TRACE) {
                    final Float gAfter = agent.valuer().valueOfGame(ctl, (Game) cast[0], (Player) cast[1]);
                    System.out.printf("  [precombat]   end of turn on the copy: %s creature %s -> %s; board %+.4f -> %+.4f%n",
                            opt.description, before, hostC == null ? "?" : hostC.isCreature() + " " + hostC.getNetPower()
                            + "/" + hostC.getNetToughness(), gBefore, gAfter);
                }
                if (TRACE) {
                    System.out.printf("  [precombat]   %s: attack with the effect %+.4f, the same attack after the turn ends"
                            + " %+.4f%n", opt.description, during, after);
                }
                return logit(after);
            }
            CopyProbe.seed(seed + 1);
            final Object[] held = copyWith(ctl, live, me, null);
            if (held == null) {
                return Float.NaN;
            }
            final Float vCast = agent.valuer().valueOfGame(ctl, (Game) cast[0], (Player) cast[1]);
            final Float vHeld = agent.valuer().valueOfGame(ctl, (Game) held[0], (Player) held[1]);
            if (vCast == null || vHeld == null) {
                return Float.NaN;
            }
            final float shift = charged(logit(vCast) - logit(vHeld));
            final CombatSolver s1 = new CombatSolver(ctl, agent, (Player) cast[1]);
            if (!Float.isInfinite(bar) && !Float.isNaN(bar)) {
                s1.bound((float) Math.tanh(bar + shift), Float.POSITIVE_INFINITY);
            }
            final float first = s1.dryAttackValue();
            final float score = logit(first) - shift;
            if (TRACE) {
                System.out.printf("  [precombat]   %s: attack after casting it %+.4f, casting it alone %+.4f (held %+.4f)%n",
                        opt.description, first, vCast - vHeld, vHeld);
                // DIAGNOSTIC (trace only, the score is unchanged): the same branch valued after the turn ends, its
                // temporary effects (a haste trigger's +2/+0) gone from both the attack's outcomes and the cast alone
                endTurnOnCopy((Game) cast[0]);
                final float afterEnd = s1.revalueChosen();
                final Float vCastEnd = agent.valuer().valueOfGame(ctl, (Game) cast[0], (Player) cast[1]);
                final float shiftEnd = vCastEnd == null ? Float.NaN : charged(logit(vCastEnd) - logit(vHeld));
                System.out.printf("  [precombat]   %s: scored %+.4f as it stands; after the turn ends: attack %+.4f, cast"
                        + " alone %+.4f -> %+.4f%n", opt.description, score, afterEnd,
                        vCastEnd == null ? Float.NaN : vCastEnd - vHeld, logit(afterEnd) - shiftEnd);
            }
            return score;
        } catch (RuntimeException e) {
            Failures.fail("PreCombat.creatureScore", e);
            return Float.NaN;
        } finally {
            saved.restore();
        }
    }

    /**
     * {@code o} as a pre-combat trick set ({@link CombatTricks#preCombat}) of {@code caster}, paid from their untapped
     * sources (a tapper's host taps for the ability, not for mana); null when it is not a kill, tap, bounce or blink of the
     * creature it aims at, or cannot be paid.
     */
    static CombatTricks.Sel trickSet(ExternalDecisionOption o, Game g, Player caster) {
        if (o == null || o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || o.secondaryIsPlayerEntity
                || o.secondaryEntityId < 0) {
            return null;
        }
        final CombatTricks.Tpl t = CombatTricks.preCombat(o.sourceAbility, g.findById(o.secondaryEntityId), caster);
        if (t == null) {
            return null;
        }
        final CombatTricks.Sel s = new CombatTricks.Sel();
        s.tpls.add(t);
        s.counts.add(1);
        return CombatTricks.payInto(s, CombatTricks.sources(caster,
                t.tapsHost ? java.util.Set.of(t.host.getId()) : java.util.Set.of())) ? s : null;
    }

    private static final AtomicLong LAYER_NO_PLAN_PRINTED = new AtomicLong();
    static final AtomicLong IN_PLACE = new AtomicLong();
    /** Tricks that could not be paid (not castable: no child), and copy-board children cut by their siblings' bound. */
    static final AtomicLong UNPAYABLE = new AtomicLong();
    static final AtomicLong COPY_CUT = new AtomicLong();

    /**
     * *** WHAT THE SEARCH DECIDED, THE PLAY CARRIES OUT. *** The winning child's extra targets are staged for its live
     * cast (ExternalController.stageCastTargets) -- its payment needs nothing staged: the judge's plan the child was
     * paid with is kept and paid live (ExternalController.rankFor) -- and logged by decision, so a replay's prefix
     * stages them too (NetAgent.stageAt).
     */
    static void stageChoices(ExternalController ctl, NetAgent agent, int hostId, CombatTricks.Sel set) {
        final List<Integer> extras = set == null ? List.of() : set.extraTargets;
        final int x = set == null || set.tpls.isEmpty() ? -1 : set.tpls.get(0).x;
        if (extras.isEmpty() && x < 0) {
            return;
        }
        if (!extras.isEmpty()) {
            ctl.stageCastTargets(hostId, extras);
        }
        agent.stageAt(hostId, extras, x);
        if (x >= 0) {
            ctl.stageLineX(hostId, x);                 // the X the line was valued at, played (CombatTricks.leastKillingX)
        }
    }

    /** The extra targets of a child, for its name in traces. */
    private static String extraText(Game g, CombatTricks.Sel set) {
        if (set.extraTargets.isEmpty()) {
            return "";
        }
        final StringBuilder sb = new StringBuilder(" +");
        for (int k : set.extraTargets) {
            final forge.game.GameEntity t = RolloutController.entityOf(g, k);
            sb.append(' ').append(t == null ? "#" + k : t.getName());
        }
        if (set.tpls.get(0).x >= 0) {
            sb.append(" at X=").append(set.tpls.get(0).x);    // a face split has one child per X
        }
        return sb.toString();
    }

    /**
     * The creatures of theirs that could block this combat and that {@code sa}'s "when you do" trigger
     * ({@link CombatTricks#reflexiveLink}) can take out of it as a pre-combat trick ({@link CombatTricks#preCombat}); empty
     * when {@code sa} has no such trigger.
     */
    static List<Card> reflexiveTargets(SpellAbility sa, Game g, Player me) {
        final List<Card> out = new ArrayList<>();
        if (sa == null || CombatTricks.reflexiveLink(sa) == null) {
            return out;
        }
        for (Player p : g.getPlayers()) {
            if (p.equals(me) || !p.isOpponentOf(me)) {
                continue;
            }
            for (Card c : p.getCreaturesInPlay()) {
                if (forge.game.combat.CombatUtil.canBlock(c) && !ExternalController.heldByOpponent(c, me)
                        && CombatTricks.preCombat(sa, c, me) != null) {
                    out.add(c);
                }
            }
        }
        return out;
    }

    /** Extra-target choices tried per spell at most: each is a child of the pre-combat node. */
    static final int MAX_EXTRA_CHOICES = 16;

    /**
     * The children an option makes: its bundled target as a trick ({@link #trickSet}, paid by the judge's plan for it),
     * and for a spell with more targets than its option bundles, one child per choice of the rest -- every target the
     * target rules keep (ExternalController.targetRules), as many as the spell takes, each one a trick too. Empty when
     * the trick cannot be paid; null when the bundled target is not a trick at all (the option's child is on a copy).
     */
    static List<CombatTricks.Sel> trickSets(ExternalController ctl, ExternalDecisionOption o, Game g, Player caster) {
        // *** A "WHEN YOU DO" TARGET IS ONE CHILD PER CREATURE IT CAN TAKE OUT. *** (Faebloom Trick.) The option bundles
        // no target, the trigger chooses it as the spell resolves; each blocker it could tap or kill is a trick of its
        // own, and the winner's target is staged for the live trigger as an extra target (stageChoices).
        if (o != null && !o.isPass && o.holdWindow < 0 && o.sourceAbility != null && !o.secondaryIsPlayerEntity
                && o.secondaryEntityId < 0) {
            final List<Card> aims = reflexiveTargets(o.sourceAbility, g, caster);
            if (!aims.isEmpty()) {
                final List<CombatTricks.Sel> out = new ArrayList<>();
                for (Card c : aims) {
                    final CombatTricks.Sel s = new CombatTricks.Sel();
                    s.tpls.add(CombatTricks.preCombat(o.sourceAbility, c, caster));
                    s.counts.add(1);
                    if (CombatTricks.payInto(s, CombatTricks.sources(caster, java.util.Set.of()))) {
                        s.extraTargets = List.of(CombatSolver.entityKey(c));
                        out.add(s);
                    }
                }
                return out;
            }
        }
        if (o == null || o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || o.secondaryIsPlayerEntity
                || o.secondaryEntityId < 0
                || CombatTricks.preCombat(o.sourceAbility, g.findById(o.secondaryEntityId), caster) == null
                || ExternalController.heldByOpponent(g.findById(o.secondaryEntityId), caster)) {
            return null;                                   // not a trick: the option's child is on a copy board
        }
        final CombatTricks.Sel one = trickSet(o, g, caster);
        if (one == null) {
            return List.of();                              // a trick its controller cannot pay
        }
        final SpellAbility sa = o.sourceAbility;
        final List<Card> paid = one.paidBy;
        final List<List<forge.game.GameEntity>> extras = new ArrayList<>();
        extras.add(List.of());
        if (sa.usesTargeting() && sa.getMaxTargets() > 1 && sa.getTargetRestrictions() != null) {
            final Card bundled = one.tpls.get(0).target;
            // the other side's creatures and players: a further share at one of ours does nothing for the caster.
            // Players first, so the choices kept past MAX_EXTRA_CHOICES are not all creature splits.
            final List<forge.game.GameEntity> cands = new ArrayList<>();
            final List<forge.game.GameEntity> legal = ExternalController.targetRules(ctl, sa,
                    ExternalDecisionSupport.filterTargetCandidates(sa, sa.getTargetRestrictions()), true);
            for (forge.game.GameEntity t : legal) {
                if (t instanceof Player pl && !pl.equals(caster)) {
                    cands.add(pl);
                }
            }
            for (forge.game.GameEntity t : legal) {
                if (t instanceof Card c && c != bundled && (!caster.equals(c.getController())
                        || ExternalController.heldByOpponent(c, caster))) {
                    cands.add(c);
                }
            }
            final int most = Math.min(sa.getMaxTargets() - 1, cands.size());
            final int least = Math.max(0, sa.getMinTargets() - 1);
            extras.clear();
            combos(cands, 0, most, new ArrayList<>(), extras);
            extras.removeIf(x -> x.size() < least);
            while (extras.size() > MAX_EXTRA_CHOICES) {
                extras.remove(extras.size() - 1);
            }
        }
        final List<CombatTricks.Sel> out = new ArrayList<>();
        for (List<forge.game.GameEntity> ex : extras) {
            // *** A FURTHER TARGET IS PRICED AT ITS OWN X. *** An X spell aimed at k targets is read with all k set, so a
            // per-target raise (Fireball's {1} past the first) lowers its X, and a divided-evenly spell deals each X / k.
            // *** NEVER EXTRA FOR A CREATURE; EXTRA FOR A FACE IS A CHOICE. *** The least X whose share kills every
            // creature target is the first child; with a player among the targets, each further X that raises the shares
            // by one is a child too, up to the most payable: more damage to their face, less mana left, and the search
            // decides. A split over creatures alone stays at its least X.
            final int k = 1 + ex.size();
            final List<Integer> xs = new ArrayList<>();
            if (!ex.isEmpty() && XDecision.hasXCost(sa.getRootAbility())) {
                final List<forge.game.GameEntity> all = new ArrayList<>();
                all.add(one.tpls.get(0).target);
                all.addAll(ex);
                sa.getRootAbility().setActivatingPlayer(caster);
                final int most = Math.max(0, CombatTricks.withTargets(sa, all,
                        () -> ManaPlans.maxPayableX(sa.getRootAbility(), caster)));
                final List<Card> killed = new ArrayList<>();
                boolean face = false;
                for (forge.game.GameEntity e : all) {
                    if (e instanceof Card c) {
                        killed.add(c);
                    } else {
                        face = true;
                    }
                }
                final int least = CombatTricks.leastKillingX(sa, killed, k, most);
                xs.add(least);
                int share = CombatTricks.damageShare(sa, least, k);
                for (int x = least + 1; face && x <= most; x++) {
                    final int sx = CombatTricks.damageShare(sa, x, k);
                    if (sx > share) {
                        xs.add(x);
                        share = sx;
                    }
                }
            } else {
                xs.add(-2);
            }
            for (int xk : xs) {
                final CombatTricks.Sel s = setAt(sa, one, paid, caster, ex, xk, k);
                if (s != null) {
                    out.add(s);
                }
            }
        }
        return out;
    }

    /** One child of {@link #trickSets}: the bundled target and the extras {@code ex} at X {@code xk} (-2: the bundled
     *  template as it is), paid; null when a target is no trick at that X or the cast is not payable. */
    private static CombatTricks.Sel setAt(SpellAbility sa, CombatTricks.Sel one, List<Card> paid, Player caster,
                                          List<forge.game.GameEntity> ex, int xk, int k) {
        final CombatTricks.Sel s = new CombatTricks.Sel();
        final CombatTricks.Tpl first = ex.isEmpty() ? one.tpls.get(0)
                : CombatTricks.preCombat(sa, one.tpls.get(0).target, caster, xk, k);
        if (first == null) {
            return null;                                   // at that X its share does not kill the bundled target
        }
        s.tpls.add(first);
        s.counts.add(1);
        final List<Integer> keys = new ArrayList<>();
        for (forge.game.GameEntity e : ex) {
            final CombatTricks.Tpl t = e instanceof Player pl ? CombatTricks.faceShare(sa, first, pl, xk, k)
                    : CombatTricks.preCombat(sa, (Card) e, caster, xk, k);
            if (t == null) {
                return null;                               // a target that is not a trick: this choice keeps no child
            }
            s.tpls.add(t);
            s.counts.add(1);
            keys.add(CombatSolver.entityKey(e));
        }
        if (ex.isEmpty()) {
            s.paidBy = paid;
            s.plans = one.plans;
        } else if (!CombatTricks.payInto(s, CombatTricks.sources(caster, one.tpls.get(0).tapsHost
                ? java.util.Set.of(one.tpls.get(0).host.getId()) : java.util.Set.of()))) {
            return null;                                   // the further targets raise its cost past what is free
        }
        s.extraTargets = keys;
        return s;
    }

    /** Every subset of {@code cands} from {@code from} on of at most {@code most} cards, smallest first. */
    private static void combos(List<forge.game.GameEntity> cands, int from, int most, List<forge.game.GameEntity> cur,
                               List<List<forge.game.GameEntity>> out) {
        out.add(new ArrayList<>(cur));
        if (cur.size() == most) {
            return;
        }
        for (int i = from; i < cands.size(); i++) {
            cur.add(cands.get(i));
            combos(cands, i + 1, most, cur, out);
            cur.remove(cur.size() - 1);
        }
    }

    /** Where the windows' time goes, per part (the report's split): the search with nothing done, the layers, reading a
     *  candidate as a trick, an in-place candidate's attack search and its board values, a copy candidate, verify. */
    static final int PART_NONE = 0, PART_LAYERS = 1, PART_SET = 2, PART_ATTACK = 3, PART_BOARD = 4, PART_COPY = 5,
            PART_VERIFY = 6;
    private static final String[] PART_NAMES = {"nothing done", "layers", "reading tricks", "in-place attack",
            "in-place boards", "copies", "verify"};
    static final AtomicLong[] PART_NANOS = new AtomicLong[PART_NAMES.length];

    static {
        for (int i = 0; i < PART_NANOS.length; i++) {
            PART_NANOS[i] = new AtomicLong();
        }
    }

    /** Adds the time since {@code since} to part {@code k} (none for k < 0) and returns now. */
    static long part(int k, long since) {
        final long now = System.nanoTime();
        if (k >= 0) {
            PART_NANOS[k].addAndGet(now - since);
        }
        return now;
    }

    static String parts() {
        final StringBuilder b = new StringBuilder();
        for (int i = 0; i < PART_NAMES.length; i++) {
            b.append(i == 0 ? "" : ", ").append(PART_NAMES[i]).append(String.format(" %.1f s", PART_NANOS[i].get() / 1e9));
        }
        return b.toString();
    }

    /**
     * -Daz.trace=precombatverify (MEASUREMENT): every candidate searched in place is also scored the old way, on game
     * copies, and both written here, one row each, flushed: how far the in-place search moves a window's scores and picks.
     * It changes nothing played (the in-place score decides); the copies it makes draw from the game's generator.
     */
    static final String VERIFY_LOG = AzFlags.tracePath("precombatverify");
    static final boolean VERIFY = !VERIFY_LOG.isEmpty();
    private static java.io.PrintWriter verifyOut;

    static synchronized void verify(NetAgent agent, ExternalController ctl, Game g, String window, String play,
                                    float inPlace, float copies) {
        try {
            if (verifyOut == null) {
                final java.nio.file.Path p = java.nio.file.Paths.get(VERIFY_LOG);
                final boolean fresh = !java.nio.file.Files.exists(p);
                verifyOut = new java.io.PrintWriter(java.nio.file.Files.newBufferedWriter(p,
                        java.nio.charset.StandardCharsets.UTF_8, java.nio.file.StandardOpenOption.CREATE,
                        java.nio.file.StandardOpenOption.APPEND));
                if (fresh) {
                    verifyOut.println("game\tseat\tturn\twindow\tplay\tin_place\tcopies");
                }
            }
            verifyOut.printf("%d\t%d\t%d\t%s\t%s\t%.5f\t%.5f%n", agent.gameId(), ctl.seatIndex(),
                    g.getPhaseHandler().getTurn(), window, play.replace('\t', ' '), inPlace, copies);
            verifyOut.flush();
        } catch (java.io.IOException e) {
            throw new RuntimeException("cannot write the precombat verify log " + VERIFY_LOG, e);
        }
    }

    /**
     * -Daz.trace=precombatlog (<tracedir>/precombatlog.tsv): one row per action played before a combat, ours (PreCombat) or before theirs (OppPreCombat),
     * appended and flushed: the deal, our seat (which leg of a mirrored eval), the turn, the window, the play, its score,
     * passing's score and the margin. What sets each window's margin: the margin above which the deals where the window
     * fired come out better than the base eval's.
     */
    static final String FIRE_LOG = AzFlags.tracePath("precombatlog");
    private static java.io.PrintWriter fireOut;

    static synchronized void fired(long game, int seat, int turn, String window, String play, float score, float none) {
        if (FIRE_LOG.isEmpty()) {
            return;
        }
        try {
            if (fireOut == null) {
                final java.nio.file.Path p = java.nio.file.Paths.get(FIRE_LOG);
                final boolean fresh = !java.nio.file.Files.exists(p);
                fireOut = new java.io.PrintWriter(java.nio.file.Files.newBufferedWriter(p,
                        java.nio.charset.StandardCharsets.UTF_8, java.nio.file.StandardOpenOption.CREATE,
                        java.nio.file.StandardOpenOption.APPEND));
                if (fresh) {
                    fireOut.println("game\tseat\tturn\twindow\tplay\tscore\tnone\tmargin");
                }
            }
            fireOut.printf("%d\t%d\t%d\t%s\t%s\t%.5f\t%.5f\t%.5f%n", game, seat, turn, window,
                    play.replace('\t', ' '), score, none, score - none);
            fireOut.flush();
        } catch (java.io.IOException e) {
            throw new RuntimeException("cannot write the precombat log " + FIRE_LOG, e);
        }
    }

    /** The candidate-size histogram as "size:decisions" for every size seen, and what the cap cut. */
    private static String sizeReport() {
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < SIZES.length(); i++) {
            if (SIZES.get(i) > 0) {
                sb.append(sb.length() == 0 ? "" : " ").append(i).append(i == SIZES.length() - 1 ? "+" : "").append(':')
                        .append(SIZES.get(i));
            }
        }
        return String.format("  PRECOMBAT CANDIDATES (larger of layers/casts per decision, before the cap of %d): %s;"
                + " %,d decisions capped, %,d candidates cut%n", MAX, sb, CAPPED.get(), CAP_CUT.get());
    }

    static String report() {
        return variantReport() + sizeReport()
                + String.format("  PRECOMBAT HASTE GIVEN: %,d root searches offered a creature cast for the haste a permanent"
                        + " of ours gives it, %,d such casts played before combat%n", HASTE_GIVEN_OFFERED.get(),
                        HASTE_GIVEN_PLAYED.get())
                + String.format("  PRECOMBAT WALKER CHARGE: %,d loyalty branches charged for the activation they spend, %,d"
                        + " of them played before combat%n", WALKER_CHARGED.get(), WALKER_CHARGED_PLAYED.get())
                + String.format("  PRECOMBAT CONVOKE: %,d convoke casts searched over their convoke sets, %,d played with a"
                        + " set other than the option's own%n", CONVOKE_SEARCHED.get(), CONVOKE_CHANGED.get())
                + String.format("  COMBAT ACTIONS: %,d abilities cataloged (%,d combat actions), %,d policy picks of one"
                        + " handed to the pre-combat root%n", CATALOGED.get(),
                        CATALOG.values().stream().filter(Boolean::booleanValue).count(), COMBAT_ONLY_TO_ROOT.get())
                + String.format("  PRECOMBAT: %,d precombat-main passes searched, %,d action searches (%,d in place), %,d actions played"
                + " before combat, %.1f s%n    split (both windows): %s%n    line: %,d stops passed, %,d dropped (a response or"
                + " a trigger), %,d declared from the root's search, %,d searched again (board changed); root audit %,d"
                + " branches, %,d differ; commit audit %,d declarations, %,d differ; modelled boards %,d, %,d read differently%n    node: %,d children cut by their"
                + " siblings' bound (%,d of them on copy boards), %,d of their attacks stopped early; %,d tricks not payable (no"
                + " child); judge could not rank %,d payments%n"
                + "    shared walk: %,d attacks walked, %,d asked again, %,d stopped at a cap (used as a prefix), %,d responses"
                + " filtered; tree audit %,d lists, %,d plans missing (MUST be 0), %,d missing that let lethal through (a"
                + " collapsed subtree's other representative), %,d lists from a capped walk not compared; %,d plans past the"
                + " assignment's combination cap%n", ASKED.get(), SEARCHED.get(), IN_PLACE.get(),
                PLAYED.get(), NANOS.get() / 1e9, parts(), LINE_PASSED.get(), LINE_DROPPED.get(), LINE_DECLARED.get(),
                LINE_RESEARCHED.get(), ROOT_AUDITED.get(), ROOT_MISMATCH.get(), COMMIT_AUDITED.get(), COMMIT_MISMATCH.get(),
                MODEL_AUDITED.get(), MODEL_DIFFERED.get(),
                CombatSolver.ROOT_CUT.get() + COPY_CUT.get(), COPY_CUT.get(), CombatSolver.ROOT_STOPPED.get(),
                UNPAYABLE.get(), ExternalController.JUDGE_UNRANKED.get(),
                CombatSolver.NODES_BUILT.get(), CombatSolver.NODES_REUSED.get(), CombatSolver.NODES_CAPPED.get(),
                CombatSolver.DERIVED_PLANS.get(), CombatSolver.AUDITED_LISTS.get(), CombatSolver.AUDIT_MISSING.get(),
                CombatSolver.AUDIT_MISSING_LETHAL.get(), CombatSolver.AUDIT_PREFIX.get(), CombatSolver.ASSIGN_CAPPED.get());
    }
}
