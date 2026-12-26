package forge.azbridge;

import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.List;

/**
 * *** PROTECTION, PRICED BY THE RULES. *** Four EXTRA candidate columns (CandidateFeatures.PROTECT_NAMES):
 *
 * <ul>
 * <li>on an option of ours that targets our OWN permanent: {@code target_under_attack} -- an opponent's spell or ability
 *     on the stack would remove it (aimed at it, or a sweeper that takes it); {@code protects_target} -- what this option
 *     grants beats that threat;</li>
 * <li>on a colour choice: {@code colour_beats_incoming} -- naming this colour beats a threat on the stack to our
 *     permanent (the choosing ability's target, else any of ours); {@code colour_share_estimate} -- the share of the
 *     opponent's estimated unseen nonland cards of this colour, for protection named ahead of the threat.</li>
 * </ul>
 *
 * <p>What beats what (only these grants count; anything else protects nothing here):
 * <ul>
 * <li>INDESTRUCTIBLE beats destroy and lethal damage, aimed or swept; not -N/-N, exile, bounce;</li>
 * <li>HEXPROOF / SHROUD beat anything AIMED at the permanent (the target turns illegal, the spell does nothing), never
 *     a sweeper;</li>
 * <li>PROTECTION FROM a colour beats anything aimed at it from a source of that colour, and a sweeper only when the
 *     sweeper deals damage from a source of that colour (damage is prevented; destroy-all and -N/-N-all are not
 *     stopped). "A colour of your choice" beats whatever a colour can.</li>
 * </ul>
 * Recognised by the effect's kind and the grant's keyword, never by card name.
 */
final class Protect {
    private Protect() {
    }

    enum Kind { DESTROY, DAMAGE, SHRINK, MOVE }

    /** An opponent's stack item that would remove our permanent: whether it is aimed at it, how, its colours, and
     *  whether it says what it destroys or damages can't be regenerated (NoRegen). */
    record Threat(boolean aimed, Kind kind, int colours, boolean noRegen) {
    }

    /** What an option grants its target. any: protection from a colour chosen as it resolves. */
    record Grant(boolean indestructible, boolean hexproof, int protectionColours, boolean anyColour) {
        boolean some() {
            return indestructible || hexproof || protectionColours != 0 || anyColour;
        }
    }

    private static int colours(Card c) {
        return c == null ? 0 : c.getColor().getColor() & 0x1F;
    }

    /** How {@code x} removes {@code p} as an effect (no targeting test), or null when it does not. */
    private static Kind removes(SpellAbility x, Card p) {
        final ApiType api = x.getApi();
        if (api == null) {
            return null;
        }
        final int tl = p.getNetToughness() - p.getDamage();
        final boolean ind = p.hasKeyword(forge.game.keyword.Keyword.INDESTRUCTIBLE);
        final Card host = x.getHostCard();
        switch (api) {
            case Destroy:
            case DestroyAll:
                return ind ? null : Kind.DESTROY;
            case DealDamage:
            case DamageAll: {
                final int dmg = CandidateFeatures.liveAmount(host, x.getParam("NumDmg"), x);
                return !ind && dmg > 0 && dmg >= tl ? Kind.DAMAGE : null;
            }
            case Pump:
            case PumpAll: {
                final int dd = CandidateFeatures.liveAmount(host, x.getParam("NumDef"), x);
                return dd < 0 && tl + dd <= 0 ? Kind.SHRINK : null;
            }
            case Attach: {
                final int[] d = CandidateFeatures.attachDelta(x);
                return d[1] < 0 && tl + d[1] <= 0 ? Kind.SHRINK : null;
            }
            case ChangeZone:
            case ChangeZoneAll: {
                final String origin = x.getParam("Origin");
                return origin == null || origin.contains("Battlefield") ? Kind.MOVE : null;
            }
            default:
                return null;
        }
    }

    private static boolean onTargets(SpellAbility sub) {
        final String d = sub.getParam("Defined");
        final String t = sub.getParam("ChangeType");
        return (d != null && (d.contains("Targeted") || d.contains("Remembered")))
                || (t != null && (t.contains("Targeted") || t.contains("IsRemembered")));
    }

    /** The opponents' stack items that would remove {@code p}, aimed at it or swept. */
    static List<Threat> incoming(Player me, Card p) {
        final List<Threat> out = new ArrayList<>();
        if (me == null || p == null || p.getGame() == null) {
            return out;
        }
        for (SpellAbilityStackInstance si : p.getGame().getStack()) {
            final SpellAbility sa = si.getSpellAbility();
            if (sa == null || me.equals(sa.getActivatingPlayer())) {
                continue;
            }
            final int col = colours(sa.getHostCard());
            boolean aimedAtP = false;
            for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                try {
                    if (x.usesTargeting() && x.getTargets() != null && x.getTargets().contains(p)) {
                        aimedAtP = true;
                    }
                    final boolean applies = aimedAtP && (x.usesTargeting() || onTargets(x));
                    final boolean swept = x.hasParam("ValidCards")
                            && p.isValid(x.getParam("ValidCards").split(","), sa.getActivatingPlayer(), sa.getHostCard(), x);
                    if (!applies && !swept) {
                        continue;
                    }
                    final Kind k = removes(x, p);
                    if (k != null) {
                        out.add(new Threat(applies, k, col, CandidateFeatures.cantRegenerate(sa)));
                        break;
                    }
                } catch (RuntimeException ignored) {
                    Failures.fail("Protect.incoming", ignored);
                    // an effect we cannot read is no threat here
                }
            }
        }
        return out;
    }

    /** What {@code sa} grants the permanent it targets: indestructible, hexproof/shroud, protection from colours. */
    static Grant grantOf(SpellAbility sa) {
        boolean ind = false, hex = false, any = false;
        int prot = 0;
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            if (api == ApiType.Pump || api == ApiType.PumpAll) {
                final String kw = x.getParam("KW");
                if (kw != null) {
                    for (String k : kw.split("&")) {
                        final String t = k.trim();
                        if (t.equalsIgnoreCase("Indestructible")) {
                            ind = true;
                        } else if (t.equalsIgnoreCase("Hexproof") || t.equalsIgnoreCase("Shroud")) {
                            hex = true;
                        } else if (t.startsWith("Protection from ")) {
                            prot |= colourMaskOf(t.substring("Protection from ".length()));
                        }
                    }
                }
            } else if (api == ApiType.Protection) {
                final String gains = x.getParam("Gains");
                if (gains == null) {
                    continue;
                }
                if (gains.equalsIgnoreCase("Choice")) {
                    any = true;
                } else {
                    for (String g : gains.split(",")) {
                        prot |= colourMaskOf(g.trim());
                    }
                }
            }
        }
        return new Grant(ind, hex, prot, any);
    }

    private static int colourMaskOf(String name) {
        try {
            return forge.card.MagicColor.fromName(name.toLowerCase(java.util.Locale.ROOT)) & 0x1F;
        } catch (RuntimeException e) {
            Failures.fail("Protect.colourMaskOf", e);
            return 0;
        }
    }

    /** Does the grant beat the threat (see the class comment)? A protection colour of the grant's choice: any colour. */
    static boolean beats(Grant g, Threat t) {
        if (g.indestructible() && (t.kind() == Kind.DESTROY || t.kind() == Kind.DAMAGE)) {
            return true;
        }
        if (g.hexproof() && t.aimed()) {
            return true;
        }
        final boolean colourOk = (g.anyColour() && t.colours() != 0) || (g.protectionColours() & t.colours()) != 0;
        return colourOk && (t.aimed() || t.kind() == Kind.DAMAGE);
    }

    /** Does naming {@code colourMask} as protection beat the threat? */
    static boolean colourBeats(int colourMask, Threat t) {
        return (colourMask & t.colours()) != 0 && (t.aimed() || t.kind() == Kind.DAMAGE);
    }

    static final java.util.concurrent.atomic.AtomicLong UNDER_ATTACK = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROTECTS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong COLOUR_BEATS = new java.util.concurrent.atomic.AtomicLong();

    static String report() {
        return String.format("PROTECTION COLUMNS: %,d options whose own target is under attack, %,d of them protect it; "
                + "%,d colour options that beat an incoming threat | colour rule: %,d colours named, "
                + "%,d over the policy's pick%n", UNDER_ATTACK.get(), PROTECTS.get(), COLOUR_BEATS.get(),
                COLOUR_RULED.get(), COLOUR_OVERRODE.get());
    }

    /** {target_under_attack, protects_target} for an option of ours aimed at our own permanent {@code target}. */
    static float[] forOwnTarget(Player me, SpellAbility sa, Card target) {
        if (me == null || sa == null || target == null || !me.equals(target.getController())) {
            return null;
        }
        final List<Threat> th = incoming(me, target);
        if (th.isEmpty()) {
            return null;
        }
        UNDER_ATTACK.incrementAndGet();
        final Grant g = grantOf(sa);
        boolean prot = false;
        if (g.some()) {
            for (Threat t : th) {
                prot |= beats(g, t);
            }
        }
        if (prot) {
            PROTECTS.incrementAndGet();
        }
        return new float[]{1f, prot ? 1f : 0f};
    }

    /** {colour_beats_incoming, colour_share_estimate} for a colour option chosen for {@code context}. */
    static float[] forColour(Player me, SpellAbility context, int colourMask) {
        if (me == null || colourMask == 0) {
            return null;
        }
        boolean beat = false;
        for (Threat t : threatsTo(me, context)) {
            beat |= colourBeats(colourMask, t);
        }
        if (beat) {
            COLOUR_BEATS.incrementAndGet();
        }
        return new float[]{beat ? 1f : 0f, AltAnswers.colourShare(me, colourMask)};
    }

    /**
     * THE PROTECTION COLOUR IS NAMED BY THE RULES. Where some colour beats a threat on the
     * stack to the permanent being protected, the colour beating the most threats is named (the policy's ranking breaks
     * ties); otherwise the policy names it. A fact of the stack, not a valuation: the wrong colour leaves the creature to
     * die and spends the card, and the choice is too rare inside base games for a rollout ever to deviate there.
     */
    static final java.util.concurrent.atomic.AtomicLong COLOUR_RULED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong COLOUR_OVERRODE = new java.util.concurrent.atomic.AtomicLong();

    /** The rule's pick among protection colour options, or -1 (no colour beats a threat: the policy's pick stands). */
    /** Is this a protection colour choice where some offered colour beats a threat on the stack to what it protects
     *  ({@link #colourPick}'s class: the rule names the colour)? */
    static boolean beatsAThreat(List<ExternalDecisionOption> options) {
        SpellAbility ctx = null;
        for (ExternalDecisionOption o : options) {
            if (o.protectChoice && o.contextAbility != null) {
                ctx = o.contextAbility;
                break;
            }
        }
        if (ctx == null) {
            return false;
        }
        final List<Threat> th = threatsTo(ctx.getActivatingPlayer(), ctx);
        for (ExternalDecisionOption o : options) {
            if (!o.protectChoice || o.isPass) {
                continue;
            }
            for (Threat t : th) {
                if (colourBeats(o.colorMask & 0xFF, t)) {
                    return true;
                }
            }
        }
        return false;
    }

    static int colourPick(List<ExternalDecisionOption> options, float[] logits, int pick) {
        if (options.isEmpty()) {
            return -1;
        }
        SpellAbility ctx = null;
        for (ExternalDecisionOption o : options) {
            if (o.protectChoice && o.contextAbility != null) {
                ctx = o.contextAbility;
                break;
            }
        }
        if (ctx == null) {
            return -1;
        }
        final List<Threat> th = threatsTo(ctx.getActivatingPlayer(), ctx);
        if (th.isEmpty()) {
            return -1;
        }
        int best = -1;
        int bestN = 0;
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            if (!o.protectChoice || o.isPass) {
                continue;
            }
            int n = 0;
            for (Threat t : th) {
                if (colourBeats(o.colorMask & 0xFF, t)) {
                    n++;
                }
            }
            if (n > bestN || (n == bestN && n > 0 && logits[i] > logits[best])) {
                best = i;
                bestN = n;
            }
        }
        if (best < 0) {
            return -1;
        }
        COLOUR_RULED.incrementAndGet();
        if (best != pick) {
            COLOUR_OVERRODE.incrementAndGet();
        }
        return best;
    }

    /** The threats on the stack to the permanent protected: the choosing ability's target if ours, else all of ours. */
    private static List<Threat> threatsTo(Player me, SpellAbility context) {
        final List<Threat> out = new ArrayList<>();
        if (me == null) {
            return out;
        }
        // the permanent being protected: the choosing ability's target if it is ours, else every permanent of ours
        final List<Card> ours = new ArrayList<>();
        if (context != null) {
            for (SpellAbility x = context; x != null; x = x.getSubAbility()) {
                if (x.getTargets() != null) {
                    for (Object o : x.getTargets()) {
                        if (o instanceof Card c && me.equals(c.getController())) {
                            ours.add(c);
                        }
                    }
                }
            }
            if (ours.isEmpty() && context.getHostCard() != null && context.getHostCard().getGame() != null) {
                for (SpellAbility p = context.getParent(); p != null; p = p.getParent()) {
                    if (p.getTargets() != null) {
                        for (Object o : p.getTargets()) {
                            if (o instanceof Card c && me.equals(c.getController())) {
                                ours.add(c);
                            }
                        }
                    }
                }
            }
        }
        if (ours.isEmpty()) {
            ours.addAll(me.getCardsIn(ZoneType.Battlefield));
        }
        for (Card p : ours) {
            out.addAll(incoming(me, p));
        }
        return out;
    }
}
