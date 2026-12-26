package forge.azbridge;

import forge.StaticData;
import forge.card.CardStateName;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.staticability.StaticAbility;
import forge.game.staticability.StaticAbilityMode;
import forge.game.trigger.Trigger;
import forge.item.PaperCard;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * Which cards are ACTIVE: able to do something more than once, or to change what another card does. A pair of two
 * inert cards cannot loop (nothing in it can happen twice), and a pair with one inert card is the other card's combo
 * with "any card like this one", which the sweep leaves out by design: the finder searches only pairs of two active
 * cards. Read from Forge's parsed card, every face, keyword-made abilities included. A card is active when it has
 *
 * <ol>
 *   <li>an activated ability (mana abilities and keyword abilities such as equip, crew and cycling included);</li>
 *   <li>a triggered ability (keyword triggers such as undying, persist and prowess included);</li>
 *   <li>a static ability that does more than set its own card's characteristics or combat rules: cost changes,
 *       abilities granted to other objects, anthems, rules changes, and any permission to play the card from another
 *       zone (Gravecrawler casting itself from the graveyard);</li>
 *   <li>a spell effect, on an instant or sorcery, that can feed another action: it copies, creates, moves, untaps,
 *       plays or adds mana; or a keyword that recasts the spell (buyback, flashback, retrace, rebound, jump-start,
 *       escape). This rule is a judgment about effect types, not a reading of the parse, and the Spellbook check
 *       (tools/check_active_cards.py) exists to test it.</li>
 * </ol>
 */
final class LoopActive {

    private LoopActive() {
    }

    /** Effect types an instant or sorcery can feed another action with. */
    private static final Set<String> FEEDING = Set.of("CopyPermanent", "CopySpellAbility", "ChangeZone", "ChangeZoneAll",
            "Untap", "UntapAll", "TapOrUntap", "TapOrUntapAll", "Mana", "ManaReflected", "Token", "Play", "AddTurn",
            "Clone", "Charm", "RepeatEach", "Repeat", "Animate", "ExchangeControl", "GainControl", "DelayedTrigger",
            "Effect");

    /** What a self-only replacement may do and leave its card inert: enter tapped, or enter with counters. */
    private static final Set<String> SELF_ETB = Set.of("Tap", "PutCounter", "ETBTapped");

    /** Self-only static modes that only restrict how the card fights or when it is cast. */
    private static final Set<String> SELF_COMBAT = Set.of("CantBlockBy", "CantAttack", "CantBlock", "MustAttack",
            "MustBlock", "CantAttackUnless", "AttackRequirement", "MinMaxBlocker", "CastWithFlash", "CantBeBlockedBy",
            "BlockRestrict", "AttackRestrict", "CanAttackDefender", "CanBlockAny", "CantTarget");

    private static final List<String> RECAST_KEYWORDS = List.of("Buyback", "Flashback", "Retrace", "Rebound",
            "Jump-start", "Escape", "Aftermath");

    /** Why {@code c} is active, or null when it is inert. */
    static String why(Card c) {
        final CardStateName orig = c.getCurrentStateName();
        try {
            for (CardStateName sn : new ArrayList<>(c.getStates())) {
                c.setState(sn, false);
                final String w = whyThisFace(c);
                if (w != null) {
                    return (c.getStates().size() > 1 ? sn + ": " : "") + w;
                }
            }
            return null;
        } finally {
            c.setState(orig, false);
        }
    }

    private static String whyThisFace(Card c) {
        if (!c.getManaAbilities().isEmpty()) {
            return "mana ability";
        }
        for (SpellAbility sa : c.getSpellAbilities()) {
            if (sa.isActivatedAbility() || sa.isPwAbility()) {
                return "activated: " + text(sa);
            }
        }
        for (Trigger t : c.getTriggers()) {
            return "trigger: " + t.getMode();
        }
        for (StaticAbility s : c.getStaticAbilities()) {
            if (!selfOnly(s)) {
                return "static: " + s.getMode() + " " + s.getParamOrDefault("Affected", s.getParamOrDefault("ValidCard", ""));
            }
        }
        // a replacement effect changes what happens (Bruvac doubling a mill, Nyxbloom Ancient tripling mana, a Clone
        // entering as a copy), unless it only makes this card enter tapped or with counters
        for (forge.game.replacement.ReplacementEffect re : c.getReplacementEffects()) {
            final SpellAbility o = re.getOverridingAbility();
            final boolean selfEtb = "Card.Self".equals(re.getParamOrDefault("ValidCard", ""))
                    && (o == null || (o.getApi() != null && SELF_ETB.contains(o.getApi().name()) && o.getSubAbility() == null));
            if (!selfEtb) {
                return "replacement: " + re.getMode() + (o != null && o.getApi() != null ? " " + o.getApi() : "");
            }
        }
        for (forge.game.keyword.KeywordInterface k : c.getKeywords()) {
            for (String kw : RECAST_KEYWORDS) {
                if (k.getOriginal().startsWith(kw)) {
                    return "recast keyword: " + kw;
                }
            }
        }
        if (c.isInstant() || c.isSorcery()) {
            for (SpellAbility sa : c.getSpellAbilities()) {
                for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                    if (x.getApi() != null && FEEDING.contains(x.getApi().name())) {
                        return "spell effect: " + x.getApi().name();
                    }
                }
            }
        }
        return null;
    }

    /** A static that only sets its own card's characteristics, or only restricts its own combat or casting time. */
    private static boolean selfOnly(StaticAbility s) {
        final String affected = s.getParamOrDefault("Affected", s.getParamOrDefault("ValidCard", ""));
        if (!affected.equals("Card.Self")) {
            return false;
        }
        if (s.hasParam("MayPlay") || s.hasParam("MayPlayWithoutManaCost") || s.hasParam("AffectedZone")) {
            return false;                                    // a permission to play it from elsewhere
        }
        // gaining abilities is more than a characteristic: Necrotic Ooze has the activated abilities of every creature
        // card in a graveyard, Trazyn those of the artifacts it exiled
        for (String p : List.of("GainsAbilitiesOf", "GainsAbilitiesOfDefined", "AddAbility", "AddTrigger",
                "AddStaticAbility", "AddReplacementEffect", "GainTextOf", "AddHiddenKeyword")) {
            if (s.hasParam(p)) {
                return false;
            }
        }
        for (StaticAbilityMode m : s.getMode()) {
            if (m != StaticAbilityMode.Continuous && !SELF_COMBAT.contains(m.name())) {
                return false;
            }
        }
        return true;
    }

    private static String text(SpellAbility sa) {
        final String d = sa.getDescription();
        return d == null ? "" : d.length() > 60 ? d.substring(0, 60) : d;
    }

    /** Classifies every name in {@code in} (one per line) on {@code game}, writing name, active, reason to {@code out}. */
    static void classify(Game game, Player me, Path in, Path out) throws IOException {
        final List<String> lines = new ArrayList<>();
        lines.add("name\tactive\twhy");
        int active = 0;
        int missing = 0;
        for (String raw : Files.readAllLines(in, StandardCharsets.UTF_8)) {
            final String name = raw.replace("﻿", "").trim();
            if (name.isEmpty()) {
                continue;
            }
            final PaperCard pc = StaticData.instance().getCommonCards().getCard(name);
            if (pc == null) {
                lines.add(name + "\t?\tnot in Forge");
                missing++;
                continue;
            }
            final Card c = forge.game.card.CardFactory.getCard(pc, me, game);
            String w;
            try {
                w = why(c);
            } catch (RuntimeException ex) {
                Failures.fail("LoopActive.classify", ex);
                w = "unreadable (" + ex.getClass().getSimpleName() + "): counted active";
            }
            if (w != null) {
                active++;
            }
            lines.add(name + "\t" + (w != null) + "\t" + (w == null ? "" : w.replace('\t', ' ')));
        }
        Files.write(out, lines, StandardCharsets.UTF_8);
        System.out.printf("LOOPACTIVE %d cards: %d active, %d inert, %d not in Forge -> %s%n", lines.size() - 1, active,
                lines.size() - 1 - active - missing, missing, out);
    }
}
