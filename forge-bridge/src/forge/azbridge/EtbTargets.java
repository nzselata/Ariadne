package forge.azbridge;

import forge.game.GameEntity;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;
import forge.game.trigger.Trigger;
import forge.game.trigger.TriggerType;

/**
 * *** WHAT A PERMANENT'S OWN ENTERS TRIGGER WOULD HAVE TO AIM AT, IF IT WERE CAST NOW. ***
 *
 * <p>Nekrataal, Sower of Temptation, Reclamation Sage: most of the card is its enters-the-battlefield trigger, and the
 * trigger is not the spell's target, so a cast option's target columns say nothing about it. Cast into a board with
 * nothing of the opponent's to aim at, the trigger is wasted and the card is far below what it is worth on average;
 * the card's identity alone cannot tell the net that, the board has to. This counts the trigger's legal targets on the
 * board as it stands: the opponent's (their permanents and cards, and the opponents themselves) and ours.
 *
 * <p>IDLE: the trigger is removal (destroy, take, damage, fight, tap, sacrifice, discard, or move a permanent off the
 * battlefield) and nothing of an opponent's is a legal target. A trigger that returns a card from our graveyard
 * (Eternal Witness), or can only aim at our own things (Restoration Angel's blink), is not removal and is never idle. A feature and a replay point, never a
 * veto: sometimes the body is worth casting anyway.
 *
 * <p>Read on the card as it sits in hand, before it is cast, so a target restriction that depends on the card being on
 * the battlefield ("another target creature") counts the card itself out, which is what the trigger will do too.
 */
final class EtbTargets {
    private EtbTargets() {
    }

    /** {targeting 1, legal targets an opponent controls or is, legal targets we control or are, removal 0/1}. */
    static final int TARGETING = 0;
    static final int THEIRS = 1;
    static final int OURS = 2;
    static final int REMOVAL = 3;

    /**
     * The first targeting link of the cast card's own enters trigger, counted as above; null when {@code cast} is not a
     * permanent spell or its card has no targeting enters trigger.
     */
    static int[] of(SpellAbility cast, Player me) {
        if (me == null) {
            return null;
        }
        try {
            for (final SpellAbility ex : ownEtb(cast)) {
                for (SpellAbility x = ex; x != null; x = x.getSubAbility()) {
                    if (!x.usesTargeting() || x.getTargetRestrictions() == null) {
                        continue;
                    }
                    return count(x, me);
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("EtbTargets.of", e);
            return null;                       // a script this cannot read: no columns, never a failed decision
        }
        return null;
    }

    /**
     * The abilities of the cast card's own enters triggers, in the card's trigger order: a ChangesZone trigger to the
     * battlefield whose ValidCard is the card itself; one that needs the card kicked (Card.Self+kicked, Gatekeeper of
     * Malakir) only for a kicked version. Empty when {@code cast} is not a permanent spell or the script cannot be read.
     */
    static java.util.List<SpellAbility> ownEtb(SpellAbility cast) {
        if (cast == null || !cast.isSpell()) {
            return java.util.List.of();
        }
        final Card host = cast.getHostCard();
        if (host == null || !host.isPermanent()) {
            return java.util.List.of();
        }
        final java.util.List<SpellAbility> out = new java.util.ArrayList<>(2);
        try {
            for (final Trigger t : host.getTriggers()) {
                if (t.getMode() != TriggerType.ChangesZone || !"Battlefield".equals(t.getParam("Destination"))) {
                    continue;
                }
                final String vc = t.getParam("ValidCard");
                if (vc == null || !vc.contains("Card.Self")) {
                    continue;                  // another card entering: not this card's own arrival
                }
                if (vc.contains("Card.Self+kicked") && !cast.isKicked()) {
                    continue;                  // "if it was kicked": not this version's trigger
                }
                final SpellAbility ex = t.ensureAbility();
                if (ex != null) {
                    out.add(ex);
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("EtbTargets.ownEtb", e);
            return java.util.List.of();
        }
        return out;
    }

    /** The trigger is removal and nothing of an opponent's can be aimed at: casting now wastes it. */
    static boolean idle(int[] e) {
        return e != null && e[REMOVAL] == 1 && e[THEIRS] == 0;
    }

    private static int[] count(SpellAbility x, Player me) {
        final TargetRestrictions tr = x.getTargetRestrictions();
        final Player prev = x.getActivatingPlayer();
        x.setActivatingPlayer(me);
        int theirs = 0;
        int ours = 0;
        try {
            for (final GameEntity ge : tr.getAllCandidates(x, false)) {
                if (ge == null || !x.canTarget(ge)) {
                    continue;
                }
                final Player owner = ge instanceof Player p ? p : ge instanceof Card c ? c.getController() : null;
                if (owner == null) {
                    continue;
                }
                if (owner.equals(me)) {
                    ours++;
                } else if (owner.isOpponentOf(me)) {
                    theirs++;
                }
            }
        } finally {
            if (prev != null) {
                x.setActivatingPlayer(prev);
            }
        }
        return new int[]{1, theirs, ours, removal(x) ? 1 : 0};
    }

    private static boolean removal(SpellAbility x) {
        final ApiType api = x.getApi();
        if (api == null) {
            return false;
        }
        // aimed only at our own things (Restoration Angel's blink, a sacrifice outlet): never removal
        final String valid = x.getParam("ValidTgts");
        if (valid != null && (valid.contains("YouCtrl") || valid.contains("YouOwn"))) {
            return false;
        }
        switch (api) {
            case Destroy:
            case GainControl:
            case DealDamage:
            case Fight:
            case Tap:
            case Sacrifice:
            case Discard:
                return true;
            case ChangeZone: {
                // off the battlefield (exile, bounce, tuck); a return FROM the graveyard is not removal
                final String origin = x.getParam("Origin");
                return origin == null || origin.contains("Battlefield");
            }
            default:
                return false;
        }
    }
}
