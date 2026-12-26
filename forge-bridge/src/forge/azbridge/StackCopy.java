package forge.azbridge;

import forge.ai.simulation.GameCopier;
import forge.game.Game;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.trigger.Trigger;
import forge.game.trigger.WrappedAbility;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** A GAME COPY CARRIES THE STACK. *** GameCopier copies every zone's cards but not the stack's items (Forge's own
 * copyStack is off, and keeps only spells and their first link's targets), so a copy taken while an opponent's removal
 * is on the stack has no removal: every line valued on it is valued as if the threat had never been cast. This puts the
 * live stack's items onto the copy, bottom to top, each as it stands -- the same ability of the copied host, every
 * link's targets (an item below it among them: a counterspell's spell), its X, under its live stack instance id -- with MagicStack.azPlace, which does
 * not cast it again.
 *
 * <p>Damage divided as its caster chose is copied with its division, target by target, here for the items this pushes
 * and by GameCopier.copyStack for the stack the copier copies: an item resolved without it has no amount for any target.
 *
 * <p>All or nothing: an item that cannot be copied exactly (a trigger whose host or triggering object is not on the copy,
 * a mode chosen from a charm, optional costs paid,
 * a divided item missing part of its division) leaves the copy's stack untouched and returns false, counted by
 * why, so a caller values nothing on a copy missing part of the stack.
 */
final class StackCopy {
    private StackCopy() {
    }

    static final AtomicLong COPIED = new AtomicLong();
    /** Triggers placed on copies' stacks. */
    static final AtomicLong TRIGGERS = new AtomicLong();

    /** A lookup failure's kind for the refusal counts: its text up to any parenthesised detail. */
    private static String kind(String why) {
        if (why == null) {
            return "?";
        }
        final int i = why.indexOf(" (");
        return i < 0 ? why : why.substring(0, i);
    }

    /** Copier stacks that differed from the live one and were replaced by the pushed items. */
    static final AtomicLong REBUILT = new AtomicLong();
    private static final Map<String, Integer> REFUSED = new TreeMap<>();

    /** {@link #refuse}, the trace naming both stacks item by item (host Name#id and every link's targets). */
    private static boolean refuse(String why, Game live, Game copy) {
        if (RespondSearch.TRACE) {
            System.out.println("  [stackcopy] " + why + ": live " + describe(live) + " | copy " + describe(copy)
                    + LogTag.where(live));
        }
        return refuse(why);
    }

    /** A stack, bottom to top: each item's host as Name#id, then each link's targets in brackets. */
    static String describe(Game g) {
        final StringBuilder b = new StringBuilder("[");
        final java.util.Iterator<SpellAbilityStackInstance> it = g.getStack().reverseIterator();
        while (it.hasNext()) {
            final SpellAbility sa = it.next().getSpellAbility();
            b.append(b.length() > 1 ? "; " : "");
            if (sa == null) {
                b.append("?");
                continue;
            }
            final Card h = sa.getHostCard();
            b.append(h == null ? "?" : h.getName() + "#" + h.getId()).append(sa.isTrigger() ? " (trigger)" : "");
            for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                if (x.usesTargeting() && x.getTargets() != null) {
                    final List<String> ts = new ArrayList<>();
                    for (GameObject o : x.getTargets()) {
                        ts.add(o instanceof Card c ? c.getName() + "#" + c.getId()
                                : o instanceof SpellAbility t && t.getHostCard() != null
                                ? "spell " + t.getHostCard().getName() + "#" + t.getHostCard().getId() : String.valueOf(o));
                    }
                    b.append(" ->").append(ts);
                }
            }
        }
        return b.append(']').toString();
    }

    /** Copies whose copier carried the resolving item alone, taken off ({@link #copy} with skipTop). */
    static final java.util.concurrent.atomic.AtomicLong SOLE_TOP_REMOVED = new java.util.concurrent.atomic.AtomicLong();

    private static synchronized boolean refuse(String why) {
        REFUSED.merge(why, 1, Integer::sum);
        if (RespondSearch.TRACE) {
            System.out.println("  [stackcopy] refused: " + why);
        }
        return false;
    }

    /** Puts {@code live}'s stack onto {@code copy} (made by {@code copier} from {@code live}); false, copying nothing, if
     *  any item cannot be copied as it stands. True with nothing to copy. */
    static boolean copy(Game live, GameCopier copier, Game copy) {
        return copy(live, copier, copy, false);
    }

    /**
     * {@link #copy}, and with {@code skipTop} the live stack's TOP item left out: it is the item resolving now (Forge
     * keeps an item on the stack until it finishes resolving), which a caller resolves on the copy itself, from the
     * link that is asking -- copied whole, it would resolve a second time.
     */
    static boolean copy(Game live, GameCopier copier, Game copy, boolean skipTop) {
        if (live.getStack().isEmpty()) {
            return true;
        }
        if (skipTop && live.getStack().size() == 1) {
            // *** THE RESOLVING ITEM ALONE IS STILL TAKEN OFF THE COPY. *** With nothing below it there is nothing to
            // copy, but the copier may have carried that item itself: left on, the caller resolved it from the asking
            // link and the stack then resolved it whole a second time (Pilfer discarded both candidates on every copy,
            // so every card was valued alike). Taken off as the deeper stack's is, its card left in the stack zone.
            if (!copy.getStack().isEmpty()) {
                if (!matches(live, copier, copy, true)) {
                    return refuse("the copier's stack is not the resolving item alone");
                }
                copy.getStack().remove(copy.getStack().peek());
                SOLE_TOP_REMOVED.incrementAndGet();
            }
            return true;
        }
        // *** A COPIER'S STACK THAT DIFFERS IS REBUILT, NOT REFUSED. *** The copier carries spells only, so a stack holding
        // an activated ability (a firebreathing pump, a pinger's ping) never matched, and every response to it was
        // handed back to the policy. Such a stack is replaced by the items pushed below, each as it stands; the
        // copier's items are taken off only once every live item has been found, so a refusal leaves the copy as it was.
        boolean rebuild = false;
        if (!copy.getStack().isEmpty() && skipTop) {
            // the copier carried the live stack, the resolving item included: used when it matches item for item, with
            // that item taken off (the caller resolves it from the asking link; left on, the rest of the stack would
            // resolve it a second time). Its card stays in the stack zone for the caller to finish.
            if (matches(live, copier, copy, true)) {
                copy.getStack().remove(copy.getStack().peek());
                return counted();
            }
            rebuild = true;
        } else if (!copy.getStack().isEmpty()) {
            // the copier copied the stack itself (GameSimulator.COPY_STACK). Used when it matches the live stack item
            // for item, each as it stands, its division included (GameCopier.copyStack)
            if (matches(live, copier, copy, false)) {
                return counted();
            }
            rebuild = true;
        }
        if (rebuild && RespondSearch.TRACE) {
            System.out.println("  [stackcopy] rebuilding: live " + describe(live) + " | copy " + describe(copy)
                    + LogTag.where(live));
        }
        // a live item's copy, for a later item that targets it (a counterspell): items are found bottom to top
        final java.util.Map<SpellAbility, SpellAbility> itemCopies = new java.util.IdentityHashMap<>();
        final List<SpellAbility[]> pairs = new ArrayList<>();
        final List<SpellAbilityStackInstance> items = new ArrayList<>();
        live.getStack().reverseIterator().forEachRemaining(items::add);       // bottom to top
        if (skipTop) {
            items.remove(items.size() - 1);
        }
        for (SpellAbilityStackInstance item : items) {
            final SpellAbility sa = item.getSpellAbility();
            if (sa == null) {
                return refuse("no ability");
            }
            // src: the live ability whose links are copied; copySa: the copy's ability that takes them; placed (below):
            // what goes on the copy's stack -- copySa, or for a trigger the wrapper Forge's trigger handler puts there
            final SpellAbility src;
            final SpellAbility copySa;
            final Player decider;
            if (sa instanceof WrappedAbility w) {
                // *** A TRIGGER ON THE STACK IS COPIED AS ITS HANDLER PUT IT THERE. *** Refused, every response to an
                // ETB bounce or exile (Aether Adept, Banisher Priest) was handed back to the policy. The copied host's
                // trigger at the live one's place (TargetSearch.triggerOfCopy, the lookup the target search uses), its
                // ability COPIED as TriggerHandler copies it -- two instances of one trigger never share an ability --
                // with the live instance's triggering objects, activator, optional mark and every link's targets, in a
                // wrapper with the same decider, which asks a "may" when it resolves, as live.
                src = w.getWrappedAbility();
                if (src == null || src.getApi() == forge.game.ability.ApiType.Charm) {
                    return refuse(src == null ? "trigger: nothing wrapped" : "trigger: charm (modes chosen on the stack)",
                            live, copy);
                }
                final Trigger ct = TargetSearch.triggerOfCopy(copier, w.getTrigger(), src.getHostCard());
                if (ct == null) {
                    return refuse("trigger: " + kind(TargetSearch.why()), live, copy);
                }
                final Object who = copier.find(src.getActivatingPlayer());
                if (!(who instanceof Player)) {
                    return refuse("trigger: activator not found");
                }
                final SpellAbility base = ct.ensureAbility();
                if (base == null) {
                    return refuse("trigger: no ability on the copied trigger", live, copy);
                }
                copySa = base.copy(ct.getHostCard(), (Player) who, false, true);
                copySa.setTrigger(ct);
                if (!TargetSearch.triggeringObjectsOnCopy(copier, src, copySa, itemCopies::get)) {
                    return refuse("trigger: triggering object not on the copy", live, copy);
                }
                copySa.setActivatingPlayer((Player) who);
                copySa.setOptionalTrigger(src.isOptionalTrigger());
                if (w.getDecider() != null) {
                    final Object d = copier.find(w.getDecider());
                    if (!(d instanceof Player)) {
                        return refuse("trigger: decider not found");
                    }
                    decider = (Player) d;
                } else {
                    decider = null;
                }
            } else {
                if (sa.isTrigger()) {
                    return refuse("trigger not wrapped", live, copy);
                }
                if (sa.getApi() == forge.game.ability.ApiType.Charm) {
                    return refuse("charm");
                }
                if (sa.getOptionalCosts().iterator().hasNext()) {
                    return refuse("optional costs paid");
                }
                // a stack instance of an activated ability is a copy of the host's ability (MagicStack.add): find the
                // copy's counterpart by the original's position among its host's abilities
                final SpellAbility orig = sa.getOriginalAbility() != null ? sa.getOriginalAbility() : sa;
                src = sa;
                copySa = XExpand.findSa(copier, orig);
                decider = null;
                if (copySa == null) {
                    return refuse("ability not found on the copy");
                }
                final Object who = copier.find(sa.getActivatingPlayer());
                if (!(who instanceof Player)) {
                    return refuse("activator not found");
                }
                copySa.setActivatingPlayer((Player) who);
            }
            ExternalController.resetAllTargets(copySa);
            SpellAbility x = src;
            SpellAbility y = copySa;
            while (x != null && y != null) {
                if (x.usesTargeting() && x.getTargets() != null) {
                    for (GameObject o : x.getTargets()) {
                        if (o instanceof SpellAbility t) {
                            final SpellAbility tc = itemCopies.get(t);
                            if (tc == null) {
                                return refuse("target on the stack not found below it");
                            }
                            y.getTargets().add(tc);
                            continue;
                        }
                        if (!(o instanceof Card) && !(o instanceof Player)) {
                            return refuse("target neither card, player nor stack item");
                        }
                        final Object m = copier.find(o);
                        if (!(m instanceof GameObject)) {
                            return refuse("target not found");
                        }
                        y.getTargets().add((GameObject) m);
                    }
                }
                if (!copyDivision(x, y, copier)) {
                    return refuse("divided, part of the division missing");
                }
                x = x.getSubAbility();
                y = y.getSubAbility();
            }
            if (x != null || y != null) {
                return refuse("chain differs");
            }
            copySa.setXManaCostPaid(src.getRootAbility().getXManaCostPaid());
            final SpellAbility placed;
            if (sa instanceof WrappedAbility) {
                copySa.setStackDescription(copySa.toString());
                placed = new WrappedAbility(copySa.getTrigger(), copySa, decider);
                TRIGGERS.incrementAndGet();
            } else {
                placed = copySa;
            }
            pairs.add(new SpellAbility[]{sa, placed});
            itemCopies.put(sa, placed);
            if (src != sa) {
                itemCopies.put(src, copySa);       // a trigger's own ability, as a later trigger may have seen it
            }
        }
        if (rebuild) {
            copy.getStack().clear();
            REBUILT.incrementAndGet();
        }
        // top first, each under the ones placed before it and with its live stack instance id, as the copier places its
        // items (GameSnapshot.copyStack): a reader that finds an item by its id (a counterspell's target, a re-aim)
        // finds it on a rebuilt stack too
        for (int k = pairs.size() - 1; k >= 0; k--) {
            copy.getStack().azPlace(pairs.get(k)[1], items.get(k).getId());
        }
        COPIED.incrementAndGet();
        return true;
    }

    /**
     * {@code x}'s division (the amount each target gets), on {@code y}, whose targets are {@code x}'s mapped onto the
     * copy; true when {@code x} divides nothing. False when a target of {@code x} has no amount: the live item is not
     * fully divided, so no copy of it resolves as the live one would.
     */
    private static boolean copyDivision(SpellAbility x, SpellAbility y, GameCopier copier) {
        if (!x.isDividedAsYouChoose() || !x.usesTargeting() || x.getTargets() == null) {
            return true;
        }
        for (GameObject o : x.getTargets()) {
            final Integer v = x.getDividedValue(o);
            final Object m = copier.find(o);
            if (v == null || !(m instanceof GameObject)) {
                return false;
            }
            y.addDividedAllocation((GameObject) m, v);
        }
        return true;
    }

    static final AtomicLong BY_COPIER = new AtomicLong();

    private static boolean counted() {
        BY_COPIER.incrementAndGet();
        return true;
    }

    /**
     * Does the copy's stack hold the live stack's items, bottom to top: each the same host's same kind of item, with the
     * same targets on every link and the same X? With {@code skipTop} the top item's targets are not compared: the caller
     * takes that item off, and a redirect resolving there targets a spell, which the copy cannot carry as a target.
     */
    private static boolean matches(Game live, GameCopier copier, Game copy, boolean skipTop) {
        if (live.getStack().size() != copy.getStack().size()) {
            return false;
        }
        final java.util.Iterator<SpellAbilityStackInstance> a = live.getStack().reverseIterator();
        final java.util.Iterator<SpellAbilityStackInstance> b = copy.getStack().reverseIterator();
        int left = live.getStack().size();
        while (a.hasNext() && b.hasNext()) {
            final boolean topSkipped = skipTop && --left == 0;
            final SpellAbility x0 = a.next().getSpellAbility();
            final SpellAbility y0 = b.next().getSpellAbility();
            if (x0 == null || y0 == null || x0.isTrigger() || y0.isTrigger() || x0.isSpell() != y0.isSpell()
                    || copier.find(x0.getHostCard()) != y0.getHostCard()
                    || copier.find(x0.getActivatingPlayer()) != y0.getActivatingPlayer()
                    || !java.util.Objects.equals(x0.getRootAbility().getXManaCostPaid(),
                    y0.getRootAbility().getXManaCostPaid())) {
                return false;
            }
            if (topSkipped) {
                continue;
            }
            SpellAbility x = x0;
            SpellAbility y = y0;
            while (x != null && y != null) {
                final List<Object> tx = new ArrayList<>();
                final List<Object> ty = new ArrayList<>();
                if (x.usesTargeting() && x.getTargets() != null) {
                    for (GameObject o : x.getTargets()) {
                        tx.add(o instanceof SpellAbility t ? itemOnCopy(live, copy, t) : copier.find(o));
                    }
                }
                if (y.usesTargeting() && y.getTargets() != null) {
                    for (GameObject o : y.getTargets()) {
                        ty.add(o);
                    }
                }
                if (!tx.equals(ty)) {
                    return false;
                }
                x = x.getSubAbility();
                y = y.getSubAbility();
            }
            if (x != null || y != null) {
                return false;
            }
        }
        return true;
    }

    /** The copy's stack item for live item {@code t} (a counterspell's or a redirect's target): the copy keeps each
     *  stack instance's id (GameSnapshot.copyStack). Null when either is not on its stack. */
    static SpellAbility itemOnCopy(Game live, Game copy, SpellAbility t) {
        final SpellAbilityStackInstance from = live.getStack().getInstanceMatchingSpellAbilityID(t);
        if (from == null) {
            return null;
        }
        for (SpellAbilityStackInstance to : copy.getStack()) {
            if (to.getId() == from.getId()) {
                return to.getSpellAbility();
            }
        }
        return null;
    }

    static synchronized String report() {
        return String.format("  STACK COPY: %,d stacks copied onto game copies (%,d of them replacing a copier's stack that"
                        + " differed; %,d triggers placed), %,d taken as the copier made them; refused %s%n", COPIED.get(),
                REBUILT.get(), TRIGGERS.get(), BY_COPIER.get(), REFUSED.isEmpty() ? "none" : REFUSED);
    }
}
