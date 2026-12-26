package forge.azbridge;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.cost.CostPart;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostTap;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

/**
 * *** WHAT A CREATURE'S CONTROLLER CAN DO RIGHT NOW TO SAVE IT, BY WHAT EACH SAVE BEATS. *** The static keywords
 * (hexproof, indestructible, protection) are their own card columns; this is the ACTIVATABLE kind: an ability on any
 * permanent of the creature's controller, payable from their untapped mana now, that saves it. Different saves beat
 * different threats, so they are kept apart:
 *
 * <ul>
 *   <li>TARGETED -- hexproof or shroud granted, protection granted, a FAST blink (exile and return at once: a new
 *       object the spell no longer targets), a slow blink;</li>
 *   <li>DESTROY -- regenerate, indestructible granted, a slow blink;</li>
 *   <li>DAMAGE -- regenerate, indestructible granted, protection granted (damage from that colour, mass damage too), a
 *       toughness pump, a slow blink;</li>
 *   <li>SHRINK -- a toughness pump, a slow blink (-X/-X kills through regeneration and indestructible);</li>
 *   <li>ALL -- a SLOW blink (exiled until the next end step: gone when a wrath resolves, back afterwards).</li>
 * </ul>
 *
 * Read from each ability's effect, never a card name. A protection grant counts for a colour it can name: any colour
 * when its controller chooses, else its fixed colour only when the threat (the removal, or for the card columns any
 * card the opponent shows) has it. Costs are mana and an untapped, able source's tap; anything else is not a save here.
 */
final class Saves {
    static final int TARGETED = 1, DESTROY = 2, DAMAGE = 4, SHRINK = 8, ALL = 16;
    static final String[] NAMES = {"save_targeted", "save_destroy", "save_damage", "save_shrink", "save_all"};

    /**
     * Per encode: each player's save abilities that are activatable and payable now, {host, ability, kind}; cleared by
     * {@link #reset}. Found once per player, not once per creature: every creature on the board asks, and the scan
     * reads every ability of every permanent.
     */
    private static final ThreadLocal<Map<Player, List<Object[]>>> SAVES = ThreadLocal.withInitial(IdentityHashMap::new);

    private Saves() {
    }

    /** A new state is being encoded: what was untapped before may not be now. */
    static void reset() {
        SAVES.get().clear();
    }

    /** The five card columns for {@code c} (a creature on the battlefield), 0/1 each, in {@link #NAMES} order. */
    static void fill(Card c, float[] f, int at) {
        final int m = mask(c, null);
        for (int i = 0; i < NAMES.length; i++) {
            f[at + i] = (m & (1 << i)) != 0 ? 1f : 0f;
        }
    }

    /**
     * Can {@code target}'s controller dodge {@code removal} (aimed at it) right now? Any targeted removal is beaten by a
     * TARGETED save that covers its colour; a destroy also by DESTROY, damage also by DAMAGE, a -X/-X also by SHRINK.
     */
    static boolean dodges(SpellAbility removal, Card target) {
        try {
            if (removal == null || target == null || !target.isCreature()
                    || !target.isInZone(ZoneType.Battlefield)) {
                return false;
            }
            final Player who = target.getController();
            if (who == null || who.equals(removal.getActivatingPlayer())) {
                return false;
            }
            final int m = mask(target, removal.getHostCard());
            if ((m & (TARGETED | ALL)) != 0) {
                return true;
            }
            for (SpellAbility x = removal; x != null; x = x.getSubAbility()) {
                final ApiType api = x.getApi();
                if (api == ApiType.Destroy && (m & DESTROY) != 0) {
                    return true;
                }
                if (api == ApiType.DealDamage && (m & DAMAGE) != 0) {
                    return true;
                }
                if (api == ApiType.Pump && (m & SHRINK) != 0) {
                    final String def = x.getParam("NumDef");
                    if (def != null && def.trim().startsWith("-")) {
                        return true;
                    }
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("Saves.dodges", ignored);
            // an ability that cannot be read saves nothing
        }
        return false;
    }

    /**
     * The saves for {@code c} now, as a bit mask; {@code threatSource}: the card whose colour a protection grant must
     * cover (null: any card the opponent shows).
     */
    private static int mask(Card c, Card threatSource) {
        final Player p = c.getController();
        if (p == null) {
            return 0;
        }
        int m = 0;
        for (Object[] s : availableNow(p)) {
            final Card host = (Card) s[0];
            final SpellAbility sa = (SpellAbility) s[1];
            final int k = (Integer) s[2];
            try {
                if ((m | k) == m) {
                    continue;                          // nothing this one could add
                }
                if (!aimsAt(sa, host, c, p)) {
                    continue;
                }
                int add = k;
                if ((k & PROTECTION) != 0) {
                    add &= ~PROTECTION;
                    if (protectionCovers(sa, p, threatSource)) {
                        add |= TARGETED | DAMAGE;
                    }
                }
                m |= add & (TARGETED | DESTROY | DAMAGE | SHRINK | ALL);
            } catch (RuntimeException ignored) {
                Failures.fail("Saves.mask", ignored);
                // an ability that cannot be read saves nothing
            }
        }
        return m;
    }

    /**
     * A battlefield card holding an ability {@link #available} would keep before its payability test --
     * activated, not mana, not sorcery-speed, not loyalty, of a save {@link #kind}. Filed per zone by ZoneCarriers (SAVES)
     * and re-tested when the card's abilities change; the mask is an OR, so the carriers' order does not matter.
     */
    static final boolean INDEX_AUDIT = AzFlags.on("savesaudit");
    static final java.util.concurrent.atomic.AtomicLong AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    static boolean carrier(Card c) {
        final forge.game.zone.Zone z = c.getZone();
        if (z == null || z.getZoneType() != ZoneType.Battlefield) {
            return false;
        }
        for (SpellAbility sa : c.getSpellAbilities()) {
            try {
                if (!sa.isActivatedAbility() || sa.isManaAbility() || sa.hasParam("SorcerySpeed") || sa.isPwAbility()) {
                    continue;
                }
                if (kind(sa) != 0) {
                    return true;
                }
            } catch (RuntimeException ignored) {
                Failures.fail("Saves.carrier", ignored);
                // an ability that cannot be read saves nothing
            }
        }
        return false;
    }

    /** {@code p}'s save abilities activatable and payable now: {host, ability, kind}. */
    static final java.util.concurrent.atomic.LongAdder KEPT_READS = new java.util.concurrent.atomic.LongAdder(),
            KEPT_BUILT = new java.util.concurrent.atomic.LongAdder(), KEPT_AUDITED = new java.util.concurrent.atomic.LongAdder();
    static final java.util.concurrent.atomic.AtomicLong KEPT_WRONG = new java.util.concurrent.atomic.AtomicLong();

    /**
     * the game's kept list for {@code p} (EncodeRows drops it when p's untapped sources or a save carrier of
     * p move), else this encode's memo (a combat overlay's board, or no kept state).
     */
    private static List<Object[]> availableNow(Player p) {
        final forge.game.Game g = p.getGame();
        if (!CombatOverlay.active() && g != null && g.azEncodeRows instanceof EncodeRows.State st
                && st.sources != null) {
            KEPT_READS.increment();
            final List<Object[]> kept = st.saves.computeIfAbsent(p.getId(), x -> {
                KEPT_BUILT.increment();
                WalkCensus.table("kept: a player's saves list rebuilt (its sources or a save carrier moved)", 1);
                return available(p);
            });
            if (EncodeRows.AUDIT) {
                KEPT_AUDITED.increment();
                final List<Object[]> fresh = availableFrom(p, CombatOverlay.cardsIn(p, ZoneType.Battlefield));
                if (!sameSaves(kept, fresh) && KEPT_WRONG.incrementAndGet() <= 10) {
                    System.out.println("[savesaudit] kept list " + kept.size() + " fresh " + fresh.size() + " for " + p
                            + " | " + SelfPlay.GAME_LABEL.get());
                }
            }
            return kept;
        }
        return SAVES.get().computeIfAbsent(p, Saves::available);
    }

    static String keptReport() {
        return String.format(" | SAVES LISTS: %,d reads, %,d built%s", KEPT_READS.sum(), KEPT_BUILT.sum(),
                EncodeRows.AUDIT ? String.format(", audit %,d compared, %,d WRONG (MUST be 0)", KEPT_AUDITED.sum(),
                        KEPT_WRONG.get()) : "");
    }

    private static List<Object[]> available(Player p) {
        final List<Card> hosts = new ArrayList<>();
        for (Card c : forge.game.Game.azCarriersIn(p.getZone(ZoneType.Battlefield), ZoneCarriers.SAVES)) {
            if (!c.isPhasedOut() && !CombatOverlay.offBattlefield(c)) {
                hosts.add(c);
            }
        }
        final List<Object[]> out = availableFrom(p, hosts);
        if (INDEX_AUDIT) {
            AUDITED.incrementAndGet();
            final List<Object[]> stock = availableFrom(p, CombatOverlay.cardsIn(p, ZoneType.Battlefield));
            if (!sameSaves(out, stock) && MISMATCH.incrementAndGet() <= 10) {
                System.out.println("[savesaudit] MISMATCH " + p + " indexed " + out.size() + " stock " + stock.size());
                System.out.flush();
            }
        }
        return out;
    }

    private static boolean sameSaves(List<Object[]> a, List<Object[]> b) {
        final java.util.List<Long> x = new ArrayList<>(), y = new ArrayList<>();
        for (Object[] s : a) {
            x.add((long) ((Card) s[0]).getId() * 64 + (Integer) s[2]);
        }
        for (Object[] s : b) {
            y.add((long) ((Card) s[0]).getId() * 64 + (Integer) s[2]);
        }
        java.util.Collections.sort(x);
        java.util.Collections.sort(y);
        return x.equals(y);
    }

    private static List<Object[]> availableFrom(Player p, List<Card> hostsIn) {
        final List<Object[]> out = new ArrayList<>();
        int[] src = null;
        for (Card host : hostsIn) {
            for (SpellAbility sa : host.getSpellAbilities()) {
                try {
                    if (!sa.isActivatedAbility() || sa.isManaAbility() || sa.hasParam("SorcerySpeed")
                            || sa.isPwAbility()) {
                        continue;
                    }
                    final int k = kind(sa);
                    if (k == 0) {
                        continue;
                    }
                    if (src == null) {
                        final int[] kept = UntappedSources.kept(p);   // maintained; else the walk
                        src = kept != null ? kept : RaceFeatures.untappedSources(p);
                    }
                    if (payable(sa, host, src)) {
                        out.add(new Object[]{host, sa, k});
                    }
                } catch (RuntimeException ignored) {
                    Failures.fail("Saves.availableFrom", ignored);
                    // an ability that cannot be read saves nothing
                }
            }
        }
        return out;
    }

    /** A protection grant, resolved against the threat's colour in {@link #mask}. */
    private static final int PROTECTION = 32;

    /** What {@code sa} saves from, read from its effect; 0 when it is no save. */
    static int kind(SpellAbility sa) {
        final ApiType api = sa.getApi();
        if (api == ApiType.Regenerate) {
            return DESTROY | DAMAGE;
        }
        if (api == ApiType.ChangeZone && String.valueOf(sa.getParam("Origin")).contains("Battlefield")
                && "Exile".equals(sa.getParam("Destination"))) {
            final SpellAbility sub = sa.getSubAbility();
            if (sub != null && sub.getApi() == ApiType.DelayedTrigger) {
                return TARGETED | DESTROY | DAMAGE | SHRINK | ALL;          // slow blink: gone until the end step
            }
            if (sub != null && sub.getApi() == ApiType.ChangeZone
                    && "Battlefield".equals(sub.getParam("Destination"))) {
                return TARGETED;                                            // fast blink: a new object, at once
            }
            return 0;
        }
        if (api == ApiType.Pump) {
            int k = 0;
            final String kw = String.valueOf(sa.getParam("KW")).toLowerCase(Locale.ROOT);
            if (kw.contains("hexproof") || kw.contains("shroud")) {
                k |= TARGETED;
            }
            if (kw.contains("indestructible")) {
                k |= DESTROY | DAMAGE;
            }
            if (kw.contains("protection")) {
                k |= PROTECTION;
            }
            final String def = sa.getParam("NumDef");
            if (def != null) {
                try {
                    if (Integer.parseInt(def.trim().replace("+", "")) > 0) {
                        k |= SHRINK | DAMAGE;
                    }
                } catch (NumberFormatException ignored) {
                    Failures.fail("Saves.kind", ignored);
                    // a variable toughness: not counted
                }
            }
            return k;
        }
        return 0;
    }

    /**
     * Does {@code sa} (on {@code host}) act on {@code c}: itself, or a target its restrictions allow?
     *
     * <p>*** READ-ONLY. *** This runs at every state encode on every permanent's abilities, the opponent's included.
     * Forge's own targeting check needs an activating player, and setting one on an ability that has none changes
     * what Forge and the option builder later treat as playable: the encoder changed the game. So only the
     * ability's ValidTgts are matched against {@code c}, with {@code p} as the would-be activator.
     */
    private static boolean aimsAt(SpellAbility sa, Card host, Card c, Player p) {
        if (!sa.usesTargeting()) {
            final String d = sa.getParam("Defined");
            return (d == null || "Self".equals(d)) && host.equals(c);
        }
        final forge.game.spellability.TargetRestrictions tr = sa.getTargetRestrictions();
        return tr != null && tr.getValidTgts() != null && c.isValid(tr.getValidTgts(), p, host, sa);
    }

    /** Mana within its controller's untapped sources (total and each pip); a tap only of an untapped, able host. */
    private static boolean payable(SpellAbility sa, Card host, int[] src) {
        if (sa.getPayCosts() == null) {
            return true;
        }
        for (CostPart part : sa.getPayCosts().getCostParts()) {
            if (part instanceof CostTap) {
                if (CombatOverlay.isTapped(host) || (host.isCreature() && host.hasSickness())) {
                    return false;
                }
            } else if (!(part instanceof CostPartMana)) {
                return false;                                   // a sacrifice, a discard, life: not a save here
            }
        }
        final int[] need = host.getController() == null ? null : CombatTricks.dueCost(sa, host.getController());
        if (need == null) {
            return false;                                      // X, hybrid, Phyrexian: not counted
        }
        int total = 0;
        for (int i = 0; i < 6; i++) {
            total += need[i];
            if (i > 0 && need[i] > src[i]) {
                return false;
            }
        }
        return total <= src[0];
    }

    /**
     * Does a protection grant cover the threat? Any colour when its controller chooses it; else its fixed colour must be
     * the threat's (a removal's colour), or for the card columns a colour of any card the opponent shows.
     */
    private static boolean protectionCovers(SpellAbility sa, Player p, Card threatSource) {
        final String kw = String.valueOf(sa.getParam("KW"));
        if (kw.contains("ChosenColor") || kw.contains("chosen") || sa.getSubAbility() != null
                && sa.getSubAbility().getApi() == ApiType.ChooseColor || sa.getApi() == ApiType.ChooseColor) {
            return true;
        }
        final List<String> colours = new ArrayList<>();
        for (String col : new String[]{"white", "blue", "black", "red", "green"}) {
            if (kw.toLowerCase(Locale.ROOT).contains("from " + col)) {
                colours.add(col);
            }
        }
        if (colours.isEmpty()) {
            return false;
        }
        if (threatSource != null) {
            return covers(colours, threatSource);
        }
        for (Player o : p.getOpponents()) {
            for (ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile}) {
                for (Card x : o.getCardsIn(z)) {
                    if (covers(colours, x)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    private static boolean covers(List<String> colours, Card x) {
        final forge.card.ColorSet cs = x.getColor();
        for (String col : colours) {
            if ((col.equals("white") && cs.hasWhite()) || (col.equals("blue") && cs.hasBlue())
                    || (col.equals("black") && cs.hasBlack()) || (col.equals("red") && cs.hasRed())
                    || (col.equals("green") && cs.hasGreen())) {
                return true;
            }
        }
        return false;
    }
}
