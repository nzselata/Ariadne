package forge.azbridge;

import forge.ai.AiCostDecision;
import forge.ai.ComputerUtilAbility;
import forge.ai.ComputerUtilCost;
import forge.ai.ComputerUtilMana;
import forge.ai.PlayerControllerAi;
import forge.card.ColorSet;
import forge.card.mana.ManaCost;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostPayment;
import forge.game.mana.ManaConversionMatrix;
import forge.game.player.DelayedReveal;
import forge.game.player.Player;
import forge.game.player.PlayerController;
import forge.game.player.PlayerActionConfirmMode;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.OptionalCostValue;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;
import forge.LobbyPlayer;
import forge.game.Game;
import forge.game.zone.ZoneType;
import forge.game.zone.MagicStack;
import forge.util.collect.FCollectionView;

import org.apache.commons.lang3.tuple.ImmutablePair;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * The legal moves of a player: the enumeration (Forge's getSpellAbilities and filter, followed card for card, over the
 * player's maintained candidate hosts), the maintained legal set ({@link LegalSet}, each card's candidates kept by deltas)
 * and castability (the maintained pay side, {@link #canPayCostSafely}). Static: its state lives on the game
 * ({@code Game.azLegalSet}, the cards' candidate lists), so live play, lookahead copies and the loop finder share it.
 * ExternalController asks it for the legal list at each priority decision ({@code enumerateLegal}).
 */
public final class LegalMoves {
    private LegalMoves() {
    }

    /** -Daz.legalaudit: the audit block in enumerateLegalFor; read once, because that path runs at every decision. */
    private static final boolean LEGAL_AUDIT = AzFlags.on("legalaudit");
    /** -Daz.legalaudit counters; see the audit block in enumerateLegalFor. */
    private static final java.util.concurrent.atomic.AtomicLong AUDIT_CHECKED =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong AUDIT_MISMATCHES =
            new java.util.concurrent.atomic.AtomicLong();

    /** Unordered legal-spell set for {@code player} on {@code game} (shared by live + search). */
    /**
     * Set by the loop finder only: the enumeration reads each library's top card through {@code Zone.azTopCard}, which
     * builds that one slot of a copy's lazy library, instead of Forge's getAvailableCards, which builds the whole library
     * to read its first card. Off everywhere else, so the pilot's copies build their slots exactly as before.
     */
    static final ThreadLocal<Boolean> TOP_ONLY = ThreadLocal.withInitial(() -> Boolean.FALSE);

    /*
     * A library's top card is read as the top card (Zone.azTopCard), never by handing out the whole library to take its
     * first element -- which, in a copy, also builds every lazy slot. The enumeration lists below are Forge's, card for
     * card and in its order.
     */

    /** ComputerUtilAbility.getAvailableLandsToPlay, card for card and in its order, the library top read as the top. */
    private static CardCollection azAvailableLandsToPlay(Game game, Player player) {
        if (!game.getStack().isEmpty() || !game.getPhaseHandler().getPhase().isMain()) {
            return null;
        }
        final CardCollection landList = forge.game.card.CardLists.filter(player.getCardsIn(ZoneType.Hand), c -> {
            if (!c.hasPlayableLandFace()) {
                return false;
            }
            return player.canPlayLand(c, false, c.getFirstSpellAbility());
        });
        final CardCollection landsNotInHand = new CardCollection(player.getCardsIn(ZoneType.Graveyard));
        landsNotInHand.addAll(game.getCardsIn(ZoneType.Exile));
        final Card top = player.getZone(ZoneType.Library).azTopCard();
        if (top != null) {
            landsNotInHand.add(top);
        }
        for (final Card crd : landsNotInHand) {
            if (!(crd.hasPlayableLandFace() || (crd.isFaceDown()
                    && crd.getState(forge.card.CardStateName.Original).getType().isLand()))) {
                continue;
            }
            if (!crd.mayPlay(player).isEmpty()) {
                landList.add(crd);
            }
        }
        return landList;
    }

    /** ComputerUtilAbility.getAvailableCards, card for card and in its order, with the library tops read lazily. */
    private static CardCollection azAvailableCardsTopOnly(Game game, Player player) {
        final CardCollection all = new CardCollection(player.getCardsIn(ZoneType.Hand));
        all.addAll(player.getCardsIn(ZoneType.Graveyard));
        for (Player p : game.getPlayers()) {
            final Card top = p.getZone(ZoneType.Library).azTopCard();
            if (top != null) {
                all.add(top);
            }
        }
        all.addAll(game.getCardsIn(ZoneType.Command));
        all.addAll(game.getCardsIn(ZoneType.Exile));
        all.addAll(game.getCardsIn(ZoneType.Battlefield));
        return all;
    }

    static List<SpellAbility> enumerateLegalFor(Game game, Player player) {
        final int azWs = forge.azbridge.WalkCensus.enter(forge.azbridge.WalkCensus.ENUM);   // -Daz.walkcensus: the scope its visits are charged to
        try {
            return enumerateLegalUncached(game, player);
        } finally {
            forge.azbridge.WalkCensus.exit(azWs);
        }
    }

    /**
     * *** AN OPTIONAL COST IS A CANDIDATE, NOT A QUESTION ASKED WHILE LISTING. *** Forge's
     * ComputerUtilAbility.getOriginalAndAltCostAbilities -- which this follows step for step for the additional and the
     * alternative costs -- settles each spell's optional costs (kicker, buyback, entwine...) by asking the controller,
     * and lists only the version it answered. Asked of our seat, that put a net decision into every priority window
     * for every kicker card in hand, cast or not, and fixed kicked-or-not before the spell itself was chosen. Here the
     * spell is listed as is AND paid with each combination of its optional costs, so the policy chooses kicked or not
     * when it chooses the spell, and listing asks nobody.
     */
    private static List<SpellAbility> azCostVariants(List<SpellAbility> originList, Player activator) {
        final List<SpellAbility> withAdd = new ArrayList<>();
        for (SpellAbility sa : originList) {
            sa.setActivatingPlayer(activator);
            withAdd.addAll(forge.game.GameActionUtil.getAdditionalCostSpell(sa));
        }
        final List<SpellAbility> all = new ArrayList<>();
        for (SpellAbility sa : withAdd) {
            final List<SpellAbility> alts = forge.game.GameActionUtil.getAlternativeCosts(sa, activator, false);
            final List<SpellAbility> first = new ArrayList<>(), rest = new ArrayList<>();
            for (SpellAbility alt : alts) {
                if (sa.getPayCosts().isOnlyManaCost() && alt.getPayCosts().isOnlyManaCost()
                        && sa.getPayCosts().getTotalMana().compareTo(alt.getPayCosts().getTotalMana()) == 1) {
                    first.add(alt);
                } else {
                    rest.add(alt);
                }
            }
            all.addAll(first);
            all.add(sa);
            all.addAll(rest);
        }
        final List<SpellAbility> out = new ArrayList<>();
        for (SpellAbility sa : all) {
            sa.setActivatingPlayer(activator);
            out.add(sa);
            final List<OptionalCostValue> opts = forge.game.GameActionUtil.getOptionalCostValues(sa);
            final int n = Math.min(opts.size(), 3);              // at most 7 paid versions of one spell
            for (int mask = 1; mask < (1 << n); mask++) {
                final List<OptionalCostValue> pick = new ArrayList<>();
                for (int i = 0; i < n; i++) {
                    if ((mask & (1 << i)) != 0) {
                        pick.add(opts.get(i));
                    }
                }
                final SpellAbility paid = forge.game.GameActionUtil.addOptionalCosts(sa, pick);
                paid.setActivatingPlayer(activator);
                out.add(paid);
            }
        }
        return out;
    }

    private static List<SpellAbility> enumerateLegalUncached(Game game, Player player) {
        List<SpellAbility> legal = new ArrayList<>();
        Set<String> seen = new HashSet<>();

        // *** THE MEMO SCOPE BRACKETS THE WHOLE ENUMERATION, AND THAT PLACEMENT IS THE POINT. ***
        //
        // Every candidate runs ComputerUtilCost.canPayCost, which rebuilds the PLAYER's whole
        // mana-source picture -- a top JFR hotspot, dwarfing the part that
        // actually depends on the cost. The board cannot change while we are only TESTING
        // legality, so the picture is computed once and shared. Real payment stays uncached.
        //
        // Same window, same guarantee for EnumScope: it memoises the static-ability lookups
        // that StaticAbilityAlternativeCost/CastWithFlash otherwise redo per candidate.
        //
        // *** IT USED TO OPEN AFTER getSpellAbilities, WHICH MADE IT DEAD CODE. ***
        // getAllPossibleAbilities calls GameActionUtil.getAlternativeCosts on EVERY spell ability
        // of EVERY available card, and that is where alternativeCosts' per-call
        // game.getCardsIn(STATIC_ABILITIES_SOURCE_ZONES) allocation lives -- so the expensive
        // callers all ran ABOVE the scope, found a null Scope, and took the uncached path. The
        // symptom was silent and precise: a self-play run with the memo on printed
        // "[enumscope/rollup] hits=0 misses=0" while JFR put real play time in
        // EnumScope.staticSources' uncached branch. A memo that is never consulted reports no
        // misses, so its counters look like a cache that was simply never needed.
        //
        // Nothing between here and the return mutates the board: enumeration is a pure query, and
        // the only writes are setActivatingPlayer on the candidate abilities themselves.
        forge.ai.ComputerUtilMana.beginEnumerationScope();
        EnumScope.open(game);
        try {
        final boolean azHosts = !TOP_ONLY.get() && !azAltCostEnvironment(game);
        FCollectionView<Card> cards = azHosts ? azHostCards(game, player) : azAvailableCardsTopOnly(game, player);
        if (!azHosts) {
            // A library card (Forge offers the top of each library) can be played only with a permission
            // to play it; without one, building its abilities (and a bestow or morph card's hypothetical copy) is wasted
            final CardCollection azKeep = new CardCollection();
            for (final Card c : cards) {
                if (!c.isInZone(ZoneType.Library) || !c.mayPlay(player).isEmpty()) {
                    azKeep.add(c);
                }
            }
            cards = azKeep;
        }
        CardCollectionView view = CardCollection.getView(cards);
        List<SpellAbility> abilities = azHosts ? azLegalCandidates(game, player) : azSpellAbilities(game, view, player);
        abilities = player.getController() instanceof ExternalController ec && !ec.useForgeAiDelegate()
                ? azCostVariants(abilities, player)
                : ComputerUtilAbility.getOriginalAndAltCostAbilities(abilities, player);
        boolean audit = LEGAL_AUDIT;
        // the untap-a-land abilities this player can use now (UntapRamp), and whether the planner may pay what Forge's
        // check refuses (UntapRamp.planLegal): read once for the whole enumeration
        final List<SpellAbility> azUntappers = UntapRamp.untappers(player);
        final List<ManaPlans.Source> azPayable = ExternalController.livePlayer(player)
                ? ManaPlans.payableSourcesAtRest(player) : List.of();
        final boolean azPlanLegal = ExternalController.livePlayer(player) && UntapRamp.misjudgedSources(azPayable);
        List<ManaPlans.Source> azSacPayable = ExternalController.livePlayer(player) ? azPayable : null;
        for (int i = 0; i < AZ_IDHASH_PROBE; i++) {
            System.identityHashCode(new Object());   // -Daz.trace=idhashprobe: shifts every later identity hash, nothing else
        }
        final PayCtx azX = new PayCtx(azUntappers, azPayable, azPlanLegal, azSacPayable, audit);
        // a registered item's castability is READ from the maintained value; only marked items run the chain
        final LegalSide azPaySide = azHosts ? azLegalSide(game, player) : null;
        final java.util.Map<SpellAbility, Boolean> azPayNow = azPaySide == null ? null : azPayRead(game, player, azPaySide, azX);
        WalkCensus.table("enumeration: candidates visited by the per-decision loop", abilities.size());
        for (SpellAbility sa : abilities) {
            if (sa.isLandAbility() || sa.isManaAbility()) {
                continue;
            }
            final boolean castable;
            if (azPayNow != null && azPaySide.payItems.contains(sa)) {
                castable = azPayCastable(azPaySide, azPayNow, sa);
                if (AZ_DPAY_AUDIT) {
                    AZ_DPAY_AUDITED.incrementAndGet();
                    final boolean chain = azCastableChain(game, player, sa, azX);
                    if (chain != castable && AZ_DPAY_WRONG.incrementAndGet() <= 20) {
                        System.out.println("[dpayaudit] maintained " + castable + ", chain " + chain + " for " + sa + " on "
                                + sa.getHostCard() + " turn " + game.getPhaseHandler().getTurn() + " "
                                + game.getPhaseHandler().getPhase() + " | " + azPayClasses(azPaySide, sa) + azPayWhy(azPaySide, sa, player)
                                + " | " + SelfPlay.GAME_LABEL.get() + " | due " + ManaPlans.manaDue(sa, player) + ", planner "
                                + ManaPlans.hasPlan(sa, player) + ", table " + ManaTable.hasPlan(sa, player) + ", Forge "
                                + forge.ai.ComputerUtilMana.canPayManaCost(sa.getPayCosts(), sa, player, 0, false));
                    }
                }
            } else {
                AZ_DPAY_UNREGISTERED.incrementAndGet();
                castable = azCastableChain(game, player, sa, azX);
            }
            if (castable) {
                addUniqueSpell(legal, seen, sa);
            }
        }

        // Land play is enumeration too -- getAllPossibleAbilities again, same alternativeCosts
        // scan -- so it belongs inside the same scope rather than after it.
        // the loop finder plays no lands (TOP_ONLY's caller), and listing them builds every library to read its top
        CardCollection lands = TOP_ONLY.get() ? null : azAvailableLandsToPlay(game, player);
        if (lands != null) {
            for (Card land : lands) {
                for (SpellAbility sa : land.getAllPossibleAbilities(player, true)) {
                    if (sa != null && sa.isLandAbility() && sa.canPlay()) {
                        addUniqueSpell(legal, seen, sa);
                    }
                }
            }
        }

        } finally {
            // Never leave the scope open: past this point the caller may apply a move, and a stale
            // mana picture would then be answering about a board that has changed.
            forge.ai.ComputerUtilMana.endEnumerationScope();
            EnumScope.close();
        }
        if (legal.size() > 1) {
            // The legal moves in a canonical order (host card id, then the ability's id: a cost variant
            // keeps the order it was built in), so no structure that lists candidates has to keep the zones' walk order
            legal.sort((a, b) -> {
                final int ha = a.getHostCard() == null ? -1 : a.getHostCard().getId();
                final int hb = b.getHostCard() == null ? -1 : b.getHostCard().getId();
                return ha != hb ? Integer.compare(ha, hb) : Integer.compare(a.getId(), b.getId());
            });
        }
        return legal;
    }

    /**
     * -Daz.abilitycacheaudit: every ability list the decision build serves from a card (azSpellAbilities) is
     * rebuilt fresh and compared position by position: STALE is a different ability, ORPHAN is an equal-looking ability
     * that is a different OBJECT -- the risk that matters, since some abilities carry per-instance state (activation
     * limits). Same cards, same order, same objects: the enumerated options' move ids are POSITIONAL.
     */
    static final boolean AZ_ABILITY_AUDIT = AzFlags.on("abilitycacheaudit");
    /**
     * card -> {activator, key, unmodifiable list, audit note}. WEAK and by IDENTITY (MapMaker's weak
     * keys compare with ==). A WeakHashMap compares with equals(), and Card.equals is by card ID --
     * which restarts in every game, so the same card id in concurrent games shared one entry and
     * evicted each other, and a different Card object with the same
     * ID could inherit an entry it never computed.
     */
    // One SLOT PER ACTIVATOR: every card is enumerated for BOTH seats (getAvailableCards includes
    // the opponent's permanents), so a single slot per card had the two seats evicting each other --
    // almost every miss was "other activator", not a real zone change. The value is Object[][]
    // indexed by slot; see azAbilSlot.
    // *** THE ENTRIES LIVE ON THE CARD (Card.azAbil), NEVER IN A GLOBAL MAP. *** An entry holds its activator and the
    // card's own abilities, both of which reach the card: a weak-keyed map's key was therefore never weakly reachable,
    // and every card of every game and lookahead copy stayed on the heap until the JVM ran out of memory. On the card,
    // an entry dies with its game; a card belongs to one game, played on one thread.
    static final java.util.concurrent.atomic.AtomicLong AZ_ABIL_HITS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong AZ_ABIL_MISSES = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong AZ_ABIL_BYPASS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong AZ_ABIL_AUDITED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong AZ_ABIL_STALE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong AZ_ABIL_ORPHAN = new java.util.concurrent.atomic.AtomicLong();

    /*
     * Per player, the cards legal-move enumeration must visit -- those in a zone the player can act from (its
     * hand and graveyard, a library's top card it may play, command, exile, any battlefield) whose candidate list holds an
     * ability that is neither a mana nor a land ability, or whose list reads beyond the card (built fresh each decision).
     * MAINTAINED: built once per game, then a card is re-tested only when a delta of a kind its list or its availability
     * reads names it (Deltas.HOSTS), and the library tops when a library changes. A decision reads the set, never the
     * zones; the moves are sorted canonically (enumerateLegalUncached), so the set's order is free.
     */
    static final java.util.concurrent.atomic.AtomicLong AZ_HOST_BUILDS = new java.util.concurrent.atomic.AtomicLong(),
            AZ_HOST_RETESTS = new java.util.concurrent.atomic.AtomicLong(), AZ_HOST_READS = new java.util.concurrent.atomic.AtomicLong();

    private static final class EnumHosts {
        final java.util.HashMap<Integer, java.util.LinkedHashMap<Integer, Card>> byPlayer = new java.util.HashMap<>();
        final java.util.HashMap<Integer, Integer> tops = new java.util.HashMap<>();
        /** Per player, the hosts whose lists read beyond the card (built fresh at each decision). */
        final java.util.HashMap<Integer, java.util.LinkedHashMap<Integer, Card>> fresh = new java.util.HashMap<>();
    }

    /** Whether {@code c} is a candidate host for {@code p} now (see EnumHosts). */
    private static boolean azIsHost(Game game, Card c, Player p) {
        final forge.game.zone.Zone z = c.getZone();
        if (z == null || !z.contains(c)) {
            return false;
        }
        final ZoneType zt = z.getZoneType();
        if (zt == ZoneType.Hand || zt == ZoneType.Graveyard) {
            if (z.getPlayer() != p) {
                return false;
            }
        } else if (zt == ZoneType.Library) {
            if (z.azTopCard() != c || c.mayPlay(p).isEmpty()) {
                return false;
            }
        } else if (!(zt == ZoneType.Command || zt == ZoneType.Exile || zt == ZoneType.Battlefield)) {
            return false;
        }
        if (zt == ZoneType.Battlefield && c.isPhasedOut()) {
            return false;
        }
        if (azReadsBeyondItself(c, p)) {
            return true;   // built fresh at every decision: always visited
        }
        for (final SpellAbility sa : c.azAbilityCandidates(p, null)) {
            if (!sa.isLandAbility() && !sa.isManaAbility()) {
                return true;
            }
        }
        return false;
    }

    private static void azHostRetest(Game game, EnumHosts h, int id) {
        AZ_HOST_RETESTS.incrementAndGet();
        final Card c = game.azFindBuilt(id);
        for (final Player p : game.getPlayers()) {
            final java.util.LinkedHashMap<Integer, Card> m = h.byPlayer.get(p.getId());
            m.remove(id);
            final boolean host = c != null && azIsHost(game, c, p);
            if (host) {
                m.put(id, c);
            }
            azHostList(game, h, c, id, p, host);
        }
    }

    /** The player's maintained candidate hosts (built at the game's first question, then kept by deltas). */
    private static CardCollection azHostCards(Game game, Player player) {
        AZ_HOST_READS.incrementAndGet();
        azDrainEnumLists(game);   // a cleared list drops its items before its card is re-tested and registers again
        final Deltas.Sink sink = Deltas.sink(game, Deltas.HOSTS);
        EnumHosts h = game.azEnumHosts instanceof EnumHosts eh ? eh : null;
        if (h == null) {
            // the game's (or a copy's) first question: the available zones read once per player
            h = new EnumHosts();
            AZ_HOST_BUILDS.incrementAndGet();
            sink.drainCards((id, k) -> { });
            sink.drainGame();
            for (final Player p : game.getPlayers()) {
                final java.util.LinkedHashMap<Integer, Card> m = new java.util.LinkedHashMap<>();
                h.byPlayer.put(p.getId(), m);
                for (final Card c : azAvailableCardsTopOnly(game, p)) {
                    if (azIsHost(game, c, p)) {
                        m.put(c.getId(), c);
                        azHostList(game, h, c, c.getId(), p, true);
                    }
                }
            }
            for (final Player q : game.getPlayers()) {
                h.tops.put(q.getId(), q.getZone(ZoneType.Library).azTopId());
            }
            game.azEnumHosts = h;
        } else {
            final EnumHosts hh = h;
            sink.drainCards((id, k) -> azHostRetest(game, hh, id));
            if ((sink.drainGame() & Deltas.LIBRARY_TOP) != 0L) {
                for (final Player q : game.getPlayers()) {
                    final Integer now = q.getZone(ZoneType.Library).azTopId();
                    final Integer was = h.tops.put(q.getId(), now);
                    if (!java.util.Objects.equals(now, was)) {
                        if (was != null) {
                            azHostRetest(game, h, was);
                        }
                        if (now != null) {
                            azHostRetest(game, h, now);
                        }
                    }
                }
            }
        }
        final CardCollection out = new CardCollection();
        for (final Card c : h.byPlayer.get(player.getId()).values()) {
            out.add(c);
        }
        if (AZ_HOST_AUDIT) {
            // every host the walk would visit with a candidate is in the set, and nothing more
            final java.util.Set<Integer> walk = new java.util.HashSet<>();
            for (final Card c : azAvailableCardsTopOnly(game, player)) {
                if (azIsHost(game, c, player)) {
                    walk.add(c.getId());
                }
            }
            final java.util.Set<Integer> kept = new java.util.HashSet<>(h.byPlayer.get(player.getId()).keySet());
            if (!walk.equals(kept) && AZ_HOST_WRONG.incrementAndGet() <= 20) {
                final java.util.Set<Integer> miss = new java.util.HashSet<>(walk);
                miss.removeAll(kept);
                kept.removeAll(walk);
                System.out.println("[dhostsaudit] hosts differ for " + player + ": missing " + miss + ", extra " + kept);
            }
        }
        return out;
    }

    /**
     * a host's list joins the legal set as items when its card is (re)tested as a host -- never at a decision --
     * and leaves when the card stops being one. A list that reads beyond its card is built fresh at each decision instead
     * (the fresh hosts, counted).
     */
    @SuppressWarnings("unchecked")
    private static void azHostList(Game game, EnumHosts h, Card c, int id, Player p, boolean host) {
        final java.util.LinkedHashMap<Integer, Card> fr = h.fresh.computeIfAbsent(p.getId(), k -> new java.util.LinkedHashMap<>());
        fr.remove(id);
        Object[][] slots = c == null ? null : c.azAbil;
        int si = -1;
        if (slots != null) {
            for (int i = 0; i < slots.length; i++) {
                if (slots[i] != null && slots[i][0] == p) {
                    si = i;
                }
            }
        }
        // *** THE CARD'S ITEMS ARE FOUND BY ITS ID, NOT ON THE OBJECT. *** A zone change makes a new object whose own
        // slots are empty: items registered on the old one would stay live, hosted by an object whose last zone is not
        // the card's (a cast from it removes the card from the wrong zone and leaves it in two). Any item of this id
        // not on the current object's own list is dropped, and the current list re-registers.
        final java.util.Set<SpellAbility> had = azLegalSide(game, p).ofCard.get(id);
        if (had != null && !had.isEmpty()) {
            @SuppressWarnings("unchecked")
            final List<SpellAbility> cur = si >= 0 ? (List<SpellAbility>) slots[si][2] : null;
            boolean stale = cur == null;
            for (final SpellAbility sa : had) {
                if (stale) {
                    break;
                }
                boolean on = false;
                for (final SpellAbility x : cur) {
                    on |= x == sa;
                }
                stale = !on;
            }
            if (stale) {
                AZ_LEGAL_STALE_DROPPED.incrementAndGet();
                azLegalDrop(game, p, new ArrayList<>(had));
                if (si >= 0) {
                    slots[si] = null;
                    si = -1;
                }
            }
        }
        if (c == null) {
            return;
        }
        if (!host || azBeyondHeld(c, p)) {
            if (si >= 0) {
                azLegalDrop(game, p, (List<SpellAbility>) slots[si][2]);
                slots[si] = null;
            }
            if (host) {
                fr.put(id, c);
            }
            return;
        }
        if (si >= 0) {
            return;   // its list is registered; its items are marked by their own deltas
        }
        final com.google.common.collect.Multimap<SpellAbility, SpellAbility> alt = com.google.common.collect.ArrayListMultimap.create();
        final List<SpellAbility> cand = c.azAbilityCandidates(p, alt);
        if (!alt.isEmpty()) {
            fr.put(id, c);   // alternative-cost copies are new objects at every build: built fresh at each decision
            return;
        }
        if (slots == null) {
            slots = new Object[2][];
            c.azAbil = slots;
        }
        si = azAbilSlot(slots, p);
        if (slots[si] != null) {
            azLegalDrop(game, (Player) slots[si][0], (List<SpellAbility>) slots[si][2]);
        }
        slots[si] = new Object[]{p, 0L, java.util.List.copyOf(cand), com.google.common.collect.ImmutableListMultimap.of(), null, null};
        azLegalAdd(game, p, c, (List<SpellAbility>) slots[si][2]);
    }

    /**
     * the decision's candidates READ from the maintained sets -- the live items (instant-speed and, while the
     * window is open or a cast-with-flash static exists, the sorcery-speed ones) and the fresh hosts' lists through Forge's
     * filter -- never a pass over the stored lists.
     */
    private static List<SpellAbility> azLegalCandidates(Game game, Player activator) {
        final EnumHosts h = (EnumHosts) game.azEnumHosts;
        azLegalDrain(game);
        final LegalSide side = azLegalSide(game, activator);
        final List<SpellAbility> out = new ArrayList<>(side.m.read().keySet());
        final boolean open = activator.canCastSorcery();
        final boolean flashStatics = azFlashActive(game);
        if (open && !side.closedComputed.isEmpty()) {
            for (final SpellAbility sa : new ArrayList<>(side.closedComputed)) {
                azLegalMark(side, sa, "computed while the window was closed");
            }
            side.closedComputed.clear();
        }
        if (open) {
            out.addAll(side.rest.read().keySet());
        } else if (flashStatics) {
            // a cast-with-flash static lets SPELLS be cast at instant speed; a sorcery-speed ability stays closed
            for (final SpellAbility sa : side.rest.read().keySet()) {
                if (sa.isSpell()) {
                    out.add(sa);
                }
            }
        }
        WalkCensus.table("enumeration: live legal items read", out.size());
        if (AZ_DLEGAL_AUDIT) {
            for (final SpellAbility sa : out) {
                final Card host = sa.getHostCard();
                if (host != null && game.azFindBuilt(host.getId()) != host && AZ_LEGAL_STALE_LIVE.incrementAndGet() <= 20) {
                    System.out.println("[dlegalaudit] STALE HOST " + sa + " on " + host + " (last zone " + host.getZone()
                            + "), the card's object now " + game.azFindBuilt(host.getId()));
                }
            }
            // every registered item against Forge's answer now; the reference is the one the stored-list filter used
            final java.util.Set<SpellAbility> got = azIdSet();
            got.addAll(out);
            for (final java.util.Set<SpellAbility> items : side.ofCard.values()) {
                for (final SpellAbility sa : items) {
                    AZ_DLEGAL_AUDITED.incrementAndGet();
                    final boolean in = got.contains(sa);
                    final boolean forge = side.sorcery.contains(sa) && !sa.isSpell()
                            ? open && azLegalCompute(sa, activator) != null : azLegalCompute(sa, activator) != null;
                    if (forge != in && AZ_DLEGAL_WRONG.incrementAndGet() <= 20) {
                        System.out.println("[dlegalaudit] live " + in + ", Forge " + forge + " for " + sa + " on "
                                + sa.getHostCard() + " turn " + game.getPhaseHandler().getTurn() + " "
                                + game.getPhaseHandler().getPhase());
                    }
                }
            }
        }
        final java.util.LinkedHashMap<Integer, Card> fr = h == null ? null : h.fresh.get(activator.getId());
        if (fr != null) {
            for (final Card c : fr.values()) {
                final com.google.common.collect.Multimap<SpellAbility, SpellAbility> alt =
                        com.google.common.collect.ArrayListMultimap.create();
                out.addAll(azFilterCached(activator, c.azAbilityCandidates(activator, alt), alt));
            }
        }
        return out;
    }

    static final boolean AZ_HOST_AUDIT = AzFlags.on("dhostsaudit");
    static final java.util.concurrent.atomic.AtomicLong AZ_HOST_WRONG = new java.util.concurrent.atomic.AtomicLong();

    static String azHostReport() {
        return String.format("ENUMERATION HOSTS: %,d reads, %,d builds (a game's or copy's first), "
                + "%,d cards re-tested from deltas%s", AZ_HOST_READS.get(), AZ_HOST_BUILDS.get(), AZ_HOST_RETESTS.get(),
                AZ_HOST_AUDIT ? String.format("; audit: %,d host sets differed from the walk (MUST be 0)", AZ_HOST_WRONG.get()) : "")
                + " | legal-set marks by reason: " + AZ_LEGAL_MARKS.entrySet().stream()
                        .sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(14)
                        .map(e -> e.getKey() + "=" + e.getValue().sum()).collect(java.util.stream.Collectors.joining(", "))
                + " | static carriers behind the statics buckets (sampled): " + AZ_LEGAL_CARRIERS.entrySet().stream()
                        .sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(10)
                        .map(e -> e.getKey() + "=" + e.getValue().sum()).collect(java.util.stream.Collectors.joining(", "))
                + (AZ_DLEGAL_AUDIT ? String.format(" | LEGAL SET audit (-Daz.dlegalaudit): %,d live answers compared with Forge's, "
                + "%,d WRONG (MUST be 0); %,d live items on a stale host (MUST be 0)", AZ_DLEGAL_AUDITED.get(),
                AZ_DLEGAL_WRONG.get(), AZ_LEGAL_STALE_LIVE.get()) : "")
                + String.format(" | %,d items dropped as registered on another object of their id",
                AZ_LEGAL_STALE_DROPPED.get());
    }

    /*
     * The legal set MAINTAINED on {@link Maintained}. Items are the candidate abilities of the stored lists
     * (by identity), per activator; an item's value is whether it passes Forge's filter for that one ability. What marks an
     * item -- and nothing else does:
     * <ul>
     *   <li>any typed delta on its host card, an activation on it, or its per-turn reset;</li>
     *   <li>a sorcery-speed item: its activator's sorcery window opening or closing (main phase, own turn, empty stack);</li>
     *   <li>an item restricted to phases, turns or combat: any phase, turn or stack change;</li>
     *   <li>split second appearing on or leaving the stack: every item;</li>
     *   <li>an item whose answer reads beyond its host and the timing (IsPresent, SVars, life, zone counts, formula limits,
     *       costs paid with other cards or life, the statics that forbid or grant casting while any exist): every question,
     *       COUNTED in the template's report as the remainder still to model.</li>
     * </ul>
     * A decision recomputes the marked items and reads the live set. -Daz.dlegalaudit compares every live answer read with
     * Forge's.
     */
    static final boolean AZ_DLEGAL_AUDIT = AzFlags.on("dlegalaudit");
    /** Items dropped because they were registered on another object of their card's id; live items hosted by a stale one. */
    static final java.util.concurrent.atomic.AtomicLong AZ_LEGAL_STALE_DROPPED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_LEGAL_STALE_LIVE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong AZ_DLEGAL_WRONG = new java.util.concurrent.atomic.AtomicLong(),
            AZ_DLEGAL_AUDITED = new java.util.concurrent.atomic.AtomicLong();
    private static final int[] AZ_SPELL_STATICS = azModes("CantBeCast", "CastWithFlash");
    private static final int[] AZ_ABILITY_STATICS = azModes("CantBeActivated");
    private static final int[] AZ_LOYALTY_STATICS = azModes("NumLoyaltyAct");
    private static final forge.game.staticability.StaticAbilityMode[] AZ_SPELL_MODES = azModeObjs(AZ_SPELL_STATICS),
            AZ_ABILITY_MODES = azModeObjs(AZ_ABILITY_STATICS), AZ_LOYALTY_MODES = azModeObjs(AZ_LOYALTY_STATICS),
            AZ_FLASH_MODES = azModeObjs(azModes("CastWithFlash"));

    /** What can move an active carrier's effect while its card does not change: a card or life change, a turn, a phase. */
    static final int AZ_READS_CARDS = 1, AZ_READS_TURN = 2, AZ_READS_PHASE = 4;
    /** Parameters that only say what the static applies to, read against the item's own card and activator. */
    private static final java.util.Set<String> AZ_STATIC_SHAPE_PARAMS = java.util.Set.of("Mode", "Description", "EffectZone",
            "AffectedZone", "Caster", "Activator", "Type", "ValidSpell", "Color", "Cost", "MinMana", "NonMana", "Origin");

    /**
     * The carriers of {@code modes} whose static WORKS where its card is now (zonesCheck: a Grand Abolisher in a graveyard
     * is listed by the zone index and does nothing), their card ids sorted into {@code idsOut[0]}, and what can move their
     * effect while the carrier itself does not change (AZ_READS_*). A ValidCard naming only card types reads the item's
     * own card; anything else -- a counted amount, a condition, a filter reading other cards -- reads cards and life,
     * except a turn condition (PlayerTurn), which reads the turn.
     */
    private static int azActiveCarriers(Game game, forge.game.staticability.StaticAbilityMode[] modes, int[][] idsOut) {
        final java.util.ArrayList<Integer> ids = new java.util.ArrayList<>();
        int reads = 0;
        for (final Card c : game.azStaticSourceCarriers(modes[0], java.util.Arrays.copyOfRange(modes, 1, modes.length))) {
            final int r = azCarrierReads(c, modes);
            if (r >= 0) {
                ids.add(c.getId());
                reads |= r;
            }
        }
        final int[] out = new int[ids.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = ids.get(i);
        }
        java.util.Arrays.sort(out);
        idsOut[0] = out;
        return reads;
    }

    /**
     * One card as a carrier of {@code modes}: -1 when none of its statics of those modes works where it is now, else
     * what can move their effect while the card does not change (AZ_READS_*; 0 for a fixed effect).
     */
    static int azCarrierReads(Card c, forge.game.staticability.StaticAbilityMode[] modes) {
        int reads = 0;
        boolean active = false;
        for (final forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
            boolean mine = false;
            for (final forge.game.staticability.StaticAbilityMode md : modes) {
                mine |= st.checkMode(md);
            }
            if (!mine || !st.zonesCheck()) {
                continue;
            }
            active = true;
            for (final java.util.Map.Entry<String, String> p : st.getMapParams().entrySet()) {
                final String k = p.getKey();
                final String v = p.getValue();
                if (AZ_STATIC_SHAPE_PARAMS.contains(k)) {
                    continue;
                }
                if (k.equals("ValidCard") && v.matches("[A-Za-z,.+]*") && !v.contains("Remembered")
                        && !v.contains("Imprinted") && !v.contains("Chosen") && !v.contains("Named")
                        && !v.contains("Other") && !v.contains("Attached") && !v.contains("Enchant")) {
                    continue;
                }
                if (k.equals("Amount") && v.matches("[0-9]+")) {
                    continue;
                }
                if (k.equals("Condition") && (v.equals("PlayerTurn") || v.equals("NotPlayerTurn"))) {
                    reads |= AZ_READS_TURN;
                    continue;
                }
                if (k.equals("PlayerTurn") || k.equals("OpponentTurn")) {
                    reads |= AZ_READS_TURN;
                    continue;
                }
                if (k.equals("Phases")) {
                    reads |= AZ_READS_PHASE | AZ_READS_TURN;
                    continue;
                }
                reads |= AZ_READS_CARDS | AZ_READS_TURN | AZ_READS_PHASE;
            }
        }
        return active ? reads : -1;
    }

    /** Whether a carrier group's effect can have moved since its last read (see azActiveCarriers). */
    static boolean azCarriersMoved(int[] was, int[] now, int reads, java.util.Set<Integer> changed, boolean cardsOrLife,
                                           long gameKinds) {
        if (!java.util.Arrays.equals(was, now)) {
            return true;
        }
        for (final int id : now) {
            if (changed.contains(id)) {
                return true;
            }
        }
        return (reads & AZ_READS_CARDS) != 0 && cardsOrLife
                || (reads & AZ_READS_TURN) != 0 && (gameKinds & Deltas.TURN) != 0L
                || (reads & AZ_READS_PHASE) != 0 && (gameKinds & (Deltas.PHASE | Deltas.STACK)) != 0L;
    }

    private static forge.game.staticability.StaticAbilityMode[] azModeObjs(int[] ords) {
        final forge.game.staticability.StaticAbilityMode[] out = new forge.game.staticability.StaticAbilityMode[ords.length];
        for (int i = 0; i < ords.length; i++) {
            out[i] = forge.game.staticability.StaticAbilityMode.values()[ords[i]];
        }
        return out;
    }

    /** The active carriers of these modes (sorted card ids into idsOut[0]) and what moves them (AZ_READS_*). */
    static int azActiveCarrierIds(Game game, int[] ords, int[][] idsOut) {
        if (ords.length == 0) {
            idsOut[0] = new int[0];
            return 0;
        }
        return azActiveCarriers(game, azModeObjs(ords), idsOut);
    }

    /** A static of these modes works somewhere now (its active carriers). */
    static boolean azAnyActiveCarrier(Game game, int[] ords) {
        if (ords.length == 0) {
            return false;
        }
        final int[][] ids = new int[1][];
        azActiveCarriers(game, azModeObjs(ords), ids);
        return ids[0].length > 0;
    }

    /** A cast-with-flash static works somewhere now (its active carriers). */
    private static boolean azFlashActive(Game game) {
        final int[][] ids = new int[1][];
        azActiveCarriers(game, AZ_FLASH_MODES, ids);
        return ids[0].length > 0;
    }

    private static int[] azModes(String... names) {
        final List<Integer> out = new ArrayList<>();
        for (final String n : names) {
            try {
                out.add(forge.game.staticability.StaticAbilityMode.valueOf(n).ordinal());
            } catch (IllegalArgumentException ignored) {
                Failures.fail("LegalMoves.azModes", ignored);
                // absent in this build
            }
        }
        return out.stream().mapToInt(Integer::intValue).toArray();
    }

    /** Marks per reason (what in the index marked them): read beside the template's recompute count. */
    static final java.util.Map<String, java.util.concurrent.atomic.LongAdder> AZ_LEGAL_MARKS = new java.util.concurrent.ConcurrentHashMap<>();

    private static void azLegalMark(LegalSide s, SpellAbility sa, String why) {
        s.of(sa).mark(sa);
        s.payOf(sa).mark(sa);   // whatever can change the item's legality can change its castability
        AZ_LEGAL_MARKS.computeIfAbsent(why, k -> new java.util.concurrent.atomic.LongAdder()).increment();
    }

    /** Diagnostic: which cards' statics put the spells or abilities in the every-question bucket (sampled 1 in 64). */
    static final java.util.Map<String, java.util.concurrent.atomic.LongAdder> AZ_LEGAL_CARRIERS = new java.util.concurrent.ConcurrentHashMap<>();
    private static final java.util.concurrent.atomic.AtomicLong AZ_LEGAL_CARRIER_TICK = new java.util.concurrent.atomic.AtomicLong();

    private static void azLegalCarrierNames(Game game, int[] ords, String what) {
        if ((AZ_LEGAL_CARRIER_TICK.incrementAndGet() & 63) != 0) {
            return;
        }
        final forge.game.staticability.StaticAbilityMode[] all = forge.game.staticability.StaticAbilityMode.values();
        final forge.game.staticability.StaticAbilityMode[] ms = new forge.game.staticability.StaticAbilityMode[ords.length];
        for (int i = 0; i < ords.length; i++) {
            ms[i] = all[ords[i]];
        }
        for (final Card c : game.azStaticSourceCarriers(ms[0], java.util.Arrays.copyOfRange(ms, 1, ms.length))) {
            AZ_LEGAL_CARRIERS.computeIfAbsent(what + ": " + c.getName() + " in " + c.getZone(), k -> new java.util.concurrent.atomic.LongAdder()).increment();
        }
    }

    private static java.util.Set<SpellAbility> azIdSet() {
        return java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    }

    /** One activator's side of the legal set: the template and its indexes. */
    private static final class LegalSide {
        final Maintained<SpellAbility, Boolean> m;
        final java.util.Set<SpellAbility> sorcery = azIdSet(), timed = azIdSet(), every = azIdSet(), spells = azIdSet(),
                abilities = azIdSet(), loyalty = azIdSet();
        final java.util.HashMap<Integer, java.util.Set<SpellAbility>> ofCard = new java.util.HashMap<>();
        /**
         * The sorcery-speed items' OTHER conditions: Forge's answer computed while the activator's sorcery window is open
         * (then timing passes and the answer is the rest). The window itself is read per question, O(1): a flip moves
         * no item. An item computed while the window was closed (only under a cast-with-flash static, when its answer is
         * Forge's whole one) is marked again at the window's next opening.
         */
        final Maintained<SpellAbility, Boolean> rest;
        final java.util.Set<SpellAbility> closedComputed = azIdSet();
        final java.util.Map<SpellAbility, String> whyEvery = new java.util.IdentityHashMap<>();
        /**
         * castability now (the whole per-candidate chain) for the registered items, recomputed only when
         * marked. Marks: every legal-set mark of the item; for its mana, the threshold index below (an expressible
         * player) or any change of the player's sources (otherwise); a card delta for the items whose additional costs
         * read other cards; a life delta for those paying life; their target sets for targeted items; every question
         * for the classes named in payWhyEvery.
         */
        final Maintained<SpellAbility, Boolean> pay;
        /**
         * The sorcery-speed items' castability, read only while the window is open (or, for spells, a cast-with-flash
         * static exists): a window flip moves no item. An item computed while the window was closed is marked again at
         * the window's next opening (payClosed).
         */
        final Maintained<SpellAbility, Boolean> payS;
        final java.util.Set<SpellAbility> payClosed = azIdSet();
        java.util.Map<SpellAbility, Boolean> payNow = java.util.Map.of(), paySNow = java.util.Map.of();
        boolean payReadOpen;

        Maintained<SpellAbility, Boolean> payOf(SpellAbility sa) {
            return sorcery.contains(sa) ? payS : pay;
        }
        final java.util.Set<SpellAbility> payItems = azIdSet(), payEvery = azIdSet(), payBoard = azIdSet(),
                payLife = azIdSet(), payTargeted = azIdSet(), payMana = azIdSet();
        final java.util.Map<SpellAbility, String> payWhyEvery = new java.util.IdentityHashMap<>();
        /** An indexed item's need per colour subset S (1..63): its pips that must come from inside S, plus its host's unit. */
        final java.util.Map<SpellAbility, int[]> payKeys = new java.util.IdentityHashMap<>();
        final java.util.Map<SpellAbility, Boolean> payTgtWas = new java.util.IdentityHashMap<>();
        /** Per subset S: the indexed items by their need on S. A supply move on S marks only the needs it crosses. */
        @SuppressWarnings("unchecked")
        final java.util.TreeMap<Integer, java.util.Set<SpellAbility>>[] payIdx = new java.util.TreeMap[64];
        /** The supply per subset (Hall count plus pool) and the table's version at the last read. */
        int[] payT;
        long payVer = Long.MIN_VALUE;
        boolean payExpr;
        int[] payPool;
        boolean payPlanLegal;
        int payUntappers = -1;
        boolean payCardsMoved;
        boolean payLifeMoved;
        boolean payGameMoved;
        int[] payCostIds = new int[0];
        boolean payCostCarrierMoved;
        PayCtx payCtx;
        /**
         * SPLIT items (indexed, our seat, the counts expressing the player): {@code pay} holds the chain WITHOUT the mana
         * part, and the mana part is the item's violation count -- how many colour subsets its need exceeds the supply
         * on -- moved by +-1 when the supply crosses its need, never recomputed. Castable = the rest AND no violation.
         */
        final java.util.Set<SpellAbility> paySplit = azIdSet();
        final java.util.Map<SpellAbility, int[]> payViol = new java.util.IdentityHashMap<>();

        LegalSide(Player p) {
            pay = new Maintained<>("castable now", sa -> azPayCompute(this, sa, p), true);
            payS = new Maintained<>("castable now: sorcery items", sa -> {
                if (!p.canCastSorcery()) {
                    payClosed.add(sa);
                }
                return azPayCompute(this, sa, p);
            }, true);
            m = new Maintained<>("legal set", sa -> azLegalCompute(sa, p), true);
            rest = new Maintained<>("legal set: sorcery items", sa -> {
                if (!p.canCastSorcery()) {
                    closedComputed.add(sa);
                }
                return azLegalCompute(sa, p);
            }, true);
        }

        Maintained<SpellAbility, Boolean> of(SpellAbility sa) {
            return sorcery.contains(sa) ? rest : m;
        }
    }

    private static final class LegalSet {
        final java.util.HashMap<Integer, LegalSide> side = new java.util.HashMap<>();
        boolean splitSecond;
        /** The active carriers of the cast, activation and loyalty statics at the last drain (null: not read yet). */
        int[] castIds, actIds, loyIds;
    }

    private static LegalSet azLegal(Game game) {
        if (!(game.azLegalSet instanceof LegalSet)) {
            game.azLegalSet = new LegalSet();
        }
        return (LegalSet) game.azLegalSet;
    }

    private static LegalSide azLegalSide(Game game, Player p) {
        return azLegal(game).side.computeIfAbsent(p.getId(), k -> new LegalSide(p));
    }

    /** Forge's filter for one candidate (Card.azFilterPlayable's body for one ability, removeUnplayable false). */
    private static Boolean azLegalCompute(SpellAbility sa, Player p) {
        sa.setActivatingPlayer(p);
        if (sa.isSpell()) {
            final Card host = sa.getHostCard();
            if (host.isInPlay() || !p.equals(host.getController()) && host.mayPlay(p).isEmpty()) {
                return null;
            }
        }
        return (sa.canPlay(true) || sa.isPossible()) && azCastRestrictionsOk(sa, p) ? Boolean.TRUE : null;
    }

    /**
     * *** A SPELL'S "CAN'T BE CAST" STATICS ARE NOT IN canPlay. *** Forge checks them in SpellAbility.checkRestrictions
     * (Spell's override calls StaticAbilityCantBeCast), which its AI calls while deciding (AiController.canPlaySa) and
     * nothing on the play path calls again. Our seat decides with canPlay alone, so without this no CantBeCast static
     * ever applied to our casts: Hewed Stone Retainers' own "only if you've cast another spell this turn", an opponent's
     * cast limit. The host is built as AiController builds it (its LKI on the stack, cast from its zone), so a static
     * reading the spell's mana value on the stack reads it. Skipped when no card in the game carries a cast static and
     * the spell's own card has none: the answer cannot differ.
     */
    static boolean azCastRestrictionsOk(SpellAbility sa, Player p) {
        if (!sa.isSpell()) {
            return azActivationRestrictionsOk(sa, p);
        }
        final Card card = sa.getHostCard();
        if (card == null) {
            return true;
        }
        if (!azOwnCastStatic(card)) {
            final Game game = p.getGame();
            if (!game.azStaticSourceCarriers(forge.game.staticability.StaticAbilityMode.CantBeCast).iterator().hasNext()) {
                return true;
            }
        }
        Card spellHost = forge.game.card.CardCopyService.getLKICopy(card);
        spellHost.setLKICMC(-1);
        spellHost.setLastKnownZone(p.getGame().getStackZone());
        spellHost.setCastFrom(card.getZone());
        return sa.checkRestrictions(spellHost, p);
    }

    /**
     * *** AN ABILITY'S "CAN'T BE ACTIVATED" STATICS ARE NOT IN canPlay EITHER. *** Forge checks them in
     * AbilityActivated.checkRestrictions, which only its AI calls, so without this our seat activated what Arachnus Web or
     * Encrust forbids. Skipped when no card in the game carries a CantBeActivated static: the answer cannot differ.
     * LegalMoves' cache re-asks every ability when such a carrier arrives, leaves or changes (AZ_ABILITY_STATICS).
     */
    static boolean azActivationRestrictionsOk(SpellAbility sa, Player p) {
        if (!sa.isActivatedAbility() || sa.getHostCard() == null) {
            return true;
        }
        if (!p.getGame().azStaticSourceCarriers(forge.game.staticability.StaticAbilityMode.CantBeActivated).iterator()
                .hasNext()) {
            return true;
        }
        return sa.checkRestrictions(sa.getHostCard(), p);
    }

    /** The card carries a static that restricts or permits casting it (CantBeCast, CastWithFlash). */
    static boolean azOwnCastStatic(Card card) {
        for (final forge.game.staticability.StaticAbility st : card.getStaticAbilities()) {
            final String mode = st.getParam("Mode");
            if (mode != null && (mode.contains("CantBeCast") || mode.contains("CastWithFlash"))) {
                return true;
            }
        }
        return false;
    }

    private static boolean azLegalPlayable(SpellAbility sa, Player p) {
        sa.setActivatingPlayer(p);
        return sa.canPlay(true);
    }

    /** Why the candidate's answer reads beyond its host and the timing (then it is marked at every question), or null. */
    /**
     * What a beyond-the-card reason reads: 1 = life, 2 = cards, 4 = the phase, turn or stack; 0 = not known (every
     * question).
     */
    private static int azLegalBeyondReads(String why) {
        if (why == null) {
            return 0;
        }
        switch (why) {
            case "cost pays life":
            case "life total":
                return 1;
            case "IsPresent":
            case "zone-count condition":
            case "legendary sorcery":
                return 2;
            case "CheckSVar":
            case "own cast static":
            case "formula activation limit":
            case "boast/exhaust/power-up":
            case "keyword condition":
                return 1 | 2 | 4;
            case "cost CostSacrifice":
            case "cost CostExile":
            case "cost CostDiscard":
            case "cost CostReturn":
            case "cost CostTapType":
            case "cost CostUntapType":
            case "cost CostReveal":
            case "cost CostExiledMoveToGrave":
            case "cost CostPutCardToLib":
            case "cost CostRemoveAnyCounter":
            case "cost CostRemoveCounter":
            case "cost CostPutCounter":
            case "cost CostDraw":
            case "cost CostMill":
                return 2;
            case "cost CostPayEnergy":
                return 0;           // a player counter no delta here carries
            default:
                return why.startsWith("cost ") ? 1 | 2 | 4 : 0;
        }
    }

    private static String azLegalBeyond(SpellAbility sa) {
        final forge.game.spellability.SpellAbilityRestriction r = sa.getRestrictions();
        if (r != null) {
            if (r.getIsPresent() != null) {
                return "IsPresent";
            }
            if (r.getsVarToCheck() != null) {
                return "CheckSVar";
            }
            if (r.getLifeTotal() != null) {
                return "life total";
            }
            if (r.isThreshold() || r.isHellbent() || r.isMetalcraft() || r.isDelirium() || r.isBlessing()) {
                return "zone-count condition";
            }
            if (r.getLimitToCheck() != null && !r.getLimitToCheck().matches("[0-9]+")
                    || r.getGameLimitToCheck() != null && !r.getGameLimitToCheck().matches("[0-9]+")) {
                return "formula activation limit";
            }
        }
        if (sa.isBoast() || sa.isExhaust() || sa.isPowerUp()) {
            return "boast/exhaust/power-up";
        }
        if (sa.isSurged() || sa.isSpectacle() || sa.isProwl() || sa.isFreerunning() || sa.isMorphUp() || sa.isDisguiseUp()) {
            return "keyword condition";
        }
        final Card host = sa.getHostCard();
        if (host != null && (host.isSorcery() || host.isInstant()) && host.getType().isLegendary()) {
            return "legendary sorcery";
        }
        // a cast static on the spell's own card works from the hand, which is not a static-source zone: no carrier
        // change re-asks it, and its condition (Retainers: spells cast this turn) moves with cards, life and the turn
        if (sa.isSpell() && host != null && azOwnCastStatic(host)) {
            return "own cast static";
        }
        if (sa.getPayCosts() != null) {
            for (final forge.game.cost.CostPart part : sa.getPayCosts().getCostParts()) {
                if (part instanceof forge.game.cost.CostPartMana || part instanceof forge.game.cost.CostTap
                        || part instanceof forge.game.cost.CostUntap) {
                    continue;
                }
                if (part instanceof forge.game.cost.CostPayLife) {
                    return "cost pays life";
                }
                if (!part.payCostFromSource()) {
                    return "cost " + part.getClass().getSimpleName();
                }
            }
        }
        return null;
    }

    /** The candidate's timing class: 2 phase/turn/combat-restricted, 1 sorcery speed only, 0 none. */
    private static int azLegalTiming(SpellAbility sa) {
        final forge.game.spellability.SpellAbilityRestriction r = sa.getRestrictions();
        if (r != null && (!r.getPhases().isEmpty() || r.isPlayerTurn() || r.isOpponentTurn() || r.getFirstCombatOnly()
                || r.getAfterBlockersOnly())) {
            return 2;
        }
        if (sa.isSpell()) {
            final Card host = sa.getHostCard();
            return host != null && (host.isInstant() || host.hasKeyword(forge.game.keyword.Keyword.FLASH)) ? 0 : 1;
        }
        return sa.isPwAbility() || (r != null && r.isSorcerySpeed()) ? 1 : 0;
    }

    private static void azLegalAdd(Game game, Player p, Card c, List<SpellAbility> list) {
        final LegalSide s = azLegalSide(game, p);
        final java.util.Set<SpellAbility> mine = s.ofCard.computeIfAbsent(c.getId(), k -> azIdSet());
        for (final SpellAbility sa : list) {
            if (sa.isManaAbility() || sa.isLandAbility()) {
                continue;   // enumeration skips them after the filter
            }
            mine.add(sa);
            s.payItems.add(sa);
            (sa.isSpell() ? s.spells : s.abilities).add(sa);
            if (sa.isPwAbility()) {
                s.loyalty.add(sa);
            }
            final String why = azLegalBeyond(sa);
            if (why != null) {
                s.every.add(sa);
                s.whyEvery.put(sa, why);
            }
            final int t = azLegalTiming(sa);
            if (t == 1) {
                s.sorcery.add(sa);
            } else if (t == 2) {
                s.timed.add(sa);
            }
            azLegalMark(s, sa, "a new candidate list");
        }
    }

    private static void azLegalDrop(Game game, Player p, List<SpellAbility> list) {
        if (p == null || list == null) {
            return;
        }
        final LegalSide s = azLegalSide(game, p);
        for (final SpellAbility sa : list) {
            s.m.drop(sa);
            s.rest.drop(sa);
            s.pay.drop(sa);
            s.payS.drop(sa);
            s.payClosed.remove(sa);
            azPayUnindex(s, sa);
            s.payItems.remove(sa);
            s.closedComputed.remove(sa);
            s.sorcery.remove(sa);
            s.timed.remove(sa);
            s.every.remove(sa);
            s.whyEvery.remove(sa);
            s.spells.remove(sa);
            s.abilities.remove(sa);
            s.loyalty.remove(sa);
            final Card h = sa.getHostCard();
            final java.util.Set<SpellAbility> mine = h == null ? null : s.ofCard.get(h.getId());
            if (mine != null) {
                mine.remove(sa);
            }
        }
    }

    @SuppressWarnings("unchecked")
    private static void azLegalDropCard(Game game, Card c) {
        for (final Object[] e : c.azAbil) {
            if (e != null) {
                azLegalDrop(game, (Player) e[0], (List<SpellAbility>) e[2]);
            }
        }
    }

    /** An activation on the card, or its per-turn reset: its candidates are marked (both activators). */
    public static void azLegalCardChanged(Game game, Card c) {
        if (game == null || !(game.azLegalSet instanceof LegalSet ls)) {
            return;
        }
        for (final LegalSide s : ls.side.values()) {
            final java.util.Set<SpellAbility> mine = s.ofCard.get(c.getId());
            if (mine != null) {
                for (final SpellAbility sa : mine) {
                    azLegalMark(s, sa, "an activation or its reset");
                }
            }
        }
    }

    /** The deltas since the last enumeration, pushed to the items they affect; the every-question items marked. */
    private static void azLegalDrain(Game game) {
        final LegalSet ls = azLegal(game);
        final Deltas.Sink sink = Deltas.sink(game, Deltas.LEGAL);
        final java.util.Set<Integer> changed = new java.util.HashSet<>();
        final boolean[] cardsOrLife = {false};
        final boolean[] lifeMoved = {false};
        sink.drainPlayers((pid, k) -> {
            cardsOrLife[0] = true;
            lifeMoved[0] = true;
        });
        sink.drainCards((id, k) -> {
            changed.add(id);
            cardsOrLife[0] = true;
            final Card c = game.azFindBuilt(id);
            for (final LegalSide s : ls.side.values()) {
                final java.util.Set<SpellAbility> mine = s.ofCard.get(id);
                if (mine != null) {
                    for (final SpellAbility sa : mine) {
                        azLegalMark(s, sa, "host delta " + Deltas.kinds(k));
                    }
                }
            }
        });
        final long g = sink.drainGame();
        // the cast, activation and loyalty statics: their ACTIVE carriers, and a mark only when one can have moved
        final int[][] ids = new int[1][];
        final int castReads = azActiveCarriers(game, AZ_SPELL_MODES, ids);
        final boolean castMoved = azCarriersMoved(ls.castIds, ids[0], castReads, changed, cardsOrLife[0], g);
        ls.castIds = ids[0];
        final int actReads = azActiveCarriers(game, AZ_ABILITY_MODES, ids);
        final boolean actMoved = azCarriersMoved(ls.actIds, ids[0], actReads, changed, cardsOrLife[0], g);
        ls.actIds = ids[0];
        final int loyReads = azActiveCarriers(game, AZ_LOYALTY_MODES, ids);
        final boolean loyMoved = azCarriersMoved(ls.loyIds, ids[0], loyReads, changed, cardsOrLife[0], g);
        ls.loyIds = ids[0];
        final boolean split = !game.getStack().isEmpty() && game.getStack().isSplitSecondOnStack();
        final boolean splitMoved = split != ls.splitSecond;
        ls.splitSecond = split;
        for (final java.util.Map.Entry<Integer, LegalSide> en : ls.side.entrySet()) {
            final LegalSide s = en.getValue();
            final Player p = game.getPlayer(en.getKey());
            if (splitMoved) {
                s.ofCard.values().forEach(set -> set.forEach(sa -> azLegalMark(s, sa, "split second")));
            }
            if (g != 0L) {
                s.timed.forEach(sa -> azLegalMark(s, sa, "timed (phase/turn/combat restriction)"));

            }
            // each beyond-the-card reason marked by the deltas that can move what it reads
            final boolean cardsMoved = !changed.isEmpty();
            for (final SpellAbility sa : s.every) {
                final String why = s.whyEvery.get(sa);
                final int reads = azLegalBeyondReads(why);
                if ((reads & 1) != 0 && lifeMoved[0] || (reads & 2) != 0 && cardsMoved || (reads & 4) != 0 && g != 0L
                        || reads == 0) {
                    azLegalMark(s, sa, (reads == 0 ? "every question: " : "beyond the card, its input moved: ") + why);
                }
            }
            if (castMoved) {
                s.spells.forEach(sa -> azLegalMark(s, sa, "cast statics: a carrier arrived, left, changed or its condition moved"));
                azLegalCarrierNames(game, AZ_SPELL_STATICS, "cast");
            }
            if (actMoved) {
                s.abilities.forEach(sa -> azLegalMark(s, sa, "activation statics: a carrier arrived, left, changed or its condition moved"));
                azLegalCarrierNames(game, AZ_ABILITY_STATICS, "activation");
            }
            if (loyMoved) {
                s.loyalty.forEach(sa -> azLegalMark(s, sa, "loyalty statics: a carrier arrived, left, changed or its condition moved"));
            }
        }
    }

    /** azFilterCached for a stored list: its candidates that are in the live legal set, then the alt-cost removal. */
    private static List<SpellAbility> azLegalFiltered(Game game, Player activator, List<SpellAbility> candidates,
            com.google.common.collect.Multimap<SpellAbility, SpellAbility> alt) {
        final LegalSide side = azLegalSide(game, activator);
        final java.util.Map<SpellAbility, Boolean> live = side.m.read();
        final boolean open = activator.canCastSorcery();
        final boolean flashStatics = azFlashActive(game);
        if (open && !side.closedComputed.isEmpty()) {
            for (final SpellAbility sa : new ArrayList<>(side.closedComputed)) {
                azLegalMark(side, sa, "computed while the window was closed");
            }
            side.closedComputed.clear();
        }
        // the sorcery items' answers are read only while they can count: the window open, or a cast-with-flash static
        final java.util.Map<SpellAbility, Boolean> restLive = open || flashStatics ? side.rest.read() : java.util.Map.of();
        WalkCensus.table("enumeration: stored candidates looked up in the legal set", candidates.size());
        final List<SpellAbility> possible = new ArrayList<>(candidates.size());
        for (final SpellAbility sa : candidates) {
            if (sa.isManaAbility() || sa.isLandAbility()) {
                continue;
            }
            final boolean in = side.sorcery.contains(sa) ? (open || flashStatics && sa.isSpell()) && restLive.containsKey(sa) : live.containsKey(sa);
            if (in) {
                possible.add(sa);
            }
            if (AZ_DLEGAL_AUDIT) {
                AZ_DLEGAL_AUDITED.incrementAndGet();
                // an activated ability is judged by Forge's playability (canPlay): the filter's isPossible keeps every
                // ability its zone and activator allow ("simply disable if not currently playable", for a UI), and the
                // later castability check refuses what canPlay refuses -- the sorcery-speed level-up at end of turn
                // the reference: Forge's filter; a window-gated item counts only while the window is open (Forge's own
                // sorcery-speed semantics, which canCastTiming applies and the filter's isPossible skips for abilities)
                final boolean forge = side.sorcery.contains(sa) && !sa.isSpell()
                        ? open && azLegalCompute(sa, activator) != null : azLegalCompute(sa, activator) != null;
                if (forge != in && AZ_DLEGAL_WRONG.incrementAndGet() <= 20) {
                    System.out.println("[dlegalaudit] live " + in + ", Forge " + forge + " for " + sa + " on "
                            + sa.getHostCard() + " turn " + game.getPhaseHandler().getTurn() + " " + game.getPhaseHandler().getPhase());
                }
            }
        }
        for (final SpellAbility sa : alt.keySet()) {
            if (possible.contains(sa)) {
                possible.removeAll(alt.get(sa));
            }
        }
        return possible;
    }

    /** The lists are maintained (Deltas.ENUM clears a changed card's), not keyed and checked. */
    static final java.util.concurrent.atomic.AtomicLong AZ_DENUM_CLEARED = new java.util.concurrent.atomic.AtomicLong();

    /** The cards whose lists a delta can have changed lose them; the next read builds them. */
    private static void azDrainEnumLists(Game game) {
        final Deltas.Sink sink = Deltas.sink(game, Deltas.ENUM);
        if (sink.isEmpty()) {
            return;
        }
        sink.drainCards((id, k) -> {
            final Card c = game.azFindBuilt(id);
            if (c != null && c.azAbil != null) {
                azLegalDropCard(game, c);
                c.azAbil = null;
                AZ_DENUM_CLEARED.incrementAndGet();
            }
            if (c != null) {
                c.azBeyond = null;
            }
        });
    }

    private static List<SpellAbility> azSpellAbilities(Game game, CardCollectionView view, Player activator) {
        if (azAltCostEnvironment(game)) {
            AZ_ABIL_BYPASS.incrementAndGet();
            return ComputerUtilAbility.getSpellAbilities(view, activator);
        }
        azDrainEnumLists(game);
        azLegalDrain(game);
        final List<SpellAbility> out = new ArrayList<>();
        for (final Card c : view) {
            if (azBeyondHeld(c, activator)) {
                // built fresh, as the uncached path builds it, and never stored
                AZ_ABIL_FRESH.incrementAndGet();
                final com.google.common.collect.Multimap<SpellAbility, SpellAbility> alt =
                        com.google.common.collect.ArrayListMultimap.create();
                out.addAll(azFilterCached(activator, c.azAbilityCandidates(activator, alt), alt));
                continue;
            }
            Object[][] slots = c.azAbil;
            if (slots == null) {
                slots = new Object[2][];
                c.azAbil = slots;
            }
            final int si = azAbilSlot(slots, activator);
            Object[] e = slots[si];
            if (e != null && e[0] == activator) {   // a list held is current
                AZ_ABIL_HITS.incrementAndGet();
            } else {
                // The BUILD half only: candidates plus the alt-cost map the caller needs.
                AZ_ABIL_MISSES.incrementAndGet();
                final com.google.common.collect.Multimap<SpellAbility, SpellAbility> alt =
                        com.google.common.collect.ArrayListMultimap.create();
                final List<SpellAbility> cand = c.azAbilityCandidates(activator, alt);
                if (!alt.isEmpty()) {
                    // alternative-cost copies are new objects at every build, and an ability object can carry state
                    // (activation counts, the X and targets last written): such a list is built fresh, never served
                    AZ_ABIL_FRESH.incrementAndGet();
                    slots[si] = null;
                    out.addAll(azFilterCached(activator, cand, alt));
                    continue;
                }
                if (slots[si] != null) {
                    azLegalDrop(game, (Player) slots[si][0], (List<SpellAbility>) slots[si][2]);
                }
                e = new Object[]{activator, 0L, java.util.List.copyOf(cand),
                        com.google.common.collect.ImmutableListMultimap.copyOf(alt),
                        AZ_ABILITY_AUDIT ? azAbilNote(c) : null, null};
                slots[si] = e;
                azLegalAdd(game, activator, c, (List<SpellAbility>) e[2]);
            }
            // The FILTER half: the maintained legal set (only marked candidates recomputed).
            final List<SpellAbility> list = azLegalFiltered(game, activator, (List<SpellAbility>) e[2],
                    (com.google.common.collect.Multimap<SpellAbility, SpellAbility>) e[3]);
            if (AZ_ABILITY_AUDIT) {
                final List<SpellAbility> fresh = azPossibleFor(c, activator);
                azAuditAbilityList(c, list, fresh, (String) e[4]);
                out.addAll(fresh);   // the audit plays the stock list: a stale one is reported, never played
                continue;
            }
            out.addAll(list);
        }
        return out;
    }

    static final java.util.concurrent.atomic.AtomicLong AZ_ABIL_FRESH = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Whether anything outside a card can change its ability list now (read once per scope from the static sources): an
     * alternative-cost static in the static-source zones, or a static reaching the stack (getAlternativeCosts' stack
     * probe) -- then no list is served from the card.
     */
    private static boolean azAltCostEnvironment(Game game) {
        final Boolean m = EnumScope.memo(game, "altCostEnv", game, null, () -> azAltCostScan(game));
        return m != null ? m : azAltCostScan(game);
    }

    static final java.util.concurrent.atomic.AtomicLong AZ_ALTENV_CARRIERS = new java.util.concurrent.atomic.AtomicLong(),
            AZ_ALTENV_WRONG = new java.util.concurrent.atomic.AtomicLong();

    private static boolean azAltCostScan(Game game) {
        // the static sources' maintained AlternativeCost carriers (a carrier holds a static of that mode), not a read
        // of every source card's statics
        AZ_ALTENV_CARRIERS.incrementAndGet();
        final boolean m = game.azStaticSourceCarriers(forge.game.staticability.StaticAbilityMode.AlternativeCost)
                .iterator().hasNext() || game.getAction().hasStaticAbilityAffectingZone(ZoneType.Stack,
                forge.game.staticability.StaticAbilityLayer.ABILITIES);
        if (Game.AZ_STAT_MODES_AUDIT && m != azAltCostWalk(game)) {
            AZ_ALTENV_WRONG.incrementAndGet();
        }
        return m;
    }

    private static boolean azAltCostWalk(Game game) {
        for (final Card c : EnumScope.staticSources(game)) {
            for (final forge.game.staticability.StaticAbility st : EnumScope.statics(c)) {
                if (st.checkMode(forge.game.staticability.StaticAbilityMode.AlternativeCost)) {
                    return true;
                }
            }
        }
        return game.getAction().hasStaticAbilityAffectingZone(ZoneType.Stack,
                forge.game.staticability.StaticAbilityLayer.ABILITIES);
    }

    private static final forge.game.keyword.Keyword[] AZ_TURN_KEYWORDS = {forge.game.keyword.Keyword.FORETELL,
            forge.game.keyword.Keyword.PLOT, forge.game.keyword.Keyword.MAYHEM};

    static final boolean AZ_BEYOND_AUDIT = AzFlags.on("beyondaudit");
    static final java.util.concurrent.atomic.AtomicLong AZ_BEYOND_HELD = new java.util.concurrent.atomic.AtomicLong(),
            AZ_BEYOND_BUILT = new java.util.concurrent.atomic.AtomicLong(), AZ_BEYOND_WRONG = new java.util.concurrent.atomic.AtomicLong();

    /**
     * azReadsBeyondItself kept on the card per activator. What it reads -- the card's may-play grants, its
     * foretold / plotted state (set as it moves zones), its keywords, its statics -- are all kinds the enumeration
     * consumer reads, and its drain drops the answer with the card's list.
     */
    private static boolean azBeyondHeld(Card c, Player activator) {
        Object[] b = c.azBeyond;
        if (b == null) {
            b = new Object[4];
            c.azBeyond = b;
        }
        final int i = b[0] == activator ? 0 : b[2] == activator ? 2 : b[0] == null ? 0 : b[2] == null ? 2 : 0;
        final boolean out;
        if (b[i] == activator) {
            out = (Boolean) b[i + 1];
            AZ_BEYOND_HELD.incrementAndGet();
            if (AZ_BEYOND_AUDIT && out != azReadsBeyondItself(c, activator) && AZ_BEYOND_WRONG.incrementAndGet() <= 20) {
                System.out.println("[beyondaudit] held " + out + " for " + c + " in " + c.getZone());
            }
        } else {
            out = azReadsBeyondItself(c, activator);
            b[i] = activator;
            b[i + 1] = out;
            AZ_BEYOND_BUILT.incrementAndGet();
        }
        return out;
    }

    /**
     * Whether this card's list reads more than the card -- an alternative-cost static of its own, a permission to play it
     * (may-play grants, some of them sorcery-speed only), or a keyword whose alternative cost reads the turn (foretell,
     * plot, mayhem) -- so that card's list is built fresh.
     */
    private static boolean azReadsBeyondItself(Card c, Player activator) {
        if (!c.mayPlay(activator).isEmpty() || c.isForetold() || c.isPlotted()) {
            return true;
        }
        for (final forge.game.keyword.Keyword k : AZ_TURN_KEYWORDS) {
            if (c.hasKeyword(k)) {
                return true;
            }
        }
        for (final forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
            if (st.checkMode(forge.game.staticability.StaticAbilityMode.AlternativeCost)) {
                return true;
            }
        }
        return false;
    }

    /** The slot holding this activator's entry, else an empty one, else slot 0 (two players). */
    private static int azAbilSlot(Object[][] slots, Player activator) {
        for (int i = 0; i < slots.length; i++) {
            if (slots[i] != null && slots[i][0] == activator) {
                return i;
            }
        }
        for (int i = 0; i < slots.length; i++) {
            if (slots[i] == null) {
                return i;
            }
        }
        return 0;
    }

    /** The per-decision half: Forge's own filter over the cached candidates, then the caller's
     *  unhidden-alt-cost removal -- exactly the two steps the uncached path runs after the build. */
    private static List<SpellAbility> azFilterCached(Player activator, List<SpellAbility> candidates,
            com.google.common.collect.Multimap<SpellAbility, SpellAbility> alt) {
        WalkCensus.table("enumeration: candidates filtered by Forge (lists built fresh, or no legal set)", candidates.size());
        // enumeration skips mana and land abilities right after this filter, so they are not filtered
        final List<SpellAbility> possible = new ArrayList<>(candidates.size());
        for (final SpellAbility sa : candidates) {
            if (!sa.isManaAbility() && !sa.isLandAbility()) {
                possible.add(sa);
            }
        }
        Card.azFilterPlayable(possible, activator, false);
        for (final SpellAbility sa : alt.keySet()) {
            if (possible.contains(sa)) {
                possible.removeAll(alt.get(sa));
            }
        }
        return possible;
    }

    /** ComputerUtilAbility.getSpellAbilities' loop body for ONE card, verbatim. */
    private static List<SpellAbility> azPossibleFor(Card c, Player activator) {
        final com.google.common.collect.Multimap<SpellAbility, SpellAbility> unhiddenAltCost =
                com.google.common.collect.ArrayListMultimap.create();
        final List<SpellAbility> possible = c.getAllPossibleAbilities(activator, false, unhiddenAltCost);
        for (final SpellAbility sa : unhiddenAltCost.keySet()) {
            if (possible.contains(sa)) {
                possible.removeAll(unhiddenAltCost.get(sa));
            }
        }
        return possible;
    }

    private static String azAbilDesc(SpellAbility sa) {
        return sa + " #" + (sa.getHostCard() == null ? -1 : sa.getHostCard().getId())
                + " spell=" + sa.isSpell() + " api=" + sa.getApi()
                + " cost=" + (sa.getPayCosts() == null ? "" : sa.getPayCosts().toSimpleString());
    }

    /** Audit only: the inputs as they stood when an entry was stored. */
    private static String azAbilNote(Card c) {
        return "zone=" + c.getZone() + " state=" + c.getCurrentStateName() + " faceDown=" + c.isFaceDown()
                + " inPlay=" + c.isInPlay() + " turn=" + c.getGame().getPhaseHandler().getTurn()
                + " phase=" + c.getGame().getPhaseHandler().getPhase()
                + " obj=" + System.identityHashCode(c) + " state@" + System.identityHashCode(c.getCurrentState())
                + " nSA=" + c.getCurrentState().getSpellAbilities().size();
    }

    private static void azAuditAbilityList(Card c, List<SpellAbility> cached, List<SpellAbility> fresh,
                                           String storedNote) {
        AZ_ABIL_AUDITED.incrementAndGet();
        boolean stale = cached.size() != fresh.size();
        for (int i = 0; !stale && i < cached.size(); i++) {
            final SpellAbility a = cached.get(i);
            final SpellAbility b = fresh.get(i);
            if (a == b) {
                continue;
            }
            if (azAbilDesc(a).equals(azAbilDesc(b))) {
                if (AZ_ABIL_ORPHAN.incrementAndGet() <= 10) {
                    System.out.println("[abilitycacheaudit] ORPHAN " + c + ": same ability, different "
                            + "object: " + azAbilDesc(a) + " (alt-cost copy=" + a.isAlternativeCost(null) + ")");
                }
            } else {
                stale = true;
            }
        }
        if (stale && AZ_ABIL_STALE.incrementAndGet() <= 10) {
            System.out.println("[abilitycacheaudit] STALE " + c + " cached=" + cached.size()
                    + " fresh=" + fresh.size() + "\n      stored: " + storedNote
                    + "\n      now:    " + azAbilNote(c));
            for (int i = 0; i < Math.max(cached.size(), fresh.size()); i++) {
                System.out.println("    " + i + ": " + (i < cached.size() ? azAbilDesc(cached.get(i)) : "-")
                        + "   |   " + (i < fresh.size() ? azAbilDesc(fresh.get(i)) : "-"));
            }
        }
    }

    /**
     * Full castability on the Forge game thread (canPayCost is safe before waitForChoice).
     *
     * Deliberately does NOT call {@link ComputerUtilMana#hasEnoughManaSourcesToCast}, unlike
     * {@link #isCastableNowCore}: that runs {@code payManaCost(..., checkPlayable=false)} and the
     * {@code ComputerUtilCost.canPayCost} below runs the SAME solver with {@code
     * checkPlayable=true} -- strictly stricter, so the pre-filter can only ever reject a subset of
     * what canPayCost rejects. Running both solved every candidate's mana twice, for one predicate.
     * Verify with
     * -Daz.legalaudit=1 (logs any old-vs-new divergence) after touching either side.
     */
    /**
     * Each registered item's castability now is MAINTAINED on its
     * LegalSide ({@code pay}); the decision reads it, and only marked items run the chain (azCastableChain). It replaces
     * the payability cache's fingerprint walk of both players' zones. -Daz.dpayaudit runs the chain beside every read.
     */
    static final boolean AZ_DPAY_AUDIT = AzFlags.on("dpayaudit");
    /**
     * -Daz.trace=idhashprobe (verification only): N throwaway identity hashes per enumeration, which shift every identity hash
     * the JVM hands out afterwards and change nothing else. Play must not depend on identity hashes, so a run with it
     * must equal a run without it; a difference is code that keys or orders on identity.
     */
    static final int AZ_IDHASH_PROBE = AzFlags.on("idhashprobe") ? 16 : 0;
    static final java.util.concurrent.atomic.AtomicLong AZ_DPAY_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_DPAY_WRONG = new java.util.concurrent.atomic.AtomicLong(),
            AZ_DPAY_UNREGISTERED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_DPAY_TGT_CHECKED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_DPAY_CROSSED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.Map<String, java.util.concurrent.atomic.LongAdder> AZ_DPAY_MARKS = new java.util.concurrent.ConcurrentHashMap<>();
    /** The static modes that raise, reduce or set a cost: present anywhere, every item's cost can move. */
    private static final int[] AZ_COST_STATICS = azStaticModes("RaiseCost", "ReduceCost", "SetCost", "AlternativeCost",
            "OptionalCost");

    private static final forge.game.staticability.StaticAbilityMode[] AZ_COST_MODES;

    static {
        AZ_COST_MODES = new forge.game.staticability.StaticAbilityMode[AZ_COST_STATICS.length];
        for (int i = 0; i < AZ_COST_STATICS.length; i++) {
            AZ_COST_MODES[i] = forge.game.staticability.StaticAbilityMode.values()[AZ_COST_STATICS[i]];
        }
    }

    private static int[] azStaticModes(String... names) {
        final java.util.List<Integer> out = new java.util.ArrayList<>();
        for (final String n : names) {
            for (final forge.game.staticability.StaticAbilityMode m : forge.game.staticability.StaticAbilityMode.values()) {
                if (m.name().equals(n)) {
                    out.add(m.ordinal());
                }
            }
        }
        final int[] a = new int[out.size()];
        for (int i = 0; i < a.length; i++) {
            a[i] = out.get(i);
        }
        return a;
    }

    private static void azPayMark(LegalSide s, SpellAbility sa, String why) {
        s.payOf(sa).mark(sa);
        AZ_DPAY_MARKS.computeIfAbsent(why, k -> new java.util.concurrent.atomic.LongAdder()).increment();
    }

    private static void azPayMarkAll(LegalSide s, java.util.Collection<SpellAbility> items, String why) {
        if (items.isEmpty()) {
            return;
        }
        for (final SpellAbility sa : items) {
            s.payOf(sa).mark(sa);
        }
        AZ_DPAY_MARKS.computeIfAbsent(why, k -> new java.util.concurrent.atomic.LongAdder()).add(items.size());
    }

    /** The decision's read: the deltas since the last read become marks, then the marked items are recomputed. */
    private static java.util.Map<SpellAbility, Boolean> azPayRead(Game game, Player player, LegalSide side, PayCtx x) {
        side.payCtx = x;
        // the chain asks Forge's playability, which reads the window; the legal set reads it per question instead
        final boolean open = player.canCastSorcery();
        final boolean flash = azFlashActive(game);
        if (open && !side.payClosed.isEmpty()) {
            azPayMarkAll(side, new java.util.ArrayList<>(side.payClosed), "computed while the window was closed");
            side.payClosed.clear();
        }
        // cards and life, for every side: a delta is drained once per game
        final Deltas.Sink sink = Deltas.sink(game, Deltas.PAY);
        final boolean[] anyCard = {false};
        final java.util.Set<Integer> changedIds = new java.util.HashSet<>();
        sink.drainCards((id, k) -> {
            anyCard[0] = true;
            changedIds.add(id);
        });
        final java.util.Set<Integer> lifeOf = new java.util.HashSet<>();
        sink.drainPlayers((pid, k) -> {
            if ((k & Deltas.LIFE) != 0L) {
                lifeOf.add(pid);
            }
        });
        final boolean gameMoved = sink.drainGame() != 0L;
        if (gameMoved && game.azLegalSet instanceof LegalSet gs) {
            for (final LegalSide sd : gs.side.values()) {
                sd.payGameMoved = true;   // drained once per game: each side keeps its own flag
            }
        }
        if ((anyCard[0] || !lifeOf.isEmpty()) && game.azLegalSet instanceof LegalSet ls) {
            for (final java.util.Map.Entry<Integer, LegalSide> e : ls.side.entrySet()) {
                if (anyCard[0]) {
                    azPayMarkAll(e.getValue(), e.getValue().payBoard, "additional costs reading other cards: a card delta");
                    e.getValue().payCardsMoved = true;   // the sink is drained once per game: each side keeps its own flag
                    for (final int cid : e.getValue().payCostIds) {
                        if (changedIds.contains(cid)) {
                            e.getValue().payCostCarrierMoved = true;
                        }
                    }
                }
                if (lifeOf.contains(e.getKey())) {
                    azPayMarkAll(e.getValue(), e.getValue().payLife, "life payment: a life delta");
                    // *** A SOURCE THAT COSTS LIFE IS SPENDABLE ONLY DOWN TO THE PAYER'S LAST LIFE. *** Mana Confluence
                    // and the pain lands feed every cost, not only those with a life part: when the player's life moves,
                    // what they can pay moves with it. Unmarked, a Bile Blight judged payable at 4 life stayed "payable"
                    // after combat left 1, and Forge's payer, handed it, paid life it could not and failed.
                    final Player lp = game.getPlayer(e.getKey());
                    if (lp != null && ManaPlans.hasLifeSource(lp)) {
                        azPayMarkAll(e.getValue(), new java.util.ArrayList<>(e.getValue().payItems),
                                "life moved and a mana source costs life");
                    }
                }
                if (!lifeOf.isEmpty()) {
                    e.getValue().payLifeMoved = true;
                }
            }
        }
        // a raise or reduction elsewhere (a carrier the zone index lists, read current -- never the conservative count,
        // which says "maybe" whenever the index has deltas pending): every item is marked when a carrier arrives, leaves
        // or changes, and -- only for a carrier whose amount or condition counts something -- on a card, life or phase
        // change. A fixed tax (Thalia) moves nothing between its arrival and its departure.
        final int[][] cids = new int[1][];
        final int costReads = azActiveCarriers(game, AZ_COST_MODES, cids);
        final int[] costIds = cids[0];
        if (!java.util.Arrays.equals(costIds, side.payCostIds) || side.payCostCarrierMoved) {
            azPayMarkAll(side, side.payItems, "cost-changing statics: a carrier arrived, left or changed");
        } else if ((costReads & AZ_READS_CARDS) != 0 && (side.payCardsMoved || side.payLifeMoved)
                || (costReads & (AZ_READS_TURN | AZ_READS_PHASE)) != 0 && side.payGameMoved) {
            azPayMarkAll(side, side.payItems, "cost-changing statics that count or have a condition: it moved");
        }
        side.payCostIds = costIds;
        side.payCostCarrierMoved = false;
        side.payLifeMoved = false;
        side.payGameMoved = false;
        azPayMarkAll(side, side.payEvery, "every question: its class");
        // targets: each targeted item's maintained target sets, advanced by the change log
        for (final SpellAbility sa : side.payTargeted) {
            AZ_DPAY_TGT_CHECKED.incrementAndGet();
            sa.setActivatingPlayer(player);
            final boolean now = Targets.fullyTargetable(sa);
            final Boolean was = side.payTgtWas.get(sa);
            if (was == null || was != now) {
                azPayMark(side, sa, "its targets changed");
            }
        }
        // mana: the Hall counts' supply per subset against each indexed item's need
        final Object[] hs = ManaTable.hallState(player);
        final int[] pool = ManaPlans.poolCounts(player);
        final boolean expr = hs != null && (Integer) hs[1] == 0 && !(Boolean) hs[2];
        final long ver = hs == null ? Long.MIN_VALUE + 1 : (Long) hs[3];
        int[] t = null;
        if (expr) {
            final int[] n = (int[]) hs[0];
            t = new int[64];
            for (int sub = 1; sub < 64; sub++) {
                int v = n[sub];
                for (int c = 0; c < 6; c++) {
                    if ((sub & (1 << c)) != 0) {
                        v += pool[c];
                    }
                }
                t[sub] = v;
            }
        }
        // *** THE POOL IS PART OF EVERY ITEM'S SUPPLY. *** Unexpressed counts leave t null on both sides, so t's equality
        // says nothing about the pool there; and a payMana item is never in t. Floating mana spent without a source
        // changing would otherwise leave a cast offered that nothing can pay.
        final boolean poolMoved = !java.util.Arrays.equals(pool, side.payPool);
        if (!expr || !side.payExpr || side.payT == null) {
            if (hs == null || ver != side.payVer || expr != side.payExpr || !java.util.Arrays.equals(t, side.payT)
                    || poolMoved) {
                azPayMarkAll(side, side.payMana, "mana: a source, the pool or the counts' reach changed");
                azPayMarkAll(side, new java.util.ArrayList<>(side.payKeys.keySet()), "mana: the counts' reach changed");
            }
        } else {
            if (ver != side.payVer || poolMoved) {
                azPayMarkAll(side, side.payMana, "mana: a source or the pool changed (item not expressed by the counts)");
            }
            for (int sub = 1; sub < 64; sub++) {
                final int was = side.payT[sub];
                final int now = t[sub];
                if (was == now || side.payIdx[sub] == null) {
                    continue;
                }
                // an item whose need on this subset lies in (min, max] changes side of it; no other item does
                final int delta = now < was ? 1 : -1;
                for (final java.util.Set<SpellAbility> items
                        : side.payIdx[sub].subMap(Math.min(was, now), false, Math.max(was, now), true).values()) {
                    for (final SpellAbility sa : items) {
                        final int[] v = side.payViol.get(sa);
                        if (v != null) {
                            v[0] += delta;
                            AZ_DPAY_CROSSED.incrementAndGet();
                        } else {
                            azPayMark(side, sa, "mana: a need crossed by the supply");
                        }
                    }
                }
            }
        }
        // a planner-legal plan or an untap step reads the exact sources, the untappers and the pool: every item is marked
        // when any of them can have moved -- a card delta, the player's sources, the pool -- not at every question
        if ((x.planLegal || !x.untappers.isEmpty())
                && (side.payCardsMoved || ver != side.payVer || !java.util.Arrays.equals(pool, side.payPool)
                || x.planLegal != side.payPlanLegal || x.untappers.size() != side.payUntappers)) {
            azPayMarkAll(side, side.payItems, "planner-legal or untap-step sources: a card, source or pool change");
        }
        side.payCardsMoved = false;
        side.payPool = pool;
        side.payPlanLegal = x.planLegal;
        side.payUntappers = x.untappers.size();
        side.payT = t;
        side.payVer = ver;
        side.payExpr = expr;
        side.payReadOpen = open;
        side.payNow = side.pay.read();
        side.paySNow = open || flash ? side.payS.read() : java.util.Map.of();
        return side.payNow;
    }

    /** A marked item's castability now; its classes and index entries are taken again from its cost as it is now. */
    private static Boolean azPayCompute(LegalSide side, SpellAbility sa, Player p) {
        azPayUnindex(side, sa);
        final PayCtx x = side.payCtx;
        x.exact = false;
        // the chain's first step sets the activating player, which the cost due (a reduction for "you") reads: the
        // classification comes after it
        final boolean cheap = isCastableNowCheap(p, sa);
        azPayClassify(side, sa, p);
        final int[] k = side.payKeys.get(sa);
        // an untap step or a planner-legal plan pays beyond the counts: with such sources the whole chain answers
        final boolean split = k != null && side.payExpr && side.payT != null && !side.payEvery.contains(sa)
                && x.untappers.isEmpty() && !x.planLegal
                && p.getController() instanceof ExternalController ec && !ec.useForgeAiDelegate();
        final boolean v;
        if (split) {
            v = cheap && azCastableRest(p, sa);
            int viol = 0;
            for (int sub = 1; sub < 64; sub++) {
                if (k[sub] > side.payT[sub]) {
                    viol++;
                }
            }
            side.paySplit.add(sa);
            side.payViol.put(sa, new int[]{viol});
        } else {
            v = azCastableChain(p.getGame(), p, sa, x);
            if (x.exact) {
                azPayEvery(side, sa, "castable through a plan or an untap step");
            }
        }
        return v ? Boolean.TRUE : null;
    }

    /**
     * The chain without its mana part and its playability (asked first, by the caller), for a split item: the additional costs, the own-exile
     * check, an ability untapping its own untapped host. For a player the counts express there is no planner-legal or
     * untap-step source and no source that sacrifices itself, so the rest of the chain is exactly the mana's answer.
     */
    private static boolean azCastableRest(Player player, SpellAbility sa) {
        try {
            return forge.game.cost.CostPayment.canPayAdditionalCosts(sa.getPayCosts(), sa, false, player)
                    && ownExileLeavesEnough(sa, player) && !untapsItselfWhileUntapped(sa);
        } catch (Throwable t) {
            Failures.fail("LegalMoves.azCastableRest", t);
            return false;
        }
    }

    /** The decision's answer for a registered item: its maintained value, and for a split item no mana violation. */
    private static boolean azPayCastable(LegalSide side, java.util.Map<SpellAbility, Boolean> now, SpellAbility sa) {
        if (side.sorcery.contains(sa)) {
            // closed: only a spell, under a cast-with-flash static (paySNow is read only then)
            if (!side.paySNow.containsKey(sa) || !side.payReadOpen && !sa.isSpell()) {
                return false;
            }
        } else if (!now.containsKey(sa)) {
            return false;
        }
        final int[] v = side.paySplit.contains(sa) ? side.payViol.get(sa) : null;
        return v == null || v[0] == 0;
    }

    private static void azPayUnindex(LegalSide side, SpellAbility sa) {
        side.paySplit.remove(sa);
        side.payViol.remove(sa);
        side.payEvery.remove(sa);
        side.payWhyEvery.remove(sa);
        side.payBoard.remove(sa);
        side.payLife.remove(sa);
        side.payTargeted.remove(sa);
        side.payMana.remove(sa);
        side.payTgtWas.remove(sa);
        final int[] k = side.payKeys.remove(sa);
        if (k != null) {
            for (int sub = 1; sub < 64; sub++) {
                if (k[sub] > 0 && side.payIdx[sub] != null) {
                    final java.util.Set<SpellAbility> at = side.payIdx[sub].get(k[sub]);
                    if (at != null) {
                        at.remove(sa);
                        if (at.isEmpty()) {
                            side.payIdx[sub].remove(k[sub]);
                        }
                    }
                }
            }
        }
    }

    private static void azPayEvery(LegalSide side, SpellAbility sa, String why) {
        side.payEvery.add(sa);
        side.payWhyEvery.put(sa, why);
    }

    /** Which deltas can change the item's castability, read from its cost as it is now. */
    private static void azPayClassify(LegalSide side, SpellAbility sa, Player p) {
        boolean targeted = false;
        for (SpellAbility sub = sa; sub != null; sub = sub.getSubAbility()) {
            targeted |= sub.usesTargeting();
        }
        if (targeted) {
            // an item Forge's playability refuses is recomputed by its own timing marks, and its targets read then:
            // only a playable item's targets are watched between its recomputes
            if (sa.canPlay()) {
                side.payTargeted.add(sa);
                side.payTgtWas.put(sa, Targets.fullyTargetable(sa));
            }
        }
        final forge.game.cost.Cost cost = sa.getPayCosts();
        if (cost == null) {
            return;
        }
        if (cost.hasXInAnyCostPart()) {
            azPayEvery(side, sa, "X cost");
        }
        boolean board = ManaPlans.tapPays(sa) || ManaPlans.delves(sa);
        final Card host = sa.getHostCard();
        if (host != null && (host.hasKeyword(forge.game.keyword.Keyword.AFFINITY) || host.hasKeyword(forge.game.keyword.Keyword.CONVOKE)
                || host.hasKeyword(forge.game.keyword.Keyword.DELVE) || host.hasKeyword(forge.game.keyword.Keyword.IMPROVISE))) {
            board = true;
        }
        // its own card's raise or reduction (Blasphemous Act counting creatures) works from the hand, where no zone index
        // lists it as a carrier: what it counts is card state, so a card delta marks the item
        if (host != null) {
            for (final forge.game.staticability.StaticAbility st : host.getStaticAbilities()) {
                for (final int mode : AZ_COST_STATICS) {
                    if (st.checkMode(forge.game.staticability.StaticAbilityMode.values()[mode])) {
                        board = true;
                    }
                }
            }
        }
        for (final forge.game.cost.CostPart part : cost.getCostParts()) {
            if (part instanceof forge.game.cost.CostPartMana || part instanceof forge.game.cost.CostTap
                    || part instanceof forge.game.cost.CostUntap) {
                continue;   // the mana is below; tapping or untapping the host reads the host (its own marks)
            }
            if (part instanceof forge.game.cost.CostPayLife) {
                side.payLife.add(sa);
                continue;
            }
            if (part.payCostFromSource()) {
                continue;   // the host's own counters or the host itself: its own marks
            }
            if (part instanceof forge.game.cost.CostSacrifice || part instanceof forge.game.cost.CostExile
                    || part instanceof forge.game.cost.CostDiscard || part instanceof forge.game.cost.CostReturn
                    || part instanceof forge.game.cost.CostTapType || part instanceof forge.game.cost.CostUntapType
                    || part instanceof forge.game.cost.CostReveal || part instanceof forge.game.cost.CostExiledMoveToGrave
                    || part instanceof forge.game.cost.CostPutCardToLib || part instanceof forge.game.cost.CostRemoveAnyCounter
                    || part instanceof forge.game.cost.CostRemoveCounter || part instanceof forge.game.cost.CostPutCounter) {
                board = true;
                continue;
            }
            azPayEvery(side, sa, "cost " + part.getClass().getSimpleName());
        }
        if (board) {
            side.payBoard.add(sa);
        }
        if (!cost.hasManaCost()) {
            return;
        }
        final ManaPlans.Requirement r = ManaPlans.requirementDue(sa, p);
        // indexed only where the planner itself answers (planKey non-null) and the counts say what it would: a restricted
        // SOURCE is a bundle, which the counts never express, so the key's per-source restriction part is empty for every
        // player the index serves (no battlefield read here). *** A SPELL'S OWN SPENDING RESTRICTION IS NEVER INDEXED. ***
        // The planner models it by filtering the sources (ManaPlans.allowedBySpell); the counts are every source's, so
        // Myr Superion's "only mana produced by creatures" would read two lands as its {2}.
        if (r == null || r.unsupported || r.xShards > 0 || !r.twoOr.isEmpty() || !r.phyrexian.isEmpty()
                || ManaPlans.tapPays(sa) || ManaPlans.delves(sa) || sa.hasParam("ManaRestriction")
                || !ManaPlans.restrictionModelled(sa, p)) {
            side.payMana.add(sa);
            if (r != null && !r.phyrexian.isEmpty()) {
                side.payLife.add(sa);
            }
            return;
        }
        // an ability that taps its own host is paid without that host's unit
        final int without = cost.hasTapCost() && host != null ? ManaTable.hostUnit(p, host) : 0;
        final int[] k = new int[64];
        for (int sub = 1; sub < 64; sub++) {
            final int d = ManaHall.demand(r, sub);
            if (d > 0) {
                k[sub] = d + ((without & sub) != 0 ? 1 : 0);
                if (side.payIdx[sub] == null) {
                    side.payIdx[sub] = new java.util.TreeMap<>();
                }
                side.payIdx[sub].computeIfAbsent(k[sub], q -> azIdSet()).add(sa);
            }
        }
        side.payKeys.put(sa, k);
    }

    /** Diagnostic (audit only): a split item's stored count against a fresh count on the supply now, and its needs. */
    private static String azPayWhy(LegalSide side, SpellAbility sa, Player player) {
        final int[] k = side.payKeys.get(sa);
        final int[] v = side.payViol.get(sa);
        if (k == null) {
            return "";
        }
        final Object[] hs = ManaTable.hallState(player);
        final int[] pool = ManaPlans.poolCounts(player);
        final StringBuilder b = new StringBuilder(" | stored violations " + (v == null ? "-" : v[0]) + ", expr " + side.payExpr
                + (hs == null ? ", no hall state" : ", complex " + hs[1] + ", outlets " + hs[2]));
        if (hs != null) {
            final int[] n = (int[]) hs[0];
            int fresh = 0;
            final StringBuilder bad = new StringBuilder();
            for (int sub = 1; sub < 64; sub++) {
                int t = n[sub];
                for (int c = 0; c < 6; c++) {
                    if ((sub & (1 << c)) != 0) {
                        t += pool[c];
                    }
                }
                if (k[sub] > t) {
                    fresh++;
                    if (bad.length() < 120) {
                        bad.append(sub).append(':').append(k[sub]).append('>').append(t).append(" (was ")
                                .append(side.payT == null ? "-" : String.valueOf(side.payT[sub])).append(") ");
                    }
                }
            }
            b.append(", fresh violations ").append(fresh).append(' ').append(bad);
        }
        return b.toString();
    }

    /** Diagnostic: the classes an item is in. */
    private static String azPayClasses(LegalSide side, SpellAbility sa) {
        return (side.payEvery.contains(sa) ? "every(" + side.payWhyEvery.get(sa) + ") " : "")
                + (side.payBoard.contains(sa) ? "board " : "") + (side.payLife.contains(sa) ? "life " : "")
                + (side.payTargeted.contains(sa) ? "targeted " : "") + (side.payMana.contains(sa) ? "mana-whole " : "")
                + (side.payKeys.containsKey(sa) ? "indexed" : "");
    }

    static String azPayReport() {
        return String.format("CASTABLE NOW: %,d unregistered candidates ran the chain, %,d targeted items "
                        + "re-checked through their target sets, %,d mana crossings moved a split item's count (no "
                        + "recompute) | marks by reason: %s%s", AZ_DPAY_UNREGISTERED.get(),
                AZ_DPAY_TGT_CHECKED.get(), AZ_DPAY_CROSSED.get(), AZ_DPAY_MARKS.entrySet().stream()
                        .sorted((p, q) -> Long.compare(q.getValue().sum(), p.getValue().sum()))
                        .map(e -> e.getKey() + "=" + e.getValue().sum()).collect(java.util.stream.Collectors.joining(", ")),
                AZ_DPAY_AUDIT ? String.format(" | audit (-Daz.dpayaudit): %,d reads compared with the chain, %,d WRONG "
                        + "(MUST be 0)", AZ_DPAY_AUDITED.get(), AZ_DPAY_WRONG.get()) : "");
    }

    /** What one candidate's castability reads beyond itself, read once per decision. */
    private static final class PayCtx {
        final List<SpellAbility> untappers;
        final List<ManaPlans.Source> payable;
        final boolean planLegal;
        final boolean audit;
        List<ManaPlans.Source> sacPayable;
        /** Set by a castable answer that came through a planner plan or an untap step: it reads the exact sources. */
        boolean exact;

        PayCtx(List<SpellAbility> untappers, List<ManaPlans.Source> payable, boolean planLegal,
               List<ManaPlans.Source> sacPayable, boolean audit) {
            this.untappers = untappers;
            this.payable = payable;
            this.planLegal = planLegal;
            this.sacPayable = sacPayable;
            this.audit = audit;
        }
    }

    /**
     * One candidate's castability now: the whole per-candidate chain -- Forge's playability and the targets, payability
     * (the planner for our seat), no payment by a lone sacrificed source, the planner's and the untap step's plans for
     * what Forge's check refuses, an ability that untaps its own untapped host. UntapRamp's per-ability plan is set here.
     */
    private static boolean azCastableChain(Game game, Player player, SpellAbility sa, PayCtx x) {
        boolean castable = isCastableNowForEnumeration(game, player, sa);
        if (x.audit) {
            // A/B guard for the dropped hasEnoughManaSourcesToCast pre-filter (see
            // isCastableNowForEnumeration): recompute the OLD predicate and shout on any
            // divergence. Move-ids are positional, so a legal-set change silently remaps every
            // move in the tree -- this must log zero mismatches over a full game before the
            // fast path is trusted.
            boolean old = isCastableNowCore(player, sa) && canPayCostSafely(sa, player);
            long n = AUDIT_CHECKED.incrementAndGet();
            if (old != castable) {
                System.out.println("[legalaudit] MISMATCH old=" + old + " new=" + castable
                        + " sa=" + sa + " card="
                        + (sa.getHostCard() == null ? "?" : sa.getHostCard().getName()));
                AUDIT_MISMATCHES.incrementAndGet();
            }
            // Periodic heartbeat: "0 mismatches" is only evidence if the audit demonstrably ran.
            if (n % 20000 == 0) {
                System.out.println("[legalaudit] checked=" + n
                        + " mismatches=" + AUDIT_MISMATCHES.get());
            }
        }
        if (castable && ExternalController.livePlayer(player)) {
            // a spell payable only by sacrificing a mana source with no land tapped is not offered (ManaPlans)
            if (x.sacPayable == null) {
                x.sacPayable = ManaPlans.payableSourcesAtRest(player);
            }
            if (ManaPlans.onlySacAlone(x.sacPayable, sa, player)) {
                castable = false;
            }
        }
        boolean viaPlan = false;
        final boolean tracedSa = UntapRamp.tracedHost(player, sa);
        if (tracedSa) {
            UntapRamp.traceEnum(player, sa + ": Forge check " + castable + ", cheap " + isCastableNowCheap(player, sa)
                    + ", misjudged sources " + x.planLegal + ", payable " + ManaPlans.describeSources(x.payable)
                    + ", pool " + player.getManaPool().totalMana());
        }
        if (!castable && x.planLegal) {
            // *** LEGAL BY THE PLANNER. *** Forge's check undercounts some sources (Nykthos's devotion); a spell
            // the planner pays from the board as it is is legal, and its option carries the plan (UntapRamp).
            if (isCastableNowCheap(player, sa)
                    && forge.game.cost.CostPayment.canPayAdditionalCosts(sa.getPayCosts(), sa, false, player)
                    && UntapRamp.planLegal(player, sa, x.payable) != null) {
                castable = true;
                viaPlan = true;
                x.exact = true;
            }
            if (tracedSa) {
                UntapRamp.traceEnum(player, sa + ": planner legal " + viaPlan);
            }
        }
        if (castable) {
            UntapRamp.forget(sa);
            if (!viaPlan) {
                UntapRamp.unplan(sa);           // payable by Forge's check: no planner plan rides with it
            }
        } else if (!x.untappers.isEmpty()) {
            // *** LEGAL THROUGH AN UNTAP STEP. *** Forge's payment never untaps a land (it is not a mana ability), so a
            // spell payable only by tapping a land twice is legal here, and its option plays the step (UntapRamp).
            UntapRamp.forget(sa);
            if (isCastableNowCheap(player, sa)
                    && forge.game.cost.CostPayment.canPayAdditionalCosts(sa.getPayCosts(), sa, false, player)
                    && UntapRamp.step(player, sa, x.untappers) != null) {
                castable = true;
                x.exact = true;
                if (ExternalController.AZ_TRACE_CAST && !sa.isSpell()) {
                    final UntapRamp.Step st = UntapRamp.stepOf(sa);
                    System.out.println("  [untap-legal] " + sa + " sa@" + System.identityHashCode(sa) + " land "
                            + (st == null ? "?" : st.lands()) + " untapper " + (st == null ? "?" : st.untapper())
                            + LogTag.where(player.getGame()));
                }
            }
        }
        if (castable && untapsItselfWhileUntapped(sa)) {
            castable = false;
        }
        return castable;
    }

    private static boolean isCastableNowForEnumeration(Game game, Player player, SpellAbility sa) {
        if (!isCastableNowCheap(player, sa)) {
            return false;
        }
        return canPayCostSafely(sa, player);
    }

    /**
     * Payability is asked as a CAST, so the cost includes every static's raise and reduction. An effect's payment
     * ({@code canPayCost(.., effect=true)}) skips them: an ability under Oppressive Rays would be offered at its printed
     * cost, its real payment fail and leave the mana floating, nothing change, and the same option be offered and picked
     * again, decision after decision.
     */
    static boolean canPayCostSafely(SpellAbility sa, Player player) {
        try {
            // *** CONVOKE AND IMPROVISE ARE PAYMENT PLANS. *** The planner's plans tap creatures and artifacts to pay
            // (ManaPlans.withTapPay) and the plan picked is staged for Forge's convoke/improvise step
            // (chooseCardsForConvokeOrImprovise), so a spell is legal when mana alone pays OR a plan with taps does.
            // Forge's own check is asked as an effect payment here, which counts no tap, so it never claims a payment
            // the plans would not make.
            if (sa.isSpell() && ManaPlans.tapPays(sa)) {
                boolean pay = ComputerUtilCost.canPayCost(sa, player, true);
                // only where our plan pays: a seat handing its play to Forge's AI pays convoke Forge's way, which
                // cannot make a payment the taps alone make legal (its casts failed on copies, uncounted)
                final boolean ours = player.getController() instanceof ExternalController ec && ec.paysByPlans();
                if (!pay && ours && ManaPlans.tapPayLegal(sa, player)) {
                    pay = true;
                    TAP_PAY_LEGAL.incrementAndGet();
                }
                return pay && forge.game.cost.CostPayment.canPayAdditionalCosts(sa.getPayCosts(), sa, false, player)
                        && ownExileLeavesEnough(sa, player);
            }
            // our seat pays by the planner's plans, so the planner's answer IS whether the mana can be paid,
            // read from the player's maintained sources; Forge's check is asked only of a cost the planner cannot say
            // about (null). Where they disagree the planner is right for our seat: Forge leaves out what its own AI holds
            // back or what attacks, the planner counts what can be paid.
            if (player.getController() instanceof ExternalController ec0 && ec0.paysByPlans()) {
                final Boolean plan = ManaTable.hasPlan(sa, player);
                if (plan != null) {
                    if (ManaTable.AUDIT) {
                        ManaTable.auditLegality(sa, player, plan);
                    }
                    return plan && forge.game.cost.CostPayment.canPayAdditionalCosts(sa.getPayCosts(), sa, false, player)
                            && ownExileLeavesEnough(sa, player);
                }
            }
            // canPayCost's own two checks, with casting semantics. Not canPayCost(.., false): that also runs the AI's
            // judgement of whether it WANTS to pay (a coin flip on a planeswalker's last loyalty, among others),
            // which has no place in deciding what is legal.
            if (!(forge.ai.ComputerUtilMana.canPayManaCost(sa.getPayCosts(), sa, player, 0, false)
                    && forge.game.cost.CostPayment.canPayAdditionalCosts(sa.getPayCosts(), sa, false, player)
                    && ownExileLeavesEnough(sa, player))) {
                return false;
            }
            // our seat pays by the planner's plans: Forge's looser count (each source on its own) does not make a cast
            // legal that no plan pays
            if (player.getController() instanceof ExternalController ec && ec.paysByPlans()) {
                final Boolean has = ManaPlans.hasPlan(sa, player);
                if (has == Boolean.FALSE) {
                    NO_PLAN_REFUSED.incrementAndGet();
                    return false;
                }
                // *** NO PLAN, NO CAST. *** Our seat pays by the planner's plans; a cost it cannot say about is not made
                // legal by Forge's count (which ignores the life a source costs). Counted by card: each is a payment
                // mechanic to model. An X cost is the exception: its X is unannounced here and the X >= 1 rule decides
                // it from the planner's search over X.
                if (has == null && !XDecision.hasXCost(sa) && paysMana(sa)) {
                    noPlanUnknown(sa);
                    return false;
                }
            }
            return true;
        } catch (Throwable t) {
            Failures.fail("LegalMoves.canPayCostSafely", t);
            return false;
        }
    }

    /**
     * *** A SPELL CAST FROM THE GRAVEYARD IS NOT ONE OF ITS OWN GRAVEYARD COSTS. *** Skaab Ruinator, cast from the
     * graveyard, exiles three creature cards from it as it is cast; Forge's check counted Skaab itself, which is on the
     * stack by the time the cost is paid, and the cast failed with two left. Each exile-from-graveyard part of a spell
     * whose card is in the graveyard must be payable without that card.
     */
    static boolean ownExileLeavesEnough(SpellAbility sa, Player player) {
        final Card host = sa.getHostCard();
        if (!sa.isSpell() || host == null || !host.isInZone(ZoneType.Graveyard) || sa.getPayCosts() == null) {
            return true;
        }
        for (forge.game.cost.CostPart part : sa.getPayCosts().getCostParts()) {
            if (part instanceof forge.game.cost.CostExile ce && !ce.payCostFromSource()
                    && ce.getFrom().contains(ZoneType.Graveyard) && !"All".equals(ce.getAmount())) {
                final List<Card> valid = new ArrayList<>(forge.game.card.CardLists.getValidCards(
                        player.getCardsIn(ZoneType.Graveyard), ce.getType().split(";"), player, host, sa));
                valid.remove(host);
                if (valid.size() < ce.getAbilityAmount(sa)) {
                    OWN_EXILE_REFUSED.incrementAndGet();
                    return false;
                }
            }
        }
        return true;
    }

    static final java.util.concurrent.atomic.AtomicLong OWN_EXILE_REFUSED = new java.util.concurrent.atomic.AtomicLong();
    /** Casts Forge's check allowed and no plan pays (the planner seeing the whole board): not offered. */
    static final java.util.concurrent.atomic.AtomicLong NO_PLAN_REFUSED = new java.util.concurrent.atomic.AtomicLong();
    /** Casts refused because the planner could not say (a cost it does not model), by card: the mechanics to model. */
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLong> NO_PLAN_UNKNOWN =
            new java.util.concurrent.ConcurrentHashMap<>();

    /** The cost has mana to pay ({0} and no mana part do not): only then is the planner the authority on it. A fetch
     *  land's "{T}, Pay 1 life, Sacrifice", a loyalty ability and Ornithopter's {0} are judged by Forge's check of
     *  their other parts, above. */
    private static boolean paysMana(SpellAbility sa) {
        final forge.game.cost.Cost c = sa.getPayCosts();
        final forge.game.cost.CostPartMana m = c == null ? null : c.getCostMana();
        final forge.card.mana.ManaCost mc = m == null ? null : m.getMana();
        return mc != null && (mc.getCMC() > 0 || mc.countX() > 0);
    }

    static void noPlanUnknown(SpellAbility sa) {
        final String k = sa.getHostCard() == null ? "?" : sa.getHostCard().getName();
        NO_PLAN_UNKNOWN.computeIfAbsent(k, x -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
    }

    /** Everything in {@link #isCastableNowCore} except the redundant mana pre-solve. */
    private static boolean isCastableNowCheap(Player player, SpellAbility sa) {
        if (sa == null || !sa.canPlay()) {
            return false;
        }
        if (sa.isLandAbility()) {
            return true;
        }
        sa.setActivatingPlayer(player);
        if (!azCastRestrictionsOk(sa, player)) {
            return false;
        }
        if (XTargets.link(sa) != null) {
            return XTargets.targetable(sa, player);   // its targets are legal only at their own X
        }
        return Targets.fullyTargetable(sa);
    }

    /** Standalone castability for callers with no following canPayCost (see isSpellCastable). */
    private static boolean isCastableNowCore(Player player, SpellAbility sa) {
        if (!isCastableNowCheap(player, sa)) {
            return false;
        }
        if (sa.isLandAbility()) {
            return true;
        }
        return ComputerUtilMana.hasEnoughManaSourcesToCast(sa, player);
    }

    /** Convoke/improvise spells legal only through a plan that taps creatures or artifacts. */
    static final java.util.concurrent.atomic.AtomicLong TAP_PAY_LEGAL = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** NO UNTAPPING AN UNTAPPED PERMANENT. *** An activated ability whose whole effect is to untap its own permanent
     * (Basalt Monolith's "{3}: Untap"), offered while that permanent is untapped, does nothing -- and paid for by tapping
     * the permanent itself for mana it is a loop the policy can take forever (the game then hangs until its cap).
     * Recognised by the effect (Untap of its own card: Defined Self, or no Defined and no target, Forge's default;
     * nothing after it), never by name.
     */
    static boolean untapsItselfWhileUntapped(SpellAbility sa) {
        return sa.isActivatedAbility() && sa.getApi() == forge.game.ability.ApiType.Untap
                && (sa.hasParam("Defined") ? "Self".equals(sa.getParam("Defined")) : !sa.usesTargeting())
                && sa.getSubAbility() == null
                && sa.getHostCard() != null && !sa.getHostCard().isTapped();
    }

    private static void addUniqueSpell(List<SpellAbility> legal, Set<String> seen, SpellAbility sa) {
        String key = spellKey(sa);
        if (seen.add(key)) {
            legal.add(sa);
        }
    }

    private static String spellKey(SpellAbility sa) {
        Card host = sa.getHostCard();
        String hostId = host == null ? "?" : String.valueOf(host.getId());
        // a spell paid with optional costs (kicked) prints as the plain one: its costs keep it a separate play
        // (azCostVariants); a spell with none keeps its old key
        final StringBuilder opt = new StringBuilder();
        for (forge.game.spellability.OptionalCost c : sa.getOptionalCosts()) {
            opt.append('|').append(c.name());
        }
        return hostId + "|" + sa + opt;
    }
}
