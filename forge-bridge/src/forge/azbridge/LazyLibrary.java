package forge.azbridge;

import forge.game.zone.Zone;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * A game copy leaves each library unbuilt until something needs its cards.
 *
 * <p>A copy made for a lookahead (a combat rollout, an X line) mostly never looks at a library: the encoder reads our
 * library from the decklist and the opponent's from the estimate, and the engine's sweeps skip hidden zones where the
 * gates allow it. Building those cards is then pure allocation, and allocation is what the game threads are short of.
 * {@code Zone.azDefer} keeps the source cards instead; the first access that needs Card objects builds them exactly as
 * the eager copy would have, so a copy that does touch its library ends up identical.
 *
 * <p>The counters say how often a deferred library was built after all, and from where: the sites that force a build
 * are the ones worth teaching to answer without the cards.
 */
public final class LazyLibrary {

    /** -Daz.lazylibaudit: count the unbuilt library cards a sweep passed over that carry a static or replacement
     *  effect able to be live in a library (it reads each source card's traits, so it costs a sweep's worth). */
    public static final boolean AUDIT = AzFlags.on("lazylibaudit");
    private static final AtomicLong AUDIT_SKIPPED_LIVE = new AtomicLong();

    /**
     * THE RULE: a card in an unbuilt library contributes nothing to a static or replacement sweep. What such a card
     * could contribute is its own always-live ability -- a characteristic-defining P/T, a replacement effect with no
     * zone named -- and that only changes the card itself while nothing reads it: a card that leaves the library is
     * built first, and the sweeps see it from then on. The audit measures how often a skipped card carried one.
     */
    public static void auditSkipped(forge.game.Game game, boolean statics) {
        if (!AUDIT) {
            return;
        }
        for (final forge.game.player.Player p : game.getPlayers()) {
            final forge.game.zone.PlayerZone lib = p.getZone(forge.game.zone.ZoneType.Library);
            if (!lib.azPending()) {
                continue;
            }
            for (int i = 0; i < lib.size(); i++) {
                final forge.game.card.Card c = lib.azSourceAt(i);
                if (c != null && (statics ? !HiddenZoneGate.canSkipStaticsFor(game, c) || !c.getStaticCommandList().isEmpty()
                        : hasHiddenActiveReplacement(c))) {
                    AUDIT_SKIPPED_LIVE.incrementAndGet();
                }
            }
        }
    }

    private static final AtomicLong DEFERRED = new AtomicLong();
    private static final AtomicLong REALIZED = new AtomicLong();
    private static final AtomicLong SHUFFLED = new AtomicLong();
    private static final Map<String, LongAdder> SITES = new ConcurrentHashMap<>();
    private static final StackWalker WALKER = StackWalker.getInstance();

    private LazyLibrary() {
    }

    private static final AtomicLong CARDS = new AtomicLong();

    public static void deferred(int cards) {
        DEFERRED.incrementAndGet();
        CARDS.addAndGet(cards);
    }

    private static final AtomicLong STALE = new AtomicLong();

    /** A library was built after its source game had changed since the copy: the build read newer state than the
     *  copy's. Must stay zero; a copy that outlives its decision cannot defer. */
    public static void stale() {
        STALE.incrementAndGet();
    }

    private static final AtomicLong BUILT_ONE = new AtomicLong();

    /** One slot built (a single card, or one step of building the whole zone). */
    public static void builtOne() {
        BUILT_ONE.incrementAndGet();
    }

    /** For readers of ids and names only: the zone's cards, or an unbuilt zone's ids-and-names stand-ins. */
    public static Iterable<forge.game.card.Card> idsAndNames(Zone z) {
        final java.util.List<forge.game.card.Card> l = z.azIdsAndNames();
        return l != null ? l : z.getCards();
    }

    /** Can a replacement effect of this card be active while it sits in a Hand or Library? The test
     *  HiddenZoneGate's build applies: no active zone named counts as every zone. */
    public static boolean hasHiddenActiveReplacement(forge.game.card.Card c) {
        for (final forge.game.replacement.ReplacementEffect re : c.getReplacementEffects()) {
            final java.util.Set<forge.game.zone.ZoneType> z = re.getActiveZone();
            if (z == null || z.isEmpty() || z.contains(forge.game.zone.ZoneType.Hand)
                    || z.contains(forge.game.zone.ZoneType.Library)) {
                return true;
            }
        }
        return false;
    }

    /** Does any card in the game have this original name? Built cards, plus unbuilt library slots by their source. */
    public static boolean anyCardNamed(forge.game.Game game, String name) {
        for (final forge.game.card.Card c : game.azCardsInGameBuilt()) {
            if (name.equals(c.getOriginalState(forge.card.CardStateName.Original).getName())) {
                return true;
            }
        }
        for (final forge.game.player.Player p : game.getPlayers()) {
            final java.util.List<forge.game.card.Card> l = p.getZone(forge.game.zone.ZoneType.Library).azIdsAndNames();
            if (l != null) {
                for (final forge.game.card.Card c : l) {
                    if (name.equals(c.getOriginalState(forge.card.CardStateName.Original).getName())) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    public static void shuffledUnbuilt() {
        SHUFFLED.incrementAndGet();
    }

    /** A deferred zone is being built; records the first caller outside the zone and collection plumbing. */
    public static void realized(Zone z) {
        REALIZED.incrementAndGet();
        final String site = WALKER.walk(s -> s
                .map(f -> f.getClassName() + "." + f.getMethodName() + ":" + f.getLineNumber())
                .filter(f -> !f.startsWith("forge.azbridge.LazyLibrary") && !f.startsWith("forge.game.zone.")
                        && !f.startsWith("forge.game.player.Player.getCardsIn")
                        && !f.startsWith("forge.game.Game.getCardsIn") && !f.startsWith("forge.game.Game.forEachCardInGame")
                        && !f.startsWith("forge.game.Game.azForEachCardInGame")
                        && !f.startsWith("forge.util.") && !f.startsWith("java.") && !f.startsWith("com.google."))
                .limit(2).reduce((a, b) -> a + " <- " + b).orElse("?"));
        SITES.computeIfAbsent(site, k -> new LongAdder()).increment();
    }

    /** One line: deferred libraries, how many were built after all, and the top sites that built them. */
    public static String readout() {
        final long d = DEFERRED.get();
        if (d == 0) {
            return "";
        }
        return String.format("LAZY ABILITY VIEWS: %,d deferred, %,d built when read, %,d built under a frozen "
                        + "tracker (MUST be 0)%n", forge.game.spellability.SpellAbility.AZ_VIEW_DEFERRED.get(),
                forge.game.spellability.SpellAbility.AZ_VIEW_BUILT.get(),
                forge.game.spellability.SpellAbility.AZ_VIEW_FROZEN.get()) + readout0(d);
    }

    private static String readout0(final long d) {
        final StringBuilder sb = new StringBuilder(String.format(
                "LAZY LIBRARY: %,d deferred, %,d built after all (%.1f%%), %,d cards built of %,d deferred (%.1f%%), %,d shuffled unbuilt, %,d STALE%s; built whole from:",
                d, REALIZED.get(), 100.0 * REALIZED.get() / d, BUILT_ONE.get(), CARDS.get(),
                100.0 * BUILT_ONE.get() / Math.max(1, CARDS.get()), SHUFFLED.get(), STALE.get(),
                AUDIT ? String.format(", AUDIT: %,d skipped cards carried a live static/replacement",
                        AUDIT_SKIPPED_LIVE.get()) : ""));
        SITES.entrySet().stream()
                .sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum()))
                .limit(8)
                .forEach(e -> sb.append(String.format(" %s %,d;", e.getKey(), e.getValue().sum())));
        return sb.toString();
    }
}
