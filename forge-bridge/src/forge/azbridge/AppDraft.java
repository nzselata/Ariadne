package forge.azbridge;

import forge.deck.CardPool;
import forge.deck.Deck;
import forge.deck.DeckSection;
import forge.item.PaperCard;

import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Our drafter and deckbuilder for the bot seats of a draft FORGE hosts -- its own desktop or mobile app -- where Forge,
 * not DraftPlay, runs the draft and asks each bot for its picks ({@code LimitedPlayerAI.chooseCard}) and then its deck
 * ({@code LimitedPlayerAI.buildDeck}); both patched calls reach here through {@link DraftDecide}.
 *
 * <p>The nets are the draft loop's -- {@code the stack's drafter.bin}, and the factored builder {@code the stack's builder_spell.bin} (spells),
 * {@code the stack's builder_land.bin}, the lands by the limited mana solve ({@code the stack's mana_worth.tsv}) -- over its universe and card matrix ({@code the stack's draft_universe.bin},
 * the stack's draft_matrix.bin), read through the same card index and kept rows as the pilot
 * ({@link DraftPilot#prepareCardIndex}). They load on the first pick. {@link NetDrafter} and {@link NetBuilder} answer
 * exactly as in DraftPlay's pods, at {@code -Daz.drafttemp}.
 *
 * <p>*** ONE DRAFTER PER DRAFT, AND ONE PER THREAD. *** NetDrafter holds each seat's picks, pool and the cards it has
 * seen pass, so every draft starts from a fresh one: a bot asked to pick with an empty pool after it has already picked
 * is at the first pick of a new draft, and so is a pack from another set. The play server runs several drafts at once,
 * each on its own thread, and every pick of a draft (the bots' and the human's) is made on that draft's thread; so the
 * drafter is held per thread. A single shared drafter fed every concurrent draft's picks into the same seats: each
 * draft's bots chose from a mix of pools, and a resume replaying several drafts together overflowed a seat's pool.
 * The nets are loaded once and shared.
 *
 * <p>*** THE DECK CARRIES ITS POOL. *** Forge saves a finished draft's decks and plays them later, possibly in another
 * app session, so whatever a between-games board reads must live in the deck: the pool's unplayed cards are its
 * sideboard, and its name ({@code net-seat-N}, NetBuilder's) keeps the seat.
 */
final class AppDraft implements DraftDecide.Decider, DraftDecide.Builder {

    /** NetDrafter's per-seat state is sized up front; Forge's pods are smaller. */
    private static final int SEATS = 16;
    /** Our nets answer a Forge-hosted draft only when the app names a stack (-Daz.stack). */
    static boolean configured() {
        return Stack.on();
    }

    private volatile boolean loaded;
    private DraftNet net;
    private BuilderNet spellNet;
    private BuilderNet landNet;
    private float landLogSigma;
    private float landOffset;
    private float temperature;
    private Map<String, DraftUniverse> universes;
    /** This thread's builders, by set: a NetBuilder keeps scratch arrays, so two drafts never share one. */
    private final ThreadLocal<Map<String, NetBuilder>> builders = ThreadLocal.withInitial(HashMap::new);
    /** This thread's draft: its drafter and the set it drafts (see the class comment). */
    private static final class Draft {
        NetDrafter drafter;
        String set;
    }

    private final ThreadLocal<Draft> drafts = ThreadLocal.withInitial(Draft::new);


    /**
     * Loads every net on first use. A failure is thrown, never swallowed: a bot that quietly fell back to Forge's
     * drafter would let a human believe they had drafted against ours.
     *
     * <p>*** ONLY THE LOAD IS LOCKED. *** The play server runs many drafts at once, one per thread; a lock around the
     * picks, hints and builds would make every draft wait on all the others while cores sit idle. What two drafts
     * share is read-only once loaded (the nets, which take their scratch from the caller, and the universes); what
     * they write is per thread (the drafter and the builders).
     */
    private void load() {
        if (loaded) {
            return;
        }
        synchronized (this) {
            loadLocked();
        }
    }

    private void loadLocked() {
        if (loaded) {
            return;
        }
        try {
            DraftPilot.prepareCardIndex();
            final CardMatrix matrix = CardMatrix.load(Paths.get(Stack.need(Stack.DRAFT_MATRIX)));
            universes = DraftUniverse.loadAll(Paths.get(Stack.need(Stack.DRAFT_UNIVERSE)), matrix);
            net = DraftNetLoader.read(Stack.need(Stack.DRAFTER)).build();
            final String spellPath = Stack.need(Stack.BUILDER_SPELL);
            spellNet = BuilderNetLoader.read(spellPath).build();
            final BuilderNetLoader ll = BuilderNetLoader.read(Stack.need(Stack.BUILDER_LAND));
            landLogSigma = ll.landLogSigma();
            landOffset = ll.landOffset();
            landNet = ll.build();
            temperature = Float.parseFloat(Job.str("drafttemp", "0"));
            // The resolved settings, printed: a default-off switch is invisible in the bundle's properties.
            System.out.printf("APP DRAFT: drafter %s over %s, temperature %s; builder spells %s, land count net %s, lands by the mana solve %s, "
                            + "land count %s; build shape %s; between-games board %s%n", Stack.need(Stack.DRAFTER),
                    new java.util.TreeSet<>(universes.keySet()), temperature, spellPath,
                    Stack.need(Stack.BUILDER_LAND), NetBuilder.LIMITED_MANA_SOLVE,
                    NetBuilder.FIXED_LANDS > 0 ? "fixed at " + NetBuilder.FIXED_LANDS : "from the land net",
                    NetBuilder.SHAPE > 0 ? NetBuilder.SHAPE + " (the stack's buildshape, by rule)" : "off (the decode's deck)",
                    "OFF (a drafted deck plays every game of its match as built)");
            loaded = true;
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new IllegalStateException("could not load our draft agent: " + e, e);
        }
    }

    /** The set whose universe holds these cards (a booster's or a pool's), or null when none of ours does. */
    private String setOf(List<PaperCard> cards) {
        for (final PaperCard c : cards) {
            if (c != null && universes.containsKey(c.getEdition())) {
                return c.getEdition();
            }
        }
        return null;
    }

    @Override
    public PaperCard choose(int seat, List<PaperCard> pack, List<PaperCard> pool) {
        load();
        final String set = setOf(pack);
        if (set == null) {
            return null;                    // not a set our drafter learned: Forge picks
        }
        final Draft d = drafts.get();
        if (d.drafter == null || !set.equals(d.set) || (pool.isEmpty() && d.drafter.pickCount(seat) > 0)) {
            d.drafter = new NetDrafter(net, universes.get(set), SEATS, temperature, 0L);
            d.set = set;
        }
        return d.drafter.choose(seat, pack, pool);
    }

    /** The human's seat in the drafter's state: after every bot seat Forge has. */
    private static final int HUMAN = SEATS - 1;

    /** The human's pack scored for the human's seat (Hints); never a pick, so the seat's state is unchanged. */
    void humanPack(List<PaperCard> pack) {
        try {
            load();
            final String set = setOf(pack);
            final Draft d = drafts.get();
            if (set == null || d.drafter == null || !set.equals(d.set)) {
                return;                     // the bots pick first in every round, so their drafter is this draft's
            }
            Hints.setDraftScores(pack, d.drafter.peek(HUMAN, pack));
        } catch (RuntimeException e) {
            System.out.println("HINTS: draft scores failed: " + e);
        }
    }

    /** The human's pick from {@code pack}: the human's seat advances as a bot's does. */
    void humanPicked(List<PaperCard> pack, PaperCard pick) {
        if (!loaded) {
            return;
        }
        final String set = setOf(pack);
        final Draft d = drafts.get();
        if (set != null && d.drafter != null && set.equals(d.set)) {
            d.drafter.observe(HUMAN, pack, pick);
        }
    }

    private NetBuilder builderFor(String set) {
        return builders.get().computeIfAbsent(set, s -> new NetBuilder(spellNet, landNet, landLogSigma, landOffset,
                universes.get(s), temperature, 0L, null, 0));
    }

    @Override
    public Deck build(int seat, List<PaperCard> pool) {
        load();
        final String set = setOf(pool);
        if (set == null) {
            return null;
        }
        final Deck deck = builderFor(set).build(seat, pool);
        final CardPool rest = new CardPool();
        rest.addAllFlat(pool);
        for (final Map.Entry<PaperCard, Integer> e : deck.getMain()) {
            rest.remove(e.getKey(), e.getValue());   // a basic the builder added from outside the pool is not in it
        }
        deck.getOrCreate(DeckSection.Sideboard).addAll(rest);
        // The colour terms' counters since start, per build: a table that loads but is never applied (a name mismatch,
        // a pool with no good card) shows here as zeros, not as an error.
        System.out.printf("APP BUILD %s seat %d: colour terms so far: drafter picks %d (pack moved in %d, out %d); "
                        + "builder colour-dependent cards in %d, out %d%n", set, seat, NetDrafter.TERM_PICKS.get(),
                NetDrafter.TERM_PACK_IN.get(), NetDrafter.TERM_PACK_OUT.get(), NetBuilder.PAIR_IN.get(),
                NetBuilder.PAIR_OUT.get());
        return deck;
    }

}
