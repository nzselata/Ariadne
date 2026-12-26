package forge.azbridge;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import forge.item.PaperCard;

/**
 * One pod's eight seats, all drafting with the SAME net -- the self-play drafter.
 *
 * <p>Each seat carries the state a pick is conditioned on and which Forge does not track for us:
 * counts over the universe, the pick SEQUENCE (order, which a count vector throws away), recency,
 * and the passed-cards signal. All four are zero-init paths in the net, so failing to track any one
 * of them is SILENT -- it does not crash, it drafts slightly differently forever. That is the same
 * shape as the conditioning omissions that have cost this project real win rate, so the state is
 * updated in exactly one place ({@link #record}) and cross-checked against Forge's own pool.
 *
 * <p>*** THE SERVING CONTRACT IS COPIED FROM mtg_deckbuild.draft.DraftPicker, NOT INVENTED. ***
 * pack_counts are zeros and pack_limits are ONE (one physical copy is on offer now, whatever the
 * deck limit is); deck tokens are the OWNED cards only, since the trainer masks with
 * {@code deck_counts > 0}; the seen signal counts every card in every earlier pack minus the one
 * taken from it; and {@code picks_per_pack} is the running MAX pack size, because pack 1 pick 1 is
 * the largest pack a seat ever sees and a hard-coded 15 puts the pack boundary in the wrong place
 * on most sets.
 *
 * <p>*** TEMPERATURE IS NOT OPTIONAL FOR R-NaD. ***
 * At argmax every seat of a self-play pod drafts identically given the same cards, so a pod
 * produces no variation in DECISIONS -- only in which cards each seat happened to be passed. R-NaD
 * needs the behaviour distribution mu it actually sampled from, and an argmax policy has none worth
 * the name. {@link #lastMu} exposes the probability of the card actually taken, which is what
 * v-trace's importance ratio divides by.
 */
final class NetDrafter implements DraftDecide.Decider {
    private final DraftNet net;
    private final DraftUniverse universe;
    private final Seat[] seats;
    private final DraftNet.Scratch scratch;
    private final Random rng;
    private final float temperature;
    private final DraftCorpus corpus;      // null when not recording
    private final int pod;

    /**
     * The conditioning inputs that describe a HUMAN, held fixed for self-play.
     *
     * <p>skill/rank/event exist because the imitation corpus mixes players of very different
     * strength and two event formats, and the net models that bias rather than filtering it. A
     * cold-started self-play drafter has exactly one population -- itself -- so these are constants
     * and the modules that read them learn nothing. Pinned at the TOP setting rather than left
     * unset, because an unset conditioning path is not "neutral": it is a no-op that drafts at the
     * population average, and that distinction has misled this project before.
     */
    static final float SELFPLAY_SKILL = 1.0f;
    static final float SELFPLAY_RANK = 6.0f;         // mythic; slot 0 is BLANK, not worst
    static final float SELFPLAY_IS_TRADITIONAL = 0.0f;

    NetDrafter(DraftNet net, DraftUniverse universe, int nSeats, float temperature, long seed) {
        this(net, universe, nSeats, temperature, seed, null, -1);
    }

    NetDrafter(DraftNet net, DraftUniverse universe, int nSeats, float temperature, long seed,
               DraftCorpus corpus, int pod) {
        this.corpus = corpus;
        this.pod = pod;
        this.net = net;
        this.universe = universe;
        this.temperature = temperature;
        this.rng = new Random(seed);
        this.seats = new Seat[nSeats];
        for (int i = 0; i < nSeats; i++) {
            seats[i] = new Seat(universe.size(), universe.staticDim);
        }
        this.scratch = net.scratch(MAX_POOL, universe.size(), MAX_PACK, universe.size(), MAX_POOL);
        if (net.staticDim() != universe.staticDim) {
            throw new IllegalArgumentException("net was trained on " + net.staticDim()
                    + "-d card vectors, universe " + universe.code + " supplies "
                    + universe.staticDim + ". These are different card representations.");
        }
        loadColourTerms();
        // *** A DRAFTER WHOSE SYNERGY INPUT HAS MOVED NEEDS THE TABLE. *** Without it the input would be absent and the
        // net a different function from the one it trained as; a net at the zero init computes the same either way.
        this.synergy = net.hasSynergy() ? synergyFor(universe) : null;
        if (net.synergyMoved() && synergy == null) {
            throw new IllegalStateException("this drafter reads each candidate's synergy with its pool (syn_proj has moved "
                    + "from its zero init) and the stack has no " + Stack.PAIR_VALUES + " + " + Stack.PAIR_RATES);
        }
        // the curve inputs, the same way: a drafter whose cast_proj has moved needs the table
        this.castability = net.hasCastability() ? DraftCastability.forUniverse(universe) : null;
        if (net.castabilityMoved() && castability == null) {
            throw new IllegalStateException("this drafter reads each candidate's curve inputs (cast_proj has moved from its "
                    + "zero init) and the stack has no " + Stack.DRAFT_CASTABILITY);
        }
        // the play input, the same way: a drafter whose play_proj has moved needs the play tables
        this.playRate = net.hasPlay() ? DraftPlayRate.forUniverse(universe) : null;
        if (net.playInputMoved() && playRate == null) {
            throw new IllegalStateException("this drafter reads each candidate's chance of making the deck (play_proj has "
                    + "moved from its zero init) and the stack has no " + Stack.PLAY_ONCOLOUR + " + " + Stack.PLAY_DEPTH);
        }
        // the timing inputs, the same way: a drafter whose lateness_proj or seen_timing_proj has moved needs the table
        this.lateness = net.hasLateness() ? DraftLateness.forUniverse(universe) : null;
        if (net.latenessInputMoved() && lateness == null) {
            throw new IllegalStateException("this drafter reads how late its candidates and passed cards are going "
                    + "(lateness_proj / seen_timing_proj have moved from their zero init) and the stack has no "
                    + Stack.DRAFT_POSITION);
        }
    }

    /** Each card's usual pick in our pods (DraftLateness), or null when the net or stack has none. */
    private final DraftLateness lateness;
    /** Picks whose candidates were given the lateness input; picks whose passed cards were given their timing. */
    static final java.util.concurrent.atomic.AtomicLong LATE_PICKS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SEEN_TIMING_PICKS = new java.util.concurrent.atomic.AtomicLong();

    /** Each candidate's chance of making its seat's deck (DraftPlayRate), or null when the net or stack has none. */
    private final DraftPlayRate playRate;
    /** Picks whose candidates were given the play input. */
    static final java.util.concurrent.atomic.AtomicLong PLAY_PICKS = new java.util.concurrent.atomic.AtomicLong();

    /** Each candidate's curve inputs against its seat's pool (DraftCastability), or null when the net or stack has none. */
    private final DraftCastability castability;
    /** Picks whose candidates were given their curve inputs. */
    static final java.util.concurrent.atomic.AtomicLong CAST_PICKS = new java.util.concurrent.atomic.AtomicLong();

    /** Each candidate's synergy with its seat's pool (DraftSynergy), or null when the net or the stack has none. */
    private final DraftSynergy synergy;
    /** Picks whose candidates were given their synergy. */
    static final java.util.concurrent.atomic.AtomicLong SYN_PICKS = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.Map<String, DraftSynergy> SYNERGY = new java.util.concurrent.ConcurrentHashMap<>();

    /** The stack's pair tables for this universe (read once per universe), or null when the stack has neither. */
    static DraftSynergy synergyFor(DraftUniverse u) {
        final String pv = Stack.file(Stack.PAIR_VALUES), pr = Stack.file(Stack.PAIR_RATES);
        if (pv.isEmpty() != pr.isEmpty()) {
            throw new IllegalStateException("the stack holds one of " + Stack.PAIR_VALUES + " and " + Stack.PAIR_RATES
                    + " without the other (tools/pair_values writes both)");
        }
        if (pv.isEmpty()) {
            return null;
        }
        return SYNERGY.computeIfAbsent(u.code, k -> {
            final String pc = Stack.file(Stack.PAIR_COLOURS);
            final DraftSynergy s = DraftSynergy.load(u, pv, pr, pc);
            System.out.println("DRAFT SYNERGY: " + u.code + ", " + s.pairs + " card pairs, " + s.colourPairs
                    + " colour-keyed (" + pv + ", " + pr + (pc.isEmpty() ? ", no " + Stack.PAIR_COLOURS : ", " + pc) + "); "
                    + (s.partners == null ? "no partner term" : "partner term " + Stack.file(Stack.BUILD_PARTNERS)));
            return s;
        });
    }

    /**
     * Which seats this decider answers. A seat set false returns null from {@link #choose}, which
     * {@code DraftDecide} treats as "Forge decides" -- so a mixed pod is stock CardRanker on those
     * seats, byte-identical to an ordinary Forge draft.
     */
    private boolean[] agentSeats;

    void setAgentSeats(boolean[] seats) {
        this.agentSeats = seats;
    }

    /** Probability the policy gave the card actually taken, per seat -- v-trace's mu. */
    float lastMu(int seat) {
        return seats[seat].lastMu;
    }

    /** The value head's reading at the last decision, per seat. */
    float lastValue(int seat) {
        return seats[seat].lastValue;
    }

    int pickCount(int seat) {
        return seats[seat].nPicks;
    }

    /** DraftRollout: sees every net pick -- (seat, pick index, candidates' universe indices, logits, chosen slot). */
    interface PickTrace {
        void record(int seat, int pickIndex, int[] cand, float[] logits, int p, int chosenSlot);
    }

    PickTrace trace;
    private int forceSeat = -1;
    private int forcePickIndex = -1;
    private int forceUniverse = -1;
    boolean forcedHit;

    /**
     * DraftRollout's deviation: at (seat, pick index) take the card with this universe index instead of the policy's
     * pick. Everything else -- the seat's state, every later pick of every seat -- follows the policy, so colour
     * commitment is in the counterfactual. {@link #forcedHit} says whether the forced card was in the pack.
     */
    void forcePick(int seat, int pickIndex, int universeIdx) {
        forceSeat = seat;
        forcePickIndex = pickIndex;
        forceUniverse = universeIdx;
        forcedHit = false;
    }

    @Override
    public PaperCard choose(int seat, List<PaperCard> pack, List<PaperCard> pool) {
        if (agentSeats != null && !agentSeats[seat]) {
            return null;            // stock Forge ranking for this seat
        }
        final Seat st = seats[seat];
        // *** COUNT THE PICK BEFORE ANY EARLY RETURN. ***
        // A forced land pick still advances the draft, and a position counter that skips them
        // drifts out of step with the pack boundary for every later pick.
        final int pickIndex = st.nPicks++;
        st.maxPack = Math.max(st.maxPack, pack.size());

        final List<PaperCard> cands = new ArrayList<>(pack.size());
        final List<Integer> candIdx = new ArrayList<>(pack.size());
        for (PaperCard c : pack) {
            final int u = universe.draftIndexOf(c.getName());
            if (u >= 0) {
                cands.add(c);
                candIdx.add(u);
                continue;
            }
            // *** A NON-LAND MISS MEANS THE UNIVERSE IS FOR A DIFFERENT SET. ***
            // The universe is exactly the set's non-land cards, so a basic in the booster's land
            // slot is an expected miss and anything else is not. Skipping quietly would draft the
            // whole pod from a shrinking, arbitrary subset of each pack and still report win
            // shares -- a wrong number rather than a failure.
            if (!c.getRules().getType().isLand()) {
                throw new IllegalStateException("card '" + c.getName() + "' is not in universe "
                        + universe.code + " (" + universe.size() + " cards). The universe and the "
                        + "block are for different sets.");
            }
        }
        if (cands.isEmpty()) {
            // *** A FORCED PICK IS NOT A DECISION AND IS NOT RECORDED. ***
            // There is no candidate set for the policy to range over, so there is no pi, no mu and
            // no gradient. Recording it as a one-candidate decision would feed v-trace a row whose
            // importance ratio is identically 1 and whose NeuRD advantage is identically 0 -- rows
            // that cost memory and teach nothing. The pick index still advances, because the pack
            // boundary is counted in picks and not in decisions.
            st.lastMu = 1.0f;
            record(st, pack, universe.draftIndexOf(pack.get(0).getName()), pickIndex);
            return pack.get(0);
        }

        final int p = cands.size();
        final float[] logits = new float[p];
        final DraftNet.Input in = buildInput(st, candIdx, pickIndex);
        st.lastValue = net.forward(in, logits, scratch);

        int slot = sample(logits, p, st);
        if (seat == forceSeat && pickIndex == forcePickIndex) {
            final int f = candIdx.indexOf(forceUniverse);
            if (f >= 0) {
                slot = f;
                forcedHit = true;
            }
        }
        if (trace != null) {
            final int[] cc = new int[p];
            for (int i = 0; i < p; i++) {
                cc[i] = candIdx.get(i);
            }
            trace.record(seat, pickIndex, cc, logits.clone(), p, slot);
        }
        final int chosen = candIdx.get(slot);
        if (corpus != null) {
            // *** RECORD BEFORE record(). *** The seen set the net just conditioned on is the one
            // BEFORE this pack was counted as passed; recording afterwards would store a state one
            // pick ahead of the decision it labels, which is exactly the off-by-one v-trace has no
            // way to detect.
            final int[] candCards = new int[p];
            for (int i = 0; i < p; i++) {
                candCards[i] = candIdx.get(i);
            }
            int nnz = 0;
            for (int i = 0; i < universe.size(); i++) {
                if (st.seen[i] > 0) {
                    st.seenIdxScratch[nnz] = i;
                    st.seenValScratch[nnz] = st.seen[i];
                    nnz++;
                }
            }
            corpus.addPick(pod, seat, pickIndex, pack.size(),
                    st.maxPack > 0 ? st.maxPack : 15, candCards, p, slot, st.lastMu, st.lastValue,
                    st.seenIdxScratch, st.seenValScratch, nnz, in.packSyn, in.packCast, in.packPlay, in.packLateness,
                    in.seenTiming);
        }
        record(st, pack, chosen, pickIndex);
        return cands.get(slot);
    }

    /**
     * The net's logits for each card of {@code pack} as this seat's next pick, without taking it: NaN for a card outside
     * the universe (a basic in the land slot). The seat's state is left as it was, but for the largest pack size seen,
     * which choose and {@link #observe} record the same way. For showing a person what our drafter thinks of their
     * pack (forge.azbridge.Hints); the seat's picks reach it through observe.
     */
    float[] peek(int seat, List<PaperCard> pack) {
        final Seat st = seats[seat];
        st.maxPack = Math.max(st.maxPack, pack.size());
        final float[] out = new float[pack.size()];
        java.util.Arrays.fill(out, Float.NaN);
        final List<Integer> candIdx = new ArrayList<>(pack.size());
        final List<Integer> at = new ArrayList<>(pack.size());
        for (int i = 0; i < pack.size(); i++) {
            final int u = universe.draftIndexOf(pack.get(i).getName());
            if (u >= 0) {
                candIdx.add(u);
                at.add(i);
            }
        }
        if (candIdx.isEmpty()) {
            return out;
        }
        final float[] logits = new float[candIdx.size()];
        net.forward(buildInput(st, candIdx, st.nPicks), logits, scratch);
        for (int k = 0; k < logits.length; k++) {
            out[at.get(k)] = logits[k];
        }
        return out;
    }

    /** A pick this seat made without asking the net (a person's): the seat's state advances exactly as choose's does. */
    void observe(int seat, List<PaperCard> pack, PaperCard pick) {
        final Seat st = seats[seat];
        final int pickIndex = st.nPicks++;
        st.maxPack = Math.max(st.maxPack, pack.size());
        record(st, pack, universe.draftIndexOf(pick.getName()), pickIndex);
    }

    /**
     * the stack's draft_colour_terms.tsv (default off; the colour-term table NetBuilder's the stack's build_colour_terms.tsv reads, written by
     * tools/matchup_wwd --colour-terms) with the stack's residual.tsv (the residual table this universe's last static
     * column was built from, its pinned scale beside it as FILE.scale). *** A CARD THAT NEEDS ANOTHER COLOUR IS SHOWN TO
     * THE DRAFTER AS IT STANDS IN THE POOL'S COLOURS. *** The residual column is one number per card, averaged over the
     * decks the card was played in, so the drafter sees Dauntless River Marshal ({3}{U}, an Island) the same in a WR
     * pool as in a WU one. With the terms on, at every pick the pool's two colours are its top two by good-card count
     * (DraftRollout.poolPair over NetBuilder.goodByColour, the builder's own count), and such a card's residual column --
     * in the deck, seen, pack and sequence tokens alike -- moves by shift_in when one of its needed colours is the
     * pool's, else shift_out (divided by the scale, as the column is). A pool with no good card yet moves nothing.
     * Measurement only: a draft corpus would record picks the trainer cannot replay, so a recording drafter refuses it.
     */
    static final String COLOUR_TERMS = Stack.file(Stack.DRAFT_COLOUR_TERMS);
    static final String TERMS_RESIDUAL = Stack.file(Stack.RESIDUAL);
    static final java.util.concurrent.atomic.AtomicLong TERM_PICKS = new java.util.concurrent.atomic.AtomicLong(),
            TERM_PACK_IN = new java.util.concurrent.atomic.AtomicLong(),
            TERM_PACK_OUT = new java.util.concurrent.atomic.AtomicLong();
    /** Per universe slot: the needed-colour mask (0: no term), and the column's move in and out of those colours. */
    private int[] termMask;
    private float[] termIn;
    private float[] termOut;

    /** The colour terms per universe (by code), loaded and checked once: {mask, in, out}. */
    private static final java.util.Map<String, Object[]> TERM_CACHE = new java.util.concurrent.ConcurrentHashMap<>();

    /** This drafter's colour terms, when the stack's draft_colour_terms.tsv is set. */
    private void loadColourTerms() {
        if (COLOUR_TERMS.isEmpty()) {
            return;
        }
        if (corpus != null) {
            throw new IllegalStateException("the stack's draft_colour_terms.tsv is for measurement drafts: a draft corpus would record "
                    + "picks made on inputs the trainer does not see");
        }
        final Object[] t = TERM_CACHE.computeIfAbsent(universe.code, k -> buildTerms(universe));
        termMask = (int[]) t[0];
        termIn = (float[]) t[1];
        termOut = (float[]) t[2];
    }




    /**
     * {scale, cards checked}: the pinned scale of the stack's residual.tsv, after checking that {@code universe}'s last static
     * column IS that residual table divided by it -- a shift computed against another residual would move the wrong
     * baseline without an error.
     */
    private static Object[] checkedResidualScale(DraftUniverse universe) {
        if (TERMS_RESIDUAL.isEmpty()) {
            throw new IllegalStateException("the drafter's residual shifts need the stack's residual.tsv (the residual table "
                    + "the universe was built from, with its .scale)");
        }
        final double scale;
        final java.util.Map<String, Double> res = new java.util.HashMap<>();
        try {
            scale = Double.parseDouble(java.nio.file.Files.readString(java.nio.file.Paths.get(TERMS_RESIDUAL + ".scale")).trim());
            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(TERMS_RESIDUAL))) {
                final String[] f = ln.split("\t");
                if (f.length >= 2 && !"card".equals(f[0])) {
                    res.put(f[0].trim().toLowerCase(java.util.Locale.ROOT), Double.parseDouble(f[1]));
                }
            }
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException("the stack's residual.tsv " + TERMS_RESIDUAL, e);
        }
        final int sd = universe.staticDim;
        int checked = 0;
        for (int i = 0; i < universe.size(); i++) {
            final Double r = res.get(universe.names[i].toLowerCase(java.util.Locale.ROOT));
            final float col = universe.statics[i * sd + sd - 1];
            if (r != null && Math.abs(col - r / scale) > 1e-4) {
                throw new IllegalStateException("the stack's residual.tsv " + TERMS_RESIDUAL + ": " + universe.names[i]
                        + "'s last static column is " + col + ", the table says " + (r / scale) + " (scale " + scale
                        + "): not the residual this universe was built from");
            }
            checked += r != null ? 1 : 0;
        }
        return new Object[]{scale, checked};
    }

    /** Loads the colour terms against {@code universe}, checking its last static column IS the named residual table. */
    private static Object[] buildTerms(DraftUniverse universe) {
        final Object[] sc = checkedResidualScale(universe);
        final double scale = (double) sc[0];
        final int checked = (int) sc[1];
        final java.util.Map<String, double[]> pt = NetBuilder.readPairTable(COLOUR_TERMS);
        final int[] termMask = new int[universe.size()];
        final float[] termIn = new float[universe.size()];
        final float[] termOut = new float[universe.size()];
        int n = 0;
        for (int i = 0; i < universe.size(); i++) {
            final double[] t = pt.get(universe.names[i].toLowerCase(java.util.Locale.ROOT));
            if (t != null) {
                termMask[i] = (int) t[0];
                termIn[i] = (float) (t[1] / scale);
                termOut[i] = (float) (t[2] / scale);
                n++;
            }
        }
        System.out.printf("DRAFT COLOUR TERMS: %s, %d of the %s universe's cards; residual column checked on %d cards "
                + "against %s (scale %s)%n", COLOUR_TERMS, n, universe.code, checked, TERMS_RESIDUAL, scale);
        return new Object[]{termMask, termIn, termOut};
    }

    /** The pool's colours as the shape pass reads them, for the colour terms; 0 when they are off or it has none. */
    private int termKeep(Seat st) {
        if (termMask == null) {
            return 0;
        }
        final java.util.Map<String, double[]> tab = NetBuilder.valueTable();
        return DraftRollout.poolPair(NetBuilder.goodByColour(tab, universe, null, st.counts, universe.size()));
    }

    /** Slot {@code i}'s static row copied into {@code dst} at row {@code row}, its residual moved by its colour term. */
    private void copyRow(int i, float[] dst, int row, int keep) {
        final int sd = universe.staticDim;
        System.arraycopy(universe.statics, i * sd, dst, row * sd, sd);
        if (keep != 0 && termMask[i] != 0) {
            dst[row * sd + sd - 1] += (termMask[i] & keep) != 0 ? termIn[i] : termOut[i];
        }
    }

    private DraftNet.Input buildInput(Seat st, List<Integer> candIdx, int pickIndex) {
        final int sd = universe.staticDim;
        final DraftNet.Input in = new DraftNet.Input();
        final int keep = termKeep(st);
        if (keep != 0) {
            TERM_PICKS.incrementAndGet();
            for (int i : candIdx) {
                if (termMask[i] != 0) {
                    ((termMask[i] & keep) != 0 ? TERM_PACK_IN : TERM_PACK_OUT).incrementAndGet();
                }
            }
        }

        // ---- deck: OWNED cards only. The trainer masks with deck_counts > 0, so an unowned
        // universe slot contributes no token, and passing all U here would be a different input.
        int d = 0;
        for (int i = 0; i < universe.size(); i++) {
            if (st.counts[i] > 0) {
                copyRow(i, st.deckStatic, d, keep);
                st.deckCounts[d] = st.counts[i];
                st.deckLimits[d] = universe.limits[i];
                // Channel 0 is when the card was taken, normalised by picks so far (1.0 = most
                // recent). Channel 1 flags that the slot HAS a recency at all, because 0.0 is a
                // legitimate value for the first pick and also the fill for every empty slot.
                st.deckRecency[2 * d] = st.recency[i];
                st.deckRecency[2 * d + 1] = 1f;
                d++;
            }
        }
        in.deckStatic = st.deckStatic;
        in.deckCounts = st.deckCounts;
        in.deckLimits = st.deckLimits;
        in.deckRecency = st.deckRecency;
        in.deckN = d;

        // ---- seen: cards passed. Shares the deck's universe table and limits; only counts differ.
        // Compacted in universe order, the order the corpus records its seen entries in (choose), so a seen entry's
        // timing lines up with its card on both sides.
        final boolean seenTiming = lateness != null && net.hasSeenTiming();
        int sn = 0;
        for (int i = 0; i < universe.size(); i++) {
            if (st.seen[i] > 0) {
                copyRow(i, st.seenStatic, sn, keep);
                st.seenCounts[sn] = st.seen[i];
                st.seenLimits[sn] = universe.limits[i];
                if (seenTiming) {
                    lateness.seen(i, st.seenLast[i], st.seenTiming, sn);
                }
                sn++;
            }
        }
        if (seenTiming && sn > 0) {
            in.seenTiming = st.seenTiming;
            SEEN_TIMING_PICKS.incrementAndGet();
        }
        in.seenCounts = st.seenCounts;
        in.seenStatic = st.seenStatic;
        in.seenLimits = st.seenLimits;
        in.seenN = sn;
        // *** P1P1 HAS SEEN NOTHING, AND THAT IS "ABSENT", NOT "EMPTY". ***
        // DraftPicker passes no seen signal until a pack has been passed, so the module is SKIPPED.
        // Pooling an empty set instead yields the pool norm's bias, and seen_proj of that is a
        // nonzero constant offset on the first pick of every draft -- a different function, not a
        // rounding difference. Same distinction the p1p1 parity case exists to pin down.
        in.seenAbsent = sn == 0;

        // ---- pack: one physical copy on offer, none of it "in deck" yet.
        for (int i = 0; i < candIdx.size(); i++) {
            copyRow(candIdx.get(i), st.packStatic, i, keep);
            st.packCounts[i] = 0f;
            st.packLimits[i] = 1f;
        }
        in.packStatic = st.packStatic;
        in.packCounts = st.packCounts;
        in.packLimits = st.packLimits;
        in.packN = candIdx.size();
        if (synergy != null || castability != null || playRate != null) {
            // the pool's two colours by the one pool rule (good cards by the stack's value table)
            final int colours = NetBuilder.WWD_TABLE.isEmpty() ? 0 : DraftRollout.poolPair(
                    NetBuilder.goodByColour(NetBuilder.valueTable(), universe, null, st.counts, universe.size()));
            if (synergy != null) {
                synergy.compute(st.counts, colours, candIdx, st.packSyn);
                in.packSyn = st.packSyn;
                SYN_PICKS.incrementAndGet();
            }
            if (castability != null) {
                castability.compute(st.counts, colours, candIdx, st.packCast);
                in.packCast = st.packCast;
                CAST_PICKS.incrementAndGet();
            }
            if (playRate != null) {
                playRate.compute(st.counts, pickIndex, candIdx, st.packPlay);
                in.packPlay = st.packPlay;
                PLAY_PICKS.incrementAndGet();
            }
        }

        if (lateness != null && net.hasPackLateness()) {
            lateness.candidates(DraftLateness.within(pickIndex, st.maxPack > 0 ? st.maxPack : 15), candIdx, st.packLate);
            in.packLateness = st.packLate;
            LATE_PICKS.incrementAndGet();
        }

        // ---- sequence: the pool IN ORDER, which the permutation-invariant deck pool cannot carry.
        for (int t = 0; t < st.seqLen; t++) {
            copyRow(st.sequence[t], st.seqStatic, t, keep);
        }
        in.seqStatic = st.seqStatic;
        in.seqN = st.seqLen;

        in.formatCtx = universe.formatContext(net, scratch);
        in.formatN = universe.size();
        in.skill = SELFPLAY_SKILL;
        in.isTraditional = SELFPLAY_IS_TRADITIONAL;
        in.rank = SELFPLAY_RANK;
        in.position = pickIndex;
        in.picksPerPack = st.maxPack > 0 ? st.maxPack : 15f;
        return in;
    }

    /** Softmax sample at {@link #temperature}, recording the chosen action's probability as mu. */
    private int sample(float[] logits, int p, Seat st) {
        if (temperature <= 1e-6f) {
            int best = 0;
            for (int i = 1; i < p; i++) {
                if (logits[i] > logits[best]) {
                    best = i;
                }
            }
            st.lastMu = 1.0f;
            return best;
        }
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < p; i++) {
            max = Math.max(max, logits[i]);
        }
        double sum = 0.0;
        final double[] pr = new double[p];
        for (int i = 0; i < p; i++) {
            pr[i] = Math.exp((logits[i] - max) / temperature);
            sum += pr[i];
        }
        double r = rng.nextDouble() * sum;
        int chosen = p - 1;
        for (int i = 0; i < p; i++) {
            r -= pr[i];
            if (r <= 0) {
                chosen = i;
                break;
            }
        }
        st.lastMu = (float) (pr[chosen] / sum);
        return chosen;
    }

    /**
     * Advance the seat's state. The ONE place it changes, because four separate zero-init paths
     * read it and a partial update is invisible.
     */
    private void record(Seat st, List<PaperCard> pack, int chosen, int pickIndex) {
        // Everything this pack offered and we did NOT take is passed -- that is the signal. Count
        // the WHOLE pack, so a pack that also held a basic reads the same here as in the store. The latest pick within a
        // pack at which each card was passed is the seen-timing input's clock (DraftLateness).
        final int within = DraftLateness.within(pickIndex, st.maxPack > 0 ? st.maxPack : 15);
        for (PaperCard c : pack) {
            final int u = universe.draftIndexOf(c.getName());
            if (u >= 0 && u != chosen) {
                st.seen[u]++;
                st.seenLast[u] = Math.max(st.seenLast[u], within);
            }
        }
        if (chosen < 0) {
            return;                     // a forced off-universe pick joins no pool the net sees
        }
        st.counts[chosen]++;
        if (st.seqLen < st.sequence.length) {
            st.sequence[st.seqLen++] = chosen;
        }
        // Recency is the ORDINAL among picks so far over the number of picks so far, matching
        // DraftPickStore._example: 1.0 is the most recent pick. Recomputed for every owned slot
        // rather than written once, because the normaliser changes with every pick -- a value
        // written at pick 3 and left alone would mean something different by pick 30.
        final int n = Math.max(st.seqLen, 1);
        for (int t = 0; t < st.seqLen; t++) {
            st.recency[st.sequence[t]] = (t + 1f) / n;
        }
    }

    /** Counts over the universe of what this seat drafted. */
    float[] pool(int seat) {
        return seats[seat].counts.clone();
    }

    /** The seat's picks IN ORDER, as universe indices -- the corpus's action column. */
    int[] sequence(int seat) {
        return java.util.Arrays.copyOf(seats[seat].sequence, seats[seat].seqLen);
    }

    /** Per-seat draft state plus the scratch its inputs are assembled into. */
    /** A draft is 3 packs of at most 15, so 64 covers every pool and pick sequence with headroom. */
    static final int MAX_POOL = 64;
    /** The largest booster any supported set opens, with headroom. */
    static final int MAX_PACK = 32;

    private static final class Seat {
        final float[] counts;
        final float[] seen;
        final int[] seenLast;
        final float[] recency;
        final int[] seenIdxScratch;
        final float[] seenValScratch;
        final int[] sequence = new int[MAX_POOL];
        int seqLen;
        int nPicks;
        int maxPack;
        float lastMu = 1f;
        float lastValue;

        final float[] deckStatic;
        final float[] deckCounts;
        final float[] deckLimits;
        final float[] deckRecency;
        final float[] seenStatic;
        final float[] seenCounts;
        final float[] seenLimits;
        final float[] packStatic;
        final float[] packCounts;
        final float[] packLimits;
        final float[] packSyn;
        final float[] packCast;
        final float[] packPlay;
        final float[] packLate;
        final float[] seenTiming;
        final float[] seqStatic;

        Seat(int u, int staticDim) {
            counts = new float[u];
            seen = new float[u];
            seenLast = new int[u];
            recency = new float[u];
            seenIdxScratch = new int[u];
            seenValScratch = new float[u];
            // *** THE POOL AND THE SEEN SET ARE DIFFERENT SIZES, AND SIZING BOTH OFF THE POOL
            // OVERFLOWS. *** A seat owns at most MAX_POOL distinct cards, but by pack 3 it has SEEN
            // most of the set, so the seen buffers are sized at the universe.
            deckStatic = new float[MAX_POOL * staticDim];
            deckCounts = new float[MAX_POOL];
            deckLimits = new float[MAX_POOL];
            deckRecency = new float[MAX_POOL * 2];
            seenStatic = new float[u * staticDim];
            seenCounts = new float[u];
            seenLimits = new float[u];
            packStatic = new float[MAX_PACK * staticDim];
            packCounts = new float[MAX_PACK];
            packLimits = new float[MAX_PACK];
            packSyn = new float[MAX_PACK];
            packCast = new float[MAX_PACK * DraftNet.CAST_FEATS];
            packPlay = new float[MAX_PACK];
            packLate = new float[MAX_PACK * DraftNet.LATENESS_FEATS];
            seenTiming = new float[u * DraftNet.SEEN_TIMING_FEATS];
            seqStatic = new float[MAX_POOL * staticDim];
        }
    }
}
