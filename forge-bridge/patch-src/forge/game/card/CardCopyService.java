package forge.game.card;

import com.google.common.collect.HashMultiset;
import com.google.common.collect.Lists;
import com.google.common.collect.Maps;
import forge.card.CardStateName;
import forge.card.CardType;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.ability.ApiType;
import forge.game.ability.effects.DetachedCardEffect;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import io.sentry.Breadcrumb;
import io.sentry.Sentry;

import java.util.List;
import java.util.Map;

import static forge.game.card.CardFactory.getCard;

public class CardCopyService {
    // A service to copy all sorts of things from a card to a new card.
    // This pulled in functions from CardFactory and CardUtil

    private final Card copyFrom;
    private final Game toGame;
    public CardCopyService(Card copyFrom) {
        this(copyFrom, copyFrom == null ? null : copyFrom.getGame());
    }

    public CardCopyService(Card copyFrom, Game toGame) {
        this.copyFrom = copyFrom;
        this.toGame = toGame;
    }

    public final Card copyCard(boolean assignNewId) {
        return copyCard(assignNewId, copyFrom.getOwner());
    }

    /**
     * AZ BRIDGE PATCH. May this card take the structural (no-reparse) copy path?
     *
     * <p>Deliberately conservative: anything with a non-trivial state shape falls back to the
     * upstream paper-card rebuild. The point is a large win on the ordinary case (a Limited game is
     * ~80 plain cards), not universal coverage. Every exclusion below costs only the old behaviour.
     */
    private boolean out_cheapEligible(boolean assignNewId) {
        // Tokens/copied permanents/no-paper-card already take copyStats via the branch below;
        // leave that path exactly as upstream wrote it.
        if (copyFrom.isRealToken() || copyFrom.getCopiedPermanent() != null
                || copyFrom.getPaperCard() == null) {
            return false;
        }
        // *** The unsafe case. *** getState() resolves through the clone, so copyStats would bake a
        // clone's characteristics into the copy's Original state. Card.getLastClonedState() is
        // private, and isCloned() deliberately returns false for mutate/prototype timestamps, so it
        // is NOT a complete test on its own -- which is exactly why -Daz.cheapcopyaudit exists:
        // it builds both ways and diffs, so any shape this predicate lets through wrongly shows up
        // as a reported mismatch rather than as a silently wrong card.
        if (copyFrom.isCloned() || copyFrom.isSpecialized()) {
            return false;
        }
        // Exotic state shapes I have not proven equivalent between the two paths.
        if (copyFrom.hasMergedCard() || copyFrom.getMeldedWith() != null) {
            return false;
        }
        return true;
    }

    // Straight copying for things like moving a card to a different zone or using GameCopier
    public final Card copyCard(boolean assignNewId, Player owner) {
        final int[] azB = forge.azbridge.Deltas.BUILDING.get();   // the copy's arrival is its ZONE delta
        azB[0]++;
        try {
            return azCopyCardBuilt(assignNewId, owner);
        } finally {
            azB[0]--;
        }
    }

    private Card azCopyCardBuilt(boolean assignNewId, Player owner) {
        Card out;
        // ---- AZ BRIDGE PATCH: structural copy for ordinary paper cards --------
        // The else-branch below rebuilds the card FROM ITS PAPER CARD, re-running the whole script
        // pipeline (readCardFace -> parseReplacement/parseTrigger/addAbilityFactoryAbilities,
        // setupKeywordedAbilities' StringBuilder script synthesis, new Cost(String),
        // new TargetRestrictions, and an eager SpellAbilityView whose constructor renders a
        // description string). JFR puts that at a large share of game CPU under search, and upstream agrees:
        //
        //   GameCopier.java:315-318
        //   "The above is very expensive and accounts for the vast majority of GameCopier execution
        //    time. The issue is that it requires parsing the original card from scratch from the
        //    paper card. We should improve the copier to accurately copy the card from its actual
        //    state, so that the paper card shouldn't be needed."
        //
        // copyStats already does exactly that for tokens: CardState.copyFrom structurally clones
        // the ALREADY-BUILT traits (KeywordInstance.copy via super.clone(), SpellAbility.copy with
        // a structural Cost copy), so no script is re-parsed, and it passes updateView=false so it
        // skips updateStateForView too.
        //
        // ELIGIBILITY (see cheapCopyEligible): the one genuinely unsafe case is a card carrying
        // clone states. copyStats iterates in.getStates() but copyState reads through
        // Card.getState(), which returns the CLONED state when one is present -- so a clone's
        // characteristics would be written into the copy's Original state, and GameCopier then
        // re-applies the clone on top of an already-wrong base. Those cards keep the paper path.
        if (out_cheapEligible(assignNewId)) {
            if (forge.azbridge.CheapCopy.AUDIT) {
                // Build BOTH and compare, then hand back the PAPER card: a divergence is observed
                // without ever being played on. Expensive by design; audit mode only. Falls through
                // to the shared tail below exactly like every other branch.
                Card cheap = copyStats(copyFrom, owner, assignNewId);
                cheap.dangerouslySetGame(toGame);
                out = assignNewId ? getCard(copyFrom.getPaperCard(), owner, toGame)
                        : getCard(copyFrom.getPaperCard(), owner, copyFrom.getId(), toGame);
                forge.azbridge.CheapCopy.compare(copyFrom.getName(),
                        forge.azbridge.CheapCopy.fingerprint(cheap),
                        forge.azbridge.CheapCopy.fingerprint(out));
                forge.azbridge.CheapCopy.countPaper();
            } else {
            forge.azbridge.CheapCopy.countCheap();
            out = copyStats(copyFrom, owner, assignNewId);
            // *** RE-BIND THE COPIED TRAITS TO THIS CARD, AS UPSTREAM'S TOKEN PATH DOES AFTER copyStats. ***
            // A trait's original host is the card owning its CardState, and copyStats leaves each copied trait on the
            // SOURCE card's state. Unbound, a permanent cast from hand keeps abilities whose original host is its
            // stack copy, and every "exiled with CARDNAME" test reads that host (CardProperty ExiledWithSource
            // compares by game timestamp): Ashiok's -X then finds nothing it exiled, ever.
            for (forge.card.CardStateName n : out.getStates()) {
                out.getState(n).resetOriginalHost(copyFrom);
            }
            // Hoisted out of the token branch below -- these are not token-specific, they were just
            // only ever needed there. dangerouslySetGame in particular is load-bearing: copyStats
            // builds the Card against in.getGame(), so without it the new card's view binds to the
            // SOURCE game's Tracker.
            out.setEffectSource(copyFrom.getEffectSource());
            out.setBoon(copyFrom.isBoon());
            out.dangerouslySetGame(toGame);
            out.setTokenSpawningAbility(copyFrom.getTokenSpawningAbility());
            out.setCopiedPermanent(copyFrom.getCopiedPermanent());
            // *** BUILD THE LAZY STATE REPLACEMENTS, AS THE PAPER PATH DOES AS A SIDE EFFECT. ***
            // CardState creates the planeswalker loyalty / battle defense / saga / adventure / omen
            // replacement lazily, on the first getReplacementEffects(). The paper rebuild triggers
            // that through its view update; copyStats skips the view (updateView=false), so here it
            // never ran -- and an LKI copy only carries those reps over (same id) when the source
            // already HAS them. Without it every ETB LKI minted a fresh loyalty rep with a new id,
            // ReplacementHandler's hasRun guard never matched, and the Updated branch recursed until
            // StackOverflowError -- common on a planeswalker-heavy pod, rare but present in an
            // ordinary draft generation.
            for (final CardStateName azS : out.getStates()) {
                out.getState(azS).getReplacementEffects();
            }
            }
        } else
        // ---- END AZ BRIDGE PATCH ----
        if (copyFrom.isRealToken() || copyFrom.getCopiedPermanent() != null || copyFrom.getPaperCard() == null) {
            out = copyStats(copyFrom, owner, assignNewId);
            out.setEffectSource(copyFrom.getEffectSource());
            out.setBoon(copyFrom.isBoon());
            out.dangerouslySetGame(toGame);

            // need to copy this values for the tokens
            out.setTokenSpawningAbility(copyFrom.getTokenSpawningAbility());
            out.setCopiedPermanent(copyFrom.getCopiedPermanent());
        } else {
            out = assignNewId ? getCard(copyFrom.getPaperCard(), owner, toGame)
                    : getCard(copyFrom.getPaperCard(), owner, copyFrom.getId(), toGame);
        }

        out.setZone(copyFrom.getZone());
        out.setState(copyFrom.getFaceupCardStateName(), true);
        out.setBackSide(copyFrom.isBackSide());
        out.setGamePieceType(copyFrom.getGamePieceType());
        out.setTokenCard(copyFrom.isTokenCard());

        if (toGame == copyFrom.getGame()) {
            // Only copy these things if we're not copying them into a new game

            out.setCollectible(copyFrom.isCollectible());

            // this's necessary for forge.game.GameAction.unattachCardLeavingBattlefield(Card)
            if (copyFrom.hasCardAttachments()) {
                out.setAttachedCards(copyFrom.getAttachedCards());
            }
            if (copyFrom.isAttachedToEntity()) {
                out.setEntityAttachedTo(copyFrom.getEntityAttachedTo());
            }
            if (copyFrom.hasMergedCard()) {
                out.setMergedCards(copyFrom.getMergedCards());
            }

            out.setLeavesPlayCommands(copyFrom.getLeavesPlayCommands());

            out.setSpecialized(copyFrom.isSpecialized());
            out.addRemembered(copyFrom.getRemembered());
            out.addImprintedCards(copyFrom.getImprintedCards());
            out.setCommander(copyFrom.isRealCommander());
            //out.setFaceDown(copyFrom.isFaceDown());
        }

        int foil = copyFrom.getCurrentState().getFoil();
        if (foil > 0) {
            out.setFoil(foil);
        }

        return out;
    }

    private static void copyState(final Card from, final CardStateName fromState, final Card to,
                                 final CardStateName toState) {
        copyState(from, fromState, to, toState, true);
    }

    private static void copyState(final Card from, final CardStateName fromState, final Card to,
                                 final CardStateName toState, boolean updateView) {
        // copy characteristics not associated with a state
        to.setText(from.getSpellText());

        // get CardCharacteristics for desired state
        if (!to.getStates().contains(toState)) {
            to.addAlternateState(toState, updateView);
        }
        final CardState toCharacteristics = to.getState(toState), fromCharacteristics = from.getState(fromState);
        toCharacteristics.copyFrom(fromCharacteristics, false);
    }

    public static Card copyStats(final Card in, final Player newOwner, boolean assignNewId) {
        int id = in.getId();
        if (assignNewId) {
            id = newOwner == null ? 0 : newOwner.getGame().nextCardId();
        }
        final Card c;
        if(in instanceof DetachedCardEffect)
            c = new DetachedCardEffect((DetachedCardEffect) in, assignNewId);
        else
            // AZ BRIDGE PATCH: built against the game it is copied INTO (the new owner's), so its view, its states' and its
            // abilities' views are that game's from the start. Built against the source game and moved after
            // (dangerouslySetGame changes only the game field), every copy's views wrote into the SOURCE game's tracker:
            // two copies played side by side wrote one tracker from two threads.
            c = new Card(id, in.getPaperCard(), newOwner != null && newOwner.getGame() != null ? newOwner.getGame()
                    : in.getGame());

        c.setOwner(newOwner);
        c.setSetCode(in.getSetCode());

        for (final CardStateName state : in.getStates()) {
            copyState(in, state, c, state, false);
        }

        c.setState(in.getCurrentStateName(), false);
        c.setBackSide(in.isBackSide());

        return c;
    }

    @Deprecated
    public void copyCopiableCharacteristics(final Card to, SpellAbility sourceSA, SpellAbility targetSA) {
        final boolean toIsFaceDown = to.isFaceDown();
        if (toIsFaceDown) {
            // If to is face down, copy to its front side
            to.setState(CardStateName.Original, false);
            // AZ BRIDGE PATCH: the front face directly, not by recursing. setState switches the face but leaves the
            // face-down flag isFaceDown() reads, so the recursive call took this branch again until the stack overflowed
            // (a game copy of a face-down morph killed a draft step's game thread).
            copyFace(to, sourceSA, targetSA);
            to.setState(CardStateName.FaceDown, false);
            return;
        }
        copyFace(to, sourceSA, targetSA);
    }

    private void copyFace(final Card to, SpellAbility sourceSA, SpellAbility targetSA) {
        final boolean fromIsFlipCard = copyFrom.isFlipCard();
        final boolean fromIsTransformedCard = copyFrom.getCurrentStateName() == CardStateName.Backside || copyFrom.getCurrentStateName() == CardStateName.Meld;

        if (fromIsFlipCard) {
            if (to.getCurrentStateName().equals(CardStateName.Flipped)) {
                copyState(copyFrom, CardStateName.Original, to, CardStateName.Original);
            } else {
                copyState(copyFrom, CardStateName.Original, to, to.getCurrentStateName());
            }
            copyState(copyFrom, CardStateName.Flipped, to, CardStateName.Flipped);
        } else if (copyFrom.isTransformable()
                && sourceSA != null && ApiType.CopySpellAbility.equals(sourceSA.getApi())
                && targetSA != null && targetSA.isSpell() && targetSA.getHostCard().isPermanent()) {
            copyState(copyFrom, CardStateName.Original, to, CardStateName.Original);
            copyState(copyFrom, CardStateName.Backside, to, CardStateName.Backside);
            // 707.10g If an effect creates a copy of a transforming permanent spell, the copy is also a transforming permanent spell that has both a front face and a back face.
            // The characteristics of its front and back face are determined by the copiable values of the same face of the spell it is a copy of, as modified by any other copy effects.
            // If the spell it is a copy of has its back face up, the copy is created with its back face up. The token that’s put onto the battlefield as that spell resolves is a transforming token.
            to.setBackSide(copyFrom.isBackSide());
        } else if (fromIsTransformedCard) {
            copyState(copyFrom, copyFrom.getCurrentStateName(), to, CardStateName.Original);
        } else {
            copyState(copyFrom, copyFrom.getCurrentStateName(), to, to.getCurrentStateName());
        }
    }

    // ========================================================
    // LKI functions

    public static List<Card> getLKICopyList(final Iterable<Card> in, Map<Integer, Card> cachedMap) {
        if (in == null) {
            return null;
        }
        List<Card> result = Lists.newArrayList();
        for (final Card c : in) {
            result.add(new CardCopyService(c).getLKICopy(cachedMap));
        }
        return result;
    }

    public static Card getLKICopy(Card c) {
        // Ideally, we'd just convert all calls to getLKICopy to use the Map version
        // -Daz.incstatics: an LKI copy's table writes happen before it is flagged LKI; they are not the game's changes
        final int[] azLki = forge.azbridge.IncStatics.LKI_COPYING.get();
        azLki[0]++;
        try {
            return new CardCopyService(c).getLKICopy();
        } finally {
            azLki[0]--;
        }
    }

    public static Card getLKICopy(final Card c, Map<Integer, Card> cachedMap) {
        final int[] azLki = forge.azbridge.IncStatics.LKI_COPYING.get();
        azLki[0]++;
        try {
            return new CardCopyService(c).getLKICopy(cachedMap);
        } finally {
            azLki[0]--;
        }
    }

    public static GameEntity getLKICopy(final GameEntity c, Map<Integer, Card> cachedMap) {
        // Ideally, we'd just convert all calls to getLKICopy to use the Map version
        if (c instanceof Card) {
            return new CardCopyService((Card) c).getLKICopy(cachedMap);
        }
        return c;
    }

    public Card getLKICopy() {
        return getLKICopy(Maps.newHashMap());
    }

    // *** DIRECT WALL-CLOCK COST OF LKI COPYING. Sampling could not answer this. ***
    // JFR and nanoTime around the agent's own calls disagreed several-fold about the agent's share.
    // JFR samples only RUNNING Java threads, so it under-represents deep, branchy,
    // allocation-heavy engine code and over-represents flat JIT-compiled numeric loops; GC does
    // not close the gap. So the one number that
    // decides whether to rewrite this is measured the same way the agent's is: elapsed nanos
    // around the call, counted per call, printed at shutdown.
    //
    // Reentrancy matters here: getLKICopy recurses through attachedCards / entityAttachedTo /
    // effectSource, so timing every entry would count nested time several times over. Only the
    // OUTERMOST call is timed, via a depth guard.
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKI_NANOS =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKI_CALLS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final ThreadLocal<int[]> AZ_LKI_DEPTH = ThreadLocal.withInitial(() -> new int[1]);

    // ================= -Daz.lkiprobe: would a per-card LKI cache pay, and by how much? =========
    //
    // LKI copying is a real share of play wall, thousands of outermost calls per game, and most of
    // it comes from Game.copyLastState, which CLEARS both snapshots and rebuilds a full Card --
    // dozens of eager collection fields -- for every battlefield and graveyard card.
    //
    // TWO CANDIDATE KEYS, measured side by side because they differ by a lot:
    //  (a) the GLOBAL mutation epoch. Cheap and already maintained, but pessimistic: any change
    //      anywhere invalidates every card's copy, and copyLastState is called precisely because
    //      something just happened.
    //  (b) a PER-CARD characteristic fingerprint -- what the source card actually contributes to
    //      its copy. Optimistic, and what "only moves when a card's characteristics change" means,
    //      but it costs something to compute and getLKICopy reads ~50 fields plus a recursive
    //      closure over attachments.
    //
    // Measuring first because today has repeatedly shown the predicted win and the measured one
    // differ by an order of magnitude. This changes nothing: it fingerprints, copies ANYWAY, and
    // reports what each key would have bought.
    private static final boolean AZ_LKI_PROBE = forge.azbridge.AzFlags.on("lkiprobe");
    private static final java.util.Map<Card, long[]> AZ_LKI_SEEN =
            java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKI_N =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKI_SAME_EPOCH =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKI_SAME_CARD =
            new java.util.concurrent.atomic.AtomicLong();

    /** What this card contributes to its own LKI copy, INCLUDING its attachments. */
    private static long azCardFingerprint(Card c) {
        return azCardFingerprint(c, 2);
    }

    /**
     * The same fields, kept apart, so a change NAMES itself.
     *
     * <p>"most handed-out copies mutated" localises nothing; "all of them differ in `zone`"
     * points at one line. The single-hash audit for the epoch gate had exactly this problem and
     * splitting it turned an open hunt into a one-line fix.
     */
    /**
     * COPY side: has a snapshot we handed out been mutated?
     *
     * <p>Deliberately NOT the source fingerprint. getZone() resolves a detached copy through the
     * game's live zones and getController() through a tempControllers timestamp map, so both drift
     * with the game around the copy rather than with the copy. Including them reported most copies
     * "mutated"; excluding them reports none over a large re-check, which is what "Last Known
     * Information is immutable" should look like.
     */
    private static long azCopyFingerprint(Card c) {
        final long[] parts = azCardParts(c);
        long h = 0xcbf29ce484222325L;
        for (final long v : parts) {
            h = h * 1099511628211L ^ v;
        }
        return h;
    }

    static final String[] AZ_LKI_PARTS =
            {"id", "(unused)", "lastKnownZone", "status flags", "damage", "counters", "power/toughness",
             "current state", "changed traits", "attachments"};

    private static long[] azCardParts(Card c) {
        final long[] h = new long[AZ_LKI_PARTS.length];
        h[0] = c.getId();
        // *** SNAPSHOT CONTENT ONLY -- NOT DERIVED ACCESSORS. ***
        // getZone() resolves a detached copy through the game's live zones, and getController()
        // resolves through a tempControllers timestamp map; both consult state outside the copy,
        // which is why they were stable immediately after construction (self-check: 0 unstable)
        // and drifted later. Fingerprinting them reported most copies "mutated" when what
        // actually moved was the game around them. getLastKnownZone() is the zone the snapshot
        // genuinely carries.
        h[1] = 0L;
        h[2] = c.getLastKnownZone() == null ? -1 : c.getLastKnownZone().getZoneType().ordinal();
        h[3] = (c.isTapped() ? 1L : 0L) | (c.isFaceDown() ? 2L : 0L)
                | (c.isPhasedOut() ? 4L : 0L) | (c.isSick() ? 8L : 0L)
                | (c.isMonstrous() ? 16L : 0L) | (c.isRenowned() ? 32L : 0L);
        h[4] = c.getDamage();
        h[5] = c.getCounters().size();
        h[6] = ((long) c.getNetPower() << 20) ^ c.getNetToughness();
        h[7] = System.identityHashCode(c.getCurrentState());
        h[8] = c.getChangedCardTraits().isEmpty() ? 0L : 1L;
        long at = c.getAttachedCards().size();
        for (final Card a : c.getAttachedCards()) {
            at = at * 1099511628211L ^ azCardFingerprint(a, 1);
        }
        h[9] = at;
        return h;
    }

    /**
     * Depth-limited so an Aura's own state counts toward the creature it is attached to.
     *
     * <p>Without this a permanent could be served from cache while the Aura on it had changed:
     * getLKICopy copies attachedCards recursively, so the parent's copy embeds the child's. Depth 2
     * covers permanent -> attachment -> its attachment; the cap also makes any attachment cycle
     * terminate rather than recurse forever.
     */
    private static long azCardFingerprint(Card c, int depth) {
        long h = 0xcbf29ce484222325L;
        h = h * 1099511628211L ^ c.getId();
        // SOURCE side: live accessors are exactly right here. A control-change effect or a zone
        // move MUST invalidate this card's cached copy, so getController()/getZone() belong in the
        // source key even though they must NOT appear in the copy-side check below.
        h = h * 1099511628211L ^ System.identityHashCode(c.getController());
        h = h * 1099511628211L ^ (c.getZone() == null ? -1 : c.getZone().getZoneType().ordinal());
        h = h * 1099511628211L ^ (c.getLastKnownZone() == null
                ? -1 : c.getLastKnownZone().getZoneType().ordinal());
        h = h * 1099511628211L ^ ((c.isTapped() ? 1L : 0L) | (c.isFaceDown() ? 2L : 0L)
                | (c.isPhasedOut() ? 4L : 0L) | (c.isSick() ? 8L : 0L)
                | (c.isMonstrous() ? 16L : 0L) | (c.isRenowned() ? 32L : 0L));
        h = h * 1099511628211L ^ c.getDamage();
        h = h * 1099511628211L ^ c.getCounters().size();
        h = h * 1099511628211L ^ (((long) c.getNetPower() << 20) ^ c.getNetToughness());
        h = h * 1099511628211L ^ System.identityHashCode(c.getCurrentState());
        h = h * 1099511628211L ^ (c.getChangedCardTraits().isEmpty() ? 0L : 1L);
        h = h * 1099511628211L ^ c.getAttachedCards().size();
        h = h * 1099511628211L ^ (c.getEntityAttachedTo() == null ? 0L
                : System.identityHashCode(c.getEntityAttachedTo()));
        if (depth > 0) {
            for (final Card at : c.getAttachedCards()) {
                h = h * 1099511628211L ^ azCardFingerprint(at, depth - 1);
            }
        }
        return h;
    }

    /** The LKI cache key: the cheap fingerprint, the fields that move under it, and in combat the card's relations. */
    private static long azKey(Card c, forge.game.combat.Combat combat) {
        long h = azCardFingerprint(c) * 1099511628211L ^ c.azLkiLinks();
        final GameEntity host = c.getEntityAttachedTo();
        if (host instanceof Card) {
            h = (h ^ azCardFingerprint((Card) host, 0)) * 1099511628211L;     // the copy embeds the host's own copy
        }
        if (combat != null) {
            h = (h ^ System.identityHashCode(combat)) * 1099511628211L;
            final forge.game.combat.AttackingBand band = combat.getBandOfAttacker(c);
            if (band != null) {
                h = (h ^ System.identityHashCode(band)) * 1099511628211L;
            } else {
                for (forge.game.combat.AttackingBand b : combat.getAttackingBandsBlockedBy(c)) {
                    h = (h ^ System.identityHashCode(b)) * 1099511628211L;
                }
            }
        }
        return h;
    }

    // ================= -Daz.lkicache: reuse an LKI copy whose source has not changed ===========
    //
    // A card's own characteristics are unchanged on most copies, while the GLOBAL mutation epoch is
    // rarely unchanged -- copyLastState is called precisely because something happened, so a global
    // key is worthless here and a per-card one is not. LKI copying is a real share of play wall.
    //
    // *** RETURNING THE CACHED OBJECT ASSUMES LKI IS IMMUTABLE AFTER CONSTRUCTION. ***
    // That is what "Last Known Information" means, and Forge's own isLKI() guards support it: they
    // sit inside setters (Card.setCounters, setPlotted) to suppress TRIGGERS and STATICS when the
    // setter runs during LKI construction -- they are not evidence of post-construction mutation.
    // But it is an assumption about dozens of read sites, so -Daz.lkicacheaudit fingerprints each cached
    // copy when it is stored and re-checks it on every hit: if any caller mutates a copy we handed
    // out, that fires. It must read zero before the audit is dropped.
    private static final boolean AZ_LKI_CACHE = forge.azbridge.Job.flag("lkicache");
    private static final boolean AZ_LKI_CACHE_AUDIT = forge.azbridge.AzFlags.on("lkicacheaudit");

    private static final class LkiEntry {
        long srcFp;
        Card copy;
        long copyFp;
        long[] copyParts;
    }

    /**
     * Per-THREAD, not synchronized.
     *
     * <p>The hit path measured far too slow for a dozen field reads, and a
     * Collections.synchronizedMap lock on every call is the obvious reason. A game runs on its own
     * thread and a snapshot clone gets its own Game, so a thread-local map needs no lock and no
     * cross-game key check. Weak keys still matter: a strong map retained every Card and OOM'd a
     * small heap once already.
     */
    private static final ThreadLocal<java.util.Map<Card, LkiEntry>> AZ_LKI_CACHE_MAP =
            ThreadLocal.withInitial(java.util.WeakHashMap::new);
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKIC_HITS =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKIC_MISSES =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKIC_CHECKED =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKIC_MUTATED =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKIC_SELFCHECK =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKIC_UNSTABLE =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> AZ_LKI_FIELD =
            new java.util.concurrent.ConcurrentHashMap<>();

    // ================= -Daz.lkimissprobe (DIAGNOSTIC): where the lean key loses hits =================
    private static final boolean AZ_LKI_MISSPROBE = forge.azbridge.AzFlags.on("lkimissprobe");
    private static final ThreadLocal<java.util.Map<Card, Object[]>> AZ_PROBE_MAP =
            ThreadLocal.withInitial(java.util.WeakHashMap::new);
    private static final java.util.concurrent.atomic.AtomicLong PR_REQ = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong PR_REPEAT = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong PR_OLD_HIT = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong PR_LEAN_HIT = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong PR_COMBAT = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong PR_COMBAT_LEAN_SAME =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLongArray PR_PART =
            new java.util.concurrent.atomic.AtomicLongArray(Card.AZ_LKI_PART_NAMES.length);
    private static final java.util.concurrent.atomic.AtomicLong PR_FP_NANOS = new java.util.concurrent.atomic.AtomicLong();

    /** Against the previous request for the same card: would each key have hit, and which lean terms moved. */
    private static void azMissProbe(Card c, boolean inCombat) {
        PR_REQ.incrementAndGet();
        final long t0 = System.nanoTime();
        c.azLkiSourceFp(1);
        PR_FP_NANOS.addAndGet(System.nanoTime() - t0);
        final long[] parts = c.azLkiParts(1);
        final long old = azCardFingerprint(c);
        final Object[] prev = AZ_PROBE_MAP.get().put(c, new Object[]{parts, old});
        if (inCombat) {
            PR_COMBAT.incrementAndGet();
        }
        if (prev == null) {
            return;
        }
        PR_REPEAT.incrementAndGet();
        final long[] pp = (long[]) prev[0];
        final boolean leanSame = java.util.Arrays.equals(pp, parts);
        if ((Long) prev[1] == old) {
            PR_OLD_HIT.incrementAndGet();
            if (!leanSame) {
                for (int i = 0; i < parts.length; i++) {
                    if (parts[i] != pp[i]) {
                        PR_PART.incrementAndGet(i);
                    }
                }
            }
        }
        if (leanSame) {
            if (inCombat) {
                PR_COMBAT_LEAN_SAME.incrementAndGet();
            } else {
                PR_LEAN_HIT.incrementAndGet();
            }
        }
    }

    public static String azLkiMissProbeReport() {
        if (!AZ_LKI_MISSPROBE) {
            return "";
        }
        final StringBuilder sb = new StringBuilder(String.format(
                "lki miss probe: %,d requests, %,d repeats; old key would hit %,d; lean key hits %,d outside combat and "
                        + "%,d more in combat (bypassed); %,d requests in combat; lean fingerprint %.0f ns/request%n"
                        + "  lean terms that changed where the old key would have hit:",
                PR_REQ.get(), PR_REPEAT.get(), PR_OLD_HIT.get(), PR_LEAN_HIT.get(), PR_COMBAT_LEAN_SAME.get(),
                PR_COMBAT.get(), PR_FP_NANOS.get() / (double) Math.max(1, PR_REQ.get())));
        final Integer[] idx = new Integer[PR_PART.length()];
        for (int i = 0; i < idx.length; i++) {
            idx[i] = i;
        }
        java.util.Arrays.sort(idx, (x, y) -> Long.compare(PR_PART.get(y), PR_PART.get(x)));
        for (int j = 0; j < Math.min(15, idx.length); j++) {
            if (PR_PART.get(idx[j]) > 0) {
                sb.append(String.format("%n    %,12d  %s", PR_PART.get(idx[j]), Card.AZ_LKI_PART_NAMES[idx[j]]));
            }
        }
        return sb.toString();
    }

    public static String azLkiCacheReport() {
        final long h = AZ_LKIC_HITS.get();
        final long m = AZ_LKIC_MISSES.get();
        if (h + m == 0) {
            return "";
        }
        final StringBuilder sb = new StringBuilder(String.format(
                "lki cache: %,d hits, %,d builds (%.1f%% reuse)", h, m, 100.0 * h / (h + m)));
        if (AZ_LKI_CACHE_AUDIT) {
            sb.append(String.format(" | AUDIT: %,d re-checked, %,d MUTATED after hand-out; "
                    + "instrument self-check: %,d fingerprints taken twice, %,d UNSTABLE",
                    AZ_LKIC_CHECKED.get(), AZ_LKIC_MUTATED.get(),
                    AZ_LKIC_SELFCHECK.get(), AZ_LKIC_UNSTABLE.get()));
            AZ_LKI_FIELD.entrySet().stream()
                    .sorted((a, b) -> Long.compare(b.getValue().get(), a.getValue().get()))
                    .forEach(e -> sb.append(String.format("  %s=%,d", e.getKey(),
                            e.getValue().get())));
        }
        return sb.toString();
    }

    public static String azLkiProbeReport() {
        final long n = AZ_LKI_N.get();
        if (n == 0) {
            return "";
        }
        return String.format("lki probe: %,d copies; GLOBAL epoch unchanged since this card's last "
                        + "copy on %,d (%.1f%%); PER-CARD fingerprint unchanged on %,d (%.1f%%)",
                n, AZ_LKI_SAME_EPOCH.get(), 100.0 * AZ_LKI_SAME_EPOCH.get() / n,
                AZ_LKI_SAME_CARD.get(), 100.0 * AZ_LKI_SAME_CARD.get() / n);
    }

    public Card getLKICopy(Map<Integer, Card> cachedMap) {
        final int[] azB = forge.azbridge.Deltas.BUILDING.get();   // a throwaway copy changes nothing
        azB[0]++;
        try {
            return azGetLKICopyBuilt(cachedMap);
        } finally {
            azB[0]--;
        }
    }

    /** -Daz.lkiwho (diagnostic): which Forge sites make per-card LKI copies, 1 in 64 sampled, outermost calls only. */
    private static final boolean AZ_LKI_WHO = forge.azbridge.AzFlags.on("lkiwho");
    private static final java.util.concurrent.atomic.AtomicLong AZ_LKI_WHO_N = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> AZ_LKI_WHO_BY = new java.util.concurrent.ConcurrentHashMap<>();

    public static String azLkiWhoReport() {
        if (!AZ_LKI_WHO) {
            return "";
        }
        final java.util.List<java.util.Map.Entry<String, java.util.concurrent.atomic.AtomicLong>> w = new java.util.ArrayList<>(AZ_LKI_WHO_BY.entrySet());
        w.sort((a, b) -> Long.compare(b.getValue().get(), a.getValue().get()));
        final StringBuilder sb = new StringBuilder("LKI COPY SITES (1 in 64 outermost copies):");
        for (int i = 0; i < Math.min(30, w.size()); i++) {
            sb.append(String.format("%n    %,8d  %s", w.get(i).getValue().get() * 64, w.get(i).getKey()));
        }
        return sb.toString();
    }

    private Card azGetLKICopyBuilt(Map<Integer, Card> cachedMap) {
        if (AZ_LKI_WHO && AZ_LKI_DEPTH.get()[0] == 0 && (AZ_LKI_WHO_N.incrementAndGet() & 63) == 0) {
            StackWalker.getInstance().walk(st -> st.map(f -> f.getClassName().substring(f.getClassName().lastIndexOf('.') + 1)
                    + "." + f.getMethodName()).filter(f -> !f.startsWith("CardCopyService.")).limit(3)
                    .reduce((x, y) -> x + " < " + y)).ifPresent(k -> AZ_LKI_WHO_BY.computeIfAbsent(k,
                    x -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet());
        }
        final int[] d = AZ_LKI_DEPTH.get();
        final boolean outermost = d[0]++ == 0;
        if (AZ_LKI_PROBE && outermost && copyFrom != null) {
            final long ep = forge.azbridge.MutationEpoch.current(copyFrom.getGame());
            final long fp = azCardFingerprint(copyFrom);
            final long[] prev = AZ_LKI_SEEN.put(copyFrom, new long[]{ep, fp});
            AZ_LKI_N.incrementAndGet();
            if (prev != null) {
                if (prev[0] == ep) {
                    AZ_LKI_SAME_EPOCH.incrementAndGet();
                }
                if (prev[1] == fp) {
                    AZ_LKI_SAME_CARD.incrementAndGet();
                }
            }
        }
        final long t0 = outermost ? System.nanoTime() : 0L;
        try {
            // *** A PERMANENT DURING COMBAT. *** The copy then also records the card's combat relations and registers
            // itself with the combat (Combat.saveLKI). The relations join the key (azCombatKey), and a hit redoes the
            // registration; what the copy recorded refers to the live combat objects, so it stays equivalent.
            final forge.game.combat.Combat azCombat = copyFrom == null || copyFrom.getGame() == null ? null
                    : copyFrom.getGame().getCombat();
            final boolean inCombat = azCombat != null && copyFrom.isPermanent();
            if (AZ_LKI_MISSPROBE && outermost && copyFrom != null) {
                azMissProbe(copyFrom, inCombat);
            }
            if (AZ_LKI_CACHE && outermost && copyFrom != null) {
                final long srcFp = azKey(copyFrom, inCombat ? azCombat : null);
                final java.util.Map<Card, LkiEntry> azMap = AZ_LKI_CACHE_MAP.get();
                final LkiEntry e = azMap.get(copyFrom);
                if (e != null && e.srcFp == srcFp && e.copy != null) {
                    if (AZ_LKI_CACHE_AUDIT) {
                        AZ_LKIC_CHECKED.incrementAndGet();
                        if (azCopyFingerprint(e.copy) != e.copyFp) {
                            AZ_LKIC_MUTATED.incrementAndGet();
                            final long[] now = azCardParts(e.copy);
                            for (int i = 0; i < now.length; i++) {
                                if (e.copyParts != null && now[i] != e.copyParts[i]) {
                                    AZ_LKI_FIELD.computeIfAbsent(AZ_LKI_PARTS[i],
                                            k -> new java.util.concurrent.atomic.AtomicLong())
                                            .incrementAndGet();
                                }
                            }
                        }
                    }
                    AZ_LKIC_HITS.incrementAndGet();
                    if (cachedMap != null) {
                        cachedMap.put(copyFrom.getId(), e.copy);
                    }
                    if (inCombat) {
                        azCombat.saveLKI(e.copy);        // the registration a fresh copy makes; its record is kept
                    }
                    return e.copy;
                }
                final Card fresh = azGetLKICopy(cachedMap);
                final LkiEntry ne = new LkiEntry();
                ne.srcFp = srcFp;
                ne.copy = fresh;
                ne.copyFp = AZ_LKI_CACHE_AUDIT && fresh != null ? azCopyFingerprint(fresh) : 0L;
                // *** IS THE INSTRUMENT ITSELF STABLE? ***
                // The audit reported most handed-out copies "mutated", which is high enough to
                // suspect the fingerprint rather than the object. Computing it TWICE back to back,
                // with nothing in between, separates the two: a difference here is the fingerprint
                // being unstable on a detached copy (a lazily-built cache, an identity that is
                // computed on demand), not anyone mutating LKI.
                if (AZ_LKI_CACHE_AUDIT && fresh != null) {
                    ne.copyParts = azCardParts(fresh);
                    AZ_LKIC_SELFCHECK.incrementAndGet();
                    if (azCopyFingerprint(fresh) != ne.copyFp) {
                        AZ_LKIC_UNSTABLE.incrementAndGet();
                    }
                }
                azMap.put(copyFrom, ne);
                AZ_LKIC_MISSES.incrementAndGet();
                return fresh;
            }
            return azGetLKICopy(cachedMap);
        } finally {
            if (--d[0] == 0) {
                AZ_LKI_NANOS.addAndGet(System.nanoTime() - t0);
                AZ_LKI_CALLS.incrementAndGet();
                if (forge.azbridge.Sampler.LKI_TALLY) {
                    forge.azbridge.Sampler.lkiCaller();
                }
            }
        }
    }

    private Card azGetLKICopy(Map<Integer, Card> cachedMap) {
        // AZ BRIDGE PATCH: mark the thread as building an LKI snapshot (HeadlessView.LKI_DEPTH).
        final int[] azDepth = forge.azbridge.HeadlessView.LKI_DEPTH.get();
        azDepth[0]++;
        try {
            return azGetLKICopy0(cachedMap);
        } finally {
            azDepth[0]--;
        }
    }

    private Card azGetLKICopy0(Map<Integer, Card> cachedMap) {
        if (copyFrom == null) {
            return null;
        }
        Card cachedCard = cachedMap.get(copyFrom.getId());
        if (cachedCard != null) {
            return cachedCard;
        }

        String msg = "CardUtil:getLKICopy copy object";
        Breadcrumb bread = new Breadcrumb(msg);
        bread.setData("Card", copyFrom.getName());
        bread.setData("CardState", copyFrom.getCurrentStateName().toString());
        bread.setData("Player", copyFrom.getController().getName());
        Sentry.addBreadcrumb(bread);

        final Card newCopy;
        if(copyFrom instanceof DetachedCardEffect)
            newCopy = new DetachedCardEffect((DetachedCardEffect) copyFrom, false);
        else
            newCopy = new Card(copyFrom.getId(), copyFrom.getPaperCard(), copyFrom.getGame(), null);
        cachedMap.put(copyFrom.getId(), newCopy);
        newCopy.setSetCode(copyFrom.getSetCode());
        newCopy.setOwner(copyFrom.getOwner());
        newCopy.setController(copyFrom.getController(), 0);
        newCopy.setCommander(copyFrom.isCommander());
        newCopy.setCollectible(copyFrom.isCollectible());

        // needed to ensure that the LKI object has correct CMC info no matter what state the original card was in
        // (e.g. Scrap Trawler + transformed Harvest Hand)
        newCopy.setLKICMC(copyFrom.getCMC());
        // used for the purpose of cards that care about the zone the card was known to be in last
        newCopy.setLastKnownZone(copyFrom.getLastKnownZone());
        // copy EffectSource for description
        newCopy.setEffectSource(getLKICopy(copyFrom.getEffectSource(), cachedMap));

        if (copyFrom.isFlipCard()) {
            newCopy.getState(CardStateName.Original).copyFrom(copyFrom.getState(CardStateName.Original), true);
            newCopy.addAlternateState(CardStateName.Flipped, false);
            newCopy.getState(CardStateName.Flipped).copyFrom(copyFrom.getState(CardStateName.Flipped), true);
        } else if (copyFrom.isTransformable()) {
            newCopy.getState(CardStateName.Original).copyFrom(copyFrom.getState(CardStateName.Original), true);
            newCopy.addAlternateState(CardStateName.Backside, false);
            newCopy.getState(CardStateName.Backside).copyFrom(copyFrom.getState(CardStateName.Backside), true);
        } else if (copyFrom.hasState(CardStateName.Secondary)) {
            newCopy.getState(CardStateName.Original).copyFrom(copyFrom.getState(CardStateName.Original), true);
            newCopy.addAlternateState(CardStateName.Secondary, false);
            newCopy.getState(CardStateName.Secondary).copyFrom(copyFrom.getState(CardStateName.Secondary), true);
        } else if (copyFrom.hasState(CardStateName.PreparedSpell)) {
            newCopy.getState(CardStateName.Original).copyFrom(copyFrom.getState(CardStateName.Original), true);
            newCopy.addAlternateState(CardStateName.PreparedSpell, false);
            newCopy.getState(CardStateName.PreparedSpell).copyFrom(copyFrom.getState(CardStateName.PreparedSpell), true);
        } else if (copyFrom.isSplitCard()) {
            newCopy.getState(CardStateName.Original).copyFrom(copyFrom.getState(CardStateName.Original), true);
            newCopy.addAlternateState(CardStateName.LeftSplit, false);
            newCopy.getState(CardStateName.LeftSplit).copyFrom(copyFrom.getState(CardStateName.LeftSplit), true);
            newCopy.addAlternateState(CardStateName.RightSplit, false);
            newCopy.getState(CardStateName.RightSplit).copyFrom(copyFrom.getState(CardStateName.RightSplit), true);
        } else {
            newCopy.getCurrentState().copyFrom(copyFrom.getState(copyFrom.getFaceupCardStateName()), true);
        }
        newCopy.setFlipped(copyFrom.isFlipped());
        newCopy.setBackSide(copyFrom.isBackSide());
        if (newCopy.hasAlternateState()) {
            newCopy.setState(copyFrom.getCurrentStateName(), false, true);
        }
        if (copyFrom.isFaceDown()) {
            newCopy.turnFaceDownNoUpdate();
            newCopy.setType(new CardType(copyFrom.getFaceDownState().getType()));
        }
        // prevent StackDescription from revealing face
        newCopy.updateStateForView();

        /*
        if (in.isCloned()) {
            newCopy.addAlternateState(CardStateName.Cloner, false);
            newCopy.getState(CardStateName.Cloner).copyFrom(in.getState(CardStateName.Cloner), true);
        }
        */

        newCopy.setGamePieceType(copyFrom.getGamePieceType());
        newCopy.setTokenCard(copyFrom.isTokenCard());
        newCopy.setEmblem(copyFrom.isEmblem());

        // lock in the current P/T
        newCopy.setBasePower(copyFrom.getCurrentPower());
        newCopy.setBaseToughness(copyFrom.getCurrentToughness());

        // extra copy PT boost
        newCopy.setPTBoost(copyFrom.getPTBoostTable());

        newCopy.copyFrom(copyFrom);
        newCopy.setCounters(HashMultiset.create(copyFrom.getCounters()));

        newCopy.setColor(copyFrom.getColor());
        newCopy.setPhasedOut(copyFrom.getPhasedOut());
        newCopy.setTapped(copyFrom.isTapped());
        newCopy.setTributed(copyFrom.isTributed());
        newCopy.setUnearthed(copyFrom.isUnearthed());
        newCopy.setMonstrous(copyFrom.isMonstrous());
        newCopy.setRenowned(copyFrom.isRenowned());
        newCopy.setSolved(copyFrom.isSolved());
        newCopy.setPromisedGift(copyFrom.getPromisedGift());
        newCopy.setSaddled(copyFrom.isSaddled());
        if (newCopy.isSaddled()) newCopy.setSaddledByThisTurn(copyFrom.getSaddledByThisTurn());
        if (copyFrom.isSuspected()) {
            newCopy.setSuspectedStatic(copyFrom.getSuspectedStatic().copy(newCopy, true));
        }

        newCopy.setDamageHistory(copyFrom.getDamageHistory());
        newCopy.setDamageReceivedThisTurn(copyFrom.getDamageReceivedThisTurn());
        newCopy.setExcessDamageReceivedThisTurn(copyFrom.getExcessDamageThisTurn());

        // these are LKI already
        newCopy.getBlockedThisTurn().addAll(copyFrom.getBlockedThisTurn());
        newCopy.getBlockedByThisTurn().addAll(copyFrom.getBlockedByThisTurn());

        newCopy.setAttachedCards(getLKICopyList(copyFrom.getAttachedCards(), cachedMap));
        newCopy.setEntityAttachedTo(getLKICopy(copyFrom.getEntityAttachedTo(), cachedMap));

        newCopy.setCopiedPermanent(copyFrom.getCopiedPermanent());

        newCopy.setHaunting(copyFrom.getHaunting());
        for (final Card haunter : copyFrom.getHauntedBy()) {
            newCopy.addHauntedBy(haunter, false);
        }

        newCopy.setIntensity(copyFrom.getIntensity(false));
        // Don't re-apply perpetual effects - they're already copied via copyFrom().
        // Re-applying would create duplicate ReplacementEffect objects that cause
        // infinite recursion in getReplacementList for "enters tapped" effects.
        newCopy.setPerpetual(copyFrom, false);

        newCopy.addRemembered(copyFrom.getRemembered());
        newCopy.addImprintedCards(copyFrom.getImprintedCards());
        newCopy.setChosenCards(copyFrom.getChosenCards());

        newCopy.setChosenType(copyFrom.getChosenType());
        newCopy.setChosenType2(copyFrom.getChosenType2());
        newCopy.setNamedCards(Lists.newArrayList(copyFrom.getNamedCards()));
        newCopy.setChosenColors(Lists.newArrayList(copyFrom.getChosenColors()));
        if (copyFrom.hasChosenNumber()) {
            newCopy.setChosenNumber(copyFrom.getChosenNumber());
        }
        newCopy.setChosenEvenOdd(copyFrom.getChosenEvenOdd());

        // for getReplacementList (run after setChangedCardKeywords for caching)
        newCopy.setStoredKeywords(copyFrom.getStoredKeywords(), true);
        newCopy.setStoredReplacements(copyFrom.getStoredReplacements());

        newCopy.copyChangedTextFrom(copyFrom);
        newCopy.changedCardKeywordsByWord = copyFrom.changedCardKeywordsByWord.copy(newCopy, true);

        newCopy.setGameTimestamp(copyFrom.getGameTimestamp());
        newCopy.setLayerTimestamp(copyFrom.getLayerTimestamp());

        newCopy.setBestowTimestamp(copyFrom.getBestowTimestamp());

        newCopy.setTurnInZone(copyFrom.getTurnInZone());

        newCopy.setForetold(copyFrom.isForetold());
        newCopy.setForetoldCostByEffect(copyFrom.isForetoldCostByEffect());

        newCopy.setPlotted(copyFrom.isPlotted());

        newCopy.setPrepared(copyFrom.getPrepared());

        newCopy.setMeldedWith(getLKICopy(copyFrom.getMeldedWith(), cachedMap));

        // update keyword cache on all states
        for (CardStateName s : newCopy.getStates()) {
            newCopy.updateKeywordsCache(newCopy.getState(s));
        }

        if (copyFrom.getCastSA() != null) {
            SpellAbility castSA = copyFrom.getCastSA().copy(newCopy, true);
            castSA.setLastStateBattlefield(CardCollection.EMPTY);
            castSA.setLastStateGraveyard(CardCollection.EMPTY);
            newCopy.setCastSA(castSA);
        }
        newCopy.setCastFrom(copyFrom.getCastFrom());

        newCopy.setExiledBy(copyFrom.getExiledBy());
        newCopy.setExiledWith(getLKICopy(copyFrom.getExiledWith(), cachedMap));
        newCopy.setExiledSA(copyFrom.getExiledSA());
        newCopy.addExiledCards(copyFrom.getExiledCards());

        newCopy.setDiscarded(copyFrom.wasDiscarded());
        newCopy.setMilled(copyFrom.wasMilled());
        newCopy.setSurveilled(copyFrom.wasSurveilled());

        newCopy.getAbilityActivatedThisTurn().putAll(copyFrom.getAbilityActivatedThisTurn());
        newCopy.getAbilityActivatedThisGame().putAll(copyFrom.getAbilityActivatedThisGame());
        newCopy.getAbilityResolvedThisTurn().putAll(copyFrom.getAbilityResolvedThisTurn());

        if (copyFrom.getGame().getCombat() != null && copyFrom.isPermanent()) {
            newCopy.setCombatLKI(copyFrom.getGame().getCombat().saveLKI(newCopy));
        }

        newCopy.getGoadMap().putAll(copyFrom.getGoadMap());

        return newCopy;
    }

    /** Drop every entry. LeakProbe bisection, and generation-end teardown in serve mode. */
    public static void azClear() {
        AZ_LKI_SEEN.clear();
    }
}
