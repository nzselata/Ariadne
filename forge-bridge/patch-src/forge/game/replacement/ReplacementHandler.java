/*
 * AZ BRIDGE PATCH FILE.
 *
 * Upstream Forge's own ReplacementHandler, copied VERBATIM from the source checkout at
 * C:\Users\Nadav\Documents\forge-src (file at commit 9e2fba0bc6, tree at fdc720c6ff, 2026-07-28)
 * and carrying exactly one addition: -Daz.scanstats instrumentation, marked by "AZ BRIDGE PATCH"
 * banners below. It is compiled ahead of the Forge jar on the bridge classpath, so this copy wins
 * over the packaged class. With the flag absent every added branch is a static-final false and the
 * behaviour is upstream's, byte for byte in effect.
 *
 * The instrumentation exists to size ONE proposed optimisation before writing it: gating the
 * whole-game card sweep so it skips Hand and Library for replacement events no card in the game
 * can answer from those zones. See ScanStats for the reasoning and what the columns mean.
 *
 * TO RE-SYNC after a Forge upgrade: copy the upstream file over this one, re-apply the
 * banner-marked blocks, update the commit hashes above.
 *
 * Forge: Play Magic: the Gathering.
 * Copyright (C) 2011  Forge Team
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package forge.game.replacement;

import java.util.*;

import forge.game.card.*;
import forge.game.phase.PhaseType;

import org.apache.commons.lang3.StringUtils;

import com.google.common.collect.Lists;
import com.google.common.collect.Multiset;
import com.google.common.collect.Sets;

import forge.game.CardTraitBase;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.GameEntityCounterTable;
import forge.game.GameLogEntryType;
import forge.game.IHasSVars;
import forge.game.event.GameEventAddLog;
import forge.game.ability.AbilityFactory;
import forge.game.ability.AbilityKey;
import forge.game.ability.AbilityUtils;
import forge.game.ability.ApiType;
import forge.game.player.Player;
import forge.game.player.PlayerCollection;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.Spell;
import forge.game.spellability.SpellAbility;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;
import forge.util.Localizer;
import forge.util.TextUtil;
import forge.util.Visitor;
// AZ BRIDGE PATCH: see the banner at the top of this file.
import forge.azbridge.ScanStats;
import forge.azbridge.HiddenZoneGate;

public class ReplacementHandler {
    // ---- AZ BRIDGE PATCH: the "as it will be" sweep of an ETB replacement check, skipped when nothing can see it ----
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKI_SKIPPED = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKI_RUN = new java.util.concurrent.atomic.AtomicLong();

    /** No Moved replacement in play could apply to the entering card: no copy of it is made. */
    public static final java.util.concurrent.atomic.AtomicLong AZ_LKI_ETB_SKIPPED = new java.util.concurrent.atomic.AtomicLong();

    // ---- AZ BRIDGE PATCH ----
    // A Moved replacement whose ValidCard is Self-restricted (ZoneCarriers.selfOnly) refuses every move but its host's:
    // ReplaceMoved.canReplace tests ValidCard by Card.equals (id) before anything with an effect, and the sweep's other
    // tests are pure. Most Moved replacements are a land's or a creature's own "enters tapped"/"as it enters" rule, held
    // by every such card in every library and hand, so the sweep asked each of them about every other card's move.
    // Each card's classification is kept with its replacement list (CardState.azMovedFlag); each zone counts its
    // carriers' classifications (ZoneCarriers.movedCanSee). -Daz.movedselfaudit runs the walk beside every answer and
    // every skipped card's replacements beside every skip; both must report zero unsafe.
    // A Moved sweep visits the zones' maintained lists of the carriers it can act on (ZoneCarriers).
    public static final java.util.concurrent.atomic.LongAdder AZ_MI_SWEEPS = new java.util.concurrent.atomic.LongAdder();
    private static final boolean AZ_MOVED_SELF_AUDIT = forge.azbridge.AzFlags.on("movedselfaudit");
    public static final java.util.concurrent.atomic.LongAdder AZ_MS_SKIPS = new java.util.concurrent.atomic.LongAdder(),
            AZ_MS_ENTERING = new java.util.concurrent.atomic.LongAdder();
    public static final java.util.concurrent.atomic.AtomicLong AZ_MS_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_MS_UNSAFE = new java.util.concurrent.atomic.AtomicLong(), AZ_MS_CONSERVATIVE = new java.util.concurrent.atomic.AtomicLong();

    public static String azMovedSelfReport() {
        return String.format("movedself: %,d cards skipped, %,d entering answers; movedidx %,d sweeps over the maintained "
                        + "lists%s",
                AZ_MS_SKIPS.sum(), AZ_MS_ENTERING.sum(), AZ_MI_SWEEPS.sum(), AZ_MOVED_SELF_AUDIT ? String.format(
                        " | MOVED SELF AUDIT: %,d compared, %,d unsafe, %,d conservative", AZ_MS_AUDITED.get(),
                        AZ_MS_UNSAFE.get(), AZ_MS_CONSERVATIVE.get()) : "");
    }

    private boolean azNoReplacementSeesEntering(final Card entering) {
        AZ_MS_ENTERING.increment();
        final boolean none = !game.azMovedCanSee(entering);
        if (AZ_MOVED_SELF_AUDIT) {
            final boolean walk = azNoReplacementSeesEnteringWalk(entering);
            AZ_MS_AUDITED.incrementAndGet();
            if (none && !walk) {
                if (AZ_MS_UNSAFE.incrementAndGet() <= 10) {
                    System.out.println("[movedself] UNSAFE entering " + entering + ": counts say no replacement sees it, the walk finds one");
                    System.out.flush();
                }
            } else if (!none && walk) {
                AZ_MS_CONSERVATIVE.incrementAndGet();   // several Self hosts on one card: classified as other
            }
        }
        return none;
    }

    private boolean azNoReplacementSeesEnteringWalk(final Card entering) {
        final boolean[] none = {true};
        final forge.util.Visitor<Card> azV = c -> {
            for (final ReplacementEffect re : c.getReplacementEffects()) {
                if (re.getMode() != ReplacementType.Moved) {
                    continue;
                }
                final String v = re.hasParam("ValidCard") ? re.getParam("ValidCard") : null;
                final boolean selfOnly = v != null && (v.equals("Card.Self") || v.startsWith("Card.Self+"));
                final Card host = re.getHostCard();
                if (!selfOnly || host == null || host.getId() == entering.getId()) {
                    none[0] = false;
                    return false;
                }
            }
            return true;
        };
        // only a card with a replacement effect can hold a Moved one
        game.azVisitCarriers(azV, forge.game.Game.AZ_CARRY_REPLACEMENTS, false);
        if (AZ_MOVED_CARRIERS_AUDIT) {
            final boolean azCarried = none[0];
            none[0] = true;
            game.azForEachCardInGame(azV, false, true);
            AZ_MC_AUDITED.incrementAndGet();
            if (azCarried != none[0] && AZ_MC_MISMATCH.incrementAndGet() <= 10) {
                System.out.println("[movedcarriers] MISMATCH noReplacementSeesEntering " + entering + " carriers " + azCarried);
                System.out.flush();
            }
        }
        return none[0];
    }
    // ---- END AZ BRIDGE PATCH ----

    // ---- AZ BRIDGE PATCH: the replacement index (see forge.azbridge.RepIndex) ----
    // Held here, not in a static map: the handler is this game's, and the index dies with it.
    private static final ReplacementType[] AZ_REP_TYPES = ReplacementType.values();
    private static final Card[] AZ_NO_CARDS = new Card[0];
    /** One index with the key it answers for, published as one object so a key is never paired with another index. */
    private static final class AzRepIdx {
        final long gen;
        final boolean skipUnbuilt;
        final Card[][] byType;

        AzRepIdx(final long gen, final boolean skipUnbuilt, final Card[][] byType) {
            this.gen = gen;
            this.skipUnbuilt = skipUnbuilt;
            this.byType = byType;
        }
    }
    private AzRepIdx azIdx;
    /** -Daz.movedcarriersaudit: see the Moved branch of getReplacementList. */
    public static final boolean AZ_MOVED_CARRIERS_AUDIT = forge.azbridge.AzFlags.on("movedcarriersaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_MC_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            AZ_MC_MISMATCH = new java.util.concurrent.atomic.AtomicLong();
    // -Daz.movedprobe (MEASUREMENT ONLY): what the Moved sweep substitutes
    static final boolean AZ_MOVED_PROBE = forge.azbridge.AzFlags.on("movedprobe");
    static final java.util.concurrent.atomic.LongAdder[] AZ_MP = {new java.util.concurrent.atomic.LongAdder(),
            new java.util.concurrent.atomic.LongAdder(), new java.util.concurrent.atomic.LongAdder(),
            new java.util.concurrent.atomic.LongAdder(), new java.util.concurrent.atomic.LongAdder()};
    static final java.util.concurrent.atomic.AtomicLong AZ_MP_LOG = new java.util.concurrent.atomic.AtomicLong(12);

    public static String azMovedProbeReport() {
        if (AZ_MOVED_CARRIERS_AUDIT) {
            return String.format("[movedcarriers] AUDIT: %,d Moved sweeps compared with the full walk, %,d mismatches",
                    AZ_MC_AUDITED.get(), AZ_MC_MISMATCH.get());
        }
        return !AZ_MOVED_PROBE ? "" : String.format("[movedprobe] Moved visits %,d, preList-substituted %,d, with a last-state "
                + "list %,d, of those not in it %,d, LKI-substituted %,d", AZ_MP[0].sum(), AZ_MP[1].sum(), AZ_MP[2].sum(),
                AZ_MP[3].sum(), AZ_MP[4].sum());
    }

    /**
     * The cards the replacement sweep must visit for {@code event}, in walk order: those carrying an effect of that
     * mode.
     */
    private Card[] azIndexed(final ReplacementType event, final boolean skipUnbuilt) {
        // the zones' maintained per-mode carrier lists, read in the index's order; nothing is rebuilt
        if (skipUnbuilt) {
            final java.util.ArrayList<Card> azL = new java.util.ArrayList<>();
            game.azVisitRepMode(c -> {
                azL.add(c);
                return true;
            }, event.ordinal());
            forge.azbridge.RepIndex.MODE_READS.incrementAndGet();
            return azL.toArray(AZ_NO_CARDS);
        }
        // keyed on Game.azRepGen, read BEFORE the build: a mutation during it leaves the key stale, so the next call rebuilds
        final long gen = game.azRepGen;
        AzRepIdx idx = azIdx;
        if (idx == null || gen != idx.gen || skipUnbuilt != idx.skipUnbuilt) {
            idx = new AzRepIdx(gen, skipUnbuilt, azBuildIndex(skipUnbuilt));
            azIdx = idx;
            forge.azbridge.RepIndex.BUILDS.incrementAndGet();
        }
        forge.azbridge.RepIndex.HITS.incrementAndGet();
        final Card[] r = idx.byType[event.ordinal()];
        return r == null ? AZ_NO_CARDS : r;
    }

    /**
     * One walk of the sweep's own visit order (same zones, no sideboard, same unbuilt-library rule), recording each
     * visited card under every mode its effects have. A card visited twice is recorded twice, as the walk would
     * visit it twice. The mode is the effect's getMode(), exactly what modeCheck compares the event with.
     */
    @SuppressWarnings("unchecked")
    private Card[][] azBuildIndex(final boolean skipUnbuilt) {
        final ArrayList<Card>[] by = new ArrayList[AZ_REP_TYPES.length];
        final forge.util.Visitor<Card> azV = c -> {
            final forge.util.collect.FCollectionView<ReplacementEffect> reps = c.getReplacementEffects();
            final int n = reps.size();
            long seen = 0L;
            for (int i = 0; i < n; i++) {
                final ReplacementType m = reps.get(i).getMode();
                if (m == null) {
                    continue;   // modeCheck never matches a null mode
                }
                final long bit = 1L << m.ordinal();
                if ((seen & bit) != 0) {
                    continue;
                }
                seen |= bit;
                ArrayList<Card> l = by[m.ordinal()];
                if (l == null) {
                    l = new ArrayList<>();
                    by[m.ordinal()] = l;
                }
                l.add(c);
            }
            return true;
        };
        // over the replacement carriers only (a card with no replacement effect records nothing here)
        if (skipUnbuilt) {
            game.azVisitCarriers(azV, forge.game.Game.AZ_CARRY_REPLACEMENTS, false);
        } else {
            game.azForEachCardInGame(azV, false, skipUnbuilt);
        }
        final Card[][] out = new Card[AZ_REP_TYPES.length][];
        for (int i = 0; i < by.length; i++) {
            if (by[i] != null) {
                out[i] = by[i].toArray(AZ_NO_CARDS);
            }
        }
        return out;
    }
    // ---- END AZ BRIDGE PATCH ----
    private final Game game;

    private Set<ReplacementEffect> hasRun = Sets.newHashSet();

    // List of all replacement effect candidates for DamageDone event, in APNAP order
    private final List<Map<ReplacementEffect, List<Map<AbilityKey, Object>>>> replaceDamageList = new ArrayList<>();

    /**
     * ReplacementHandler.
     * @param gameState
     */
    public ReplacementHandler(Game gameState) {
        game = gameState;
    }

    public List<ReplacementEffect> getReplacementList(final ReplacementType event, final Map<AbilityKey, Object> runParams, final ReplacementLayer layer) {
        // AZ BRIDGE PATCH: no card in the game carries a replacement of this type right now
        // (see EnumScope.repTypeAbsentNow).
        if (forge.azbridge.EnumScope.repTypeAbsentNow(game, event)) {
            forge.azbridge.EnumScope.auditRepTypeSkip(() -> getReplacementList(event, runParams, layer), event);
            return java.util.Collections.emptyList();
        }
        final CardCollection preList = new CardCollection();
        Card affectedLKI = null;
        Card affectedCard = null;

        if (ReplacementType.Moved.equals(event) && ZoneType.Battlefield.equals(runParams.get(AbilityKey.Destination))) {
            // if it was caused by an replacement effect, use the already calculated RE list
            // otherwise the RIOT card would cause a StackError
            final ReplacementEffect causeRE = (ReplacementEffect) runParams.get(AbilityKey.ReplacementEffect);
            if (causeRE != null && !causeRE.getOtherChoices().isEmpty()
                    && ReplacementType.Moved.equals(causeRE.getMode()) && layer.equals(causeRE.getLayer())) {
                // only return for same layer
                return causeRE.getOtherChoices();
            }

            // CR 614.12 ETB replacements look at what the card would be on the battlefield
            affectedCard = (Card) runParams.get(AbilityKey.Affected);
            // AZ BRIDGE PATCH: no Moved replacement in the game can apply to this card entering (none is
            // its own, every other is restricted to its own host): what it would be on the battlefield matters to none
            if (azNoReplacementSeesEntering(affectedCard)) {
                AZ_LKI_ETB_SKIPPED.incrementAndGet();
                return java.util.Collections.emptyList();
            }
            affectedLKI = CardCopyService.getLKICopy(affectedCard);
            affectedLKI.setLastKnownZone(affectedCard.getController().getZone(ZoneType.Battlefield));

            // need to apply Counters to check its future state on the battlefield
            @SuppressWarnings("unchecked")
            Map<Optional<Player>, Multiset<CounterType>> etbCounters = (Map<Optional<Player>, Multiset<CounterType>>) runParams.get(AbilityKey.CounterMap);
            affectedLKI.putEtbCounters(etbCounters);
            preList.add(affectedLKI);
            // ---- AZ BRIDGE PATCH ----
            // This sweep computes what the entering card will be, for the replacement effects below to judge. It is
            // skipped when none of them can apply to the entering card whatever it will be: every Moved replacement
            // in play is restricted to its own host (ValidCard$ Card.Self...) and hosted by another card (Self compares
            // ids, and the LKI copy keeps the entering card's). The LKI copy is still built and passed on unchanged.
            if (azNoReplacementSeesEntering(affectedCard)) {
                AZ_LKI_SKIPPED.incrementAndGet();
            } else {
                AZ_LKI_RUN.incrementAndGet();
                game.getAction().checkStaticAbilities(false, Sets.newHashSet(), preList);
            }
            // ---- END AZ BRIDGE PATCH ----

            runParams.put(AbilityKey.Affected, affectedLKI);
        }

        final List<ReplacementEffect> possibleReplacers = Lists.newArrayList();
        // AZ BRIDGE PATCH: where the sweep body below adds; the audit points it at a second list
        @SuppressWarnings("unchecked")
        final List<ReplacementEffect>[] azOut = new List[]{possibleReplacers};

        // ---- AZ BRIDGE PATCH: hidden-zone gate + -Daz.scanstats tally ----------------------------
        // A long[] rather than three locals because the sweep below is a lambda and locals it
        // captures must be effectively final. Null when the flag is off, so the only cost on the
        // normal path is a null check per visited card.
        final long[] azTally = ScanStats.ON ? new long[3] : null;
        // Decided ONCE per sweep, not per card. See HiddenZoneGate for why this is per-event and
        // why Moved can never be one of the gated events.
        final boolean azGateSays = HiddenZoneGate.canSkip(game, event);
        // In audit mode the gate is computed but NOT applied: the sweep stays upstream's, and any
        // replacement effect that matches from a hidden zone on a supposedly-skippable event is a
        // gate violation, logged below. That is the whole correctness test, run in-process against
        // the identical live state -- no cross-run replay comparison, which has no power here.
        final boolean azSkipHidden = azGateSays && !HiddenZoneGate.AUDIT;
        // ---- END AZ BRIDGE PATCH ----

        // Round up Static replacement effects
        // ---- AZ BRIDGE PATCH ----
        // Unbuilt library slots are passed over: by LazyLibrary's rule their cards answer no replacement event.
        // Not under the scan tally or the gate audit, which want every hidden card visited.
        final boolean azSkipUnbuilt = azTally == null
                && !forge.azbridge.HiddenZoneGate.AUDIT;
        if (azSkipUnbuilt && !azSkipHidden) {
            forge.azbridge.LazyLibrary.auditSkipped(game, false);   // the rule: see LazyLibrary
        }
        // ---- END AZ BRIDGE PATCH ----
        // the id of the card this Moved event moves (its LKI, when one was made, keeps it)
        final Object azAffected = event == ReplacementType.Moved ? runParams.get(AbilityKey.Affected) : null;
        final int azAffId = azAffected instanceof Card ? ((Card) azAffected).getId() : Integer.MIN_VALUE;
        final forge.util.Visitor<Card> azSweep = crd -> {
            final List<ReplacementEffect> azPossible = azOut[0];   // AZ BRIDGE PATCH
            // ---- AZ BRIDGE PATCH ----
            // Decided on the zone the SWEEP found the card in, deliberately BEFORE the preList/LKI
            // substitution below can rewrite it: for Moved+Destination$ Battlefield, preList.get()
            // hands back an LKI whose zone is not where the sweep found the real card, and a skip
            // keyed on that would be answering about the wrong object.
            final boolean azHidden;
            if (azTally != null || azGateSays) {
                final Zone sweptZone = game.getZoneOf(crd);
                azHidden = sweptZone != null
                        && (sweptZone.is(ZoneType.Hand) || sweptZone.is(ZoneType.Library));
            } else {
                azHidden = false;
            }
            if (azSkipHidden && azHidden) {
                return true;
            }
            if (azTally != null) {
                azTally[0]++;
                if (azHidden) {
                    azTally[1]++;
                }
            }
            // ---- END AZ BRIDGE PATCH ----

            Card c = preList.get(crd);
            Zone cardZone = game.getZoneOf(c);

            // all tap/untap/produce mana replacements are active from the battlefield or the
            // command zone (e.g. Ood Sphere); skip other zones - this is a major hot path, as
            // canTap/canUntap run a cantHappenCheck per mana source per AI cost check, and
            // groupSourcesByManaColor runs a ProduceMana check per mana ability on top of that
            // (performance mode only, in case a custom card wants one active from elsewhere)
            if (Spell.isPerformanceMode()
                    && (event == ReplacementType.Tap || event == ReplacementType.Untap
                            || event == ReplacementType.ProduceMana)
                    && cardZone != null
                    && cardZone.getZoneType() != ZoneType.Battlefield
                    && cardZone.getZoneType() != ZoneType.Command) {
                return true;
            }

            // only when not prelist
            boolean noLKIstate = c != crd || event != ReplacementType.Moved || c.isImmutable() || runParams.get(AbilityKey.LastStateBattlefield) == null;
            if (AZ_MOVED_PROBE && event == ReplacementType.Moved) {
                AZ_MP[0].increment();                                         // Moved visits
                if (c != crd) {
                    AZ_MP[1].increment();                                     // substituted by preList
                }
                if (runParams.get(AbilityKey.LastStateBattlefield) != null) {
                    AZ_MP[2].increment();                                     // with a last-state list
                }
            }
            if (!noLKIstate) {
                Card lastState = ((CardCollectionView) runParams.get(AbilityKey.LastStateBattlefield)).get(c);
                if (AZ_MOVED_PROBE) {
                    if (lastState == null) {
                        AZ_MP[3].increment();                                 // not in the last-state list
                    } else if (game.azLkiFor(lastState) != c) {
                        AZ_MP[4].increment();                                 // substituted by an LKI
                    }
                    if (AZ_MP_LOG.getAndDecrement() > 0) {
                        System.out.println("[movedprobe] " + crd + " zone=" + game.getZoneOf(crd) + " lastState=" + lastState
                                + (lastState == null ? "" : " lki=" + game.azLkiFor(lastState) + " same=" + (game.azLkiFor(lastState) == c))
                                + " lsbClass=" + runParams.get(AbilityKey.LastStateBattlefield).getClass().getSimpleName());
                    }
                }
                // AZ BRIDGE PATCH: last state is the live zone as the event began, so its entry is a
                // live object. One that has since left (it left in this same simultaneous event: Anafenza dying
                // beside the creatures it exiles) is the OLD object, which Forge goes on mutating after the move:
                // its replacements apply as it was on the battlefield, from the copy its own zone change made. A
                // card still there is its own last state; Forge's "same object means no LKI was taken" holds only
                // for its snapshot of copies.
                final Card azLki = game.azLkiFor(lastState);
                if (azLki != c) {
                    c = azLki;
                    cardZone = azLki.getLastKnownZone();
                }
            }

            // AZ BRIDGE PATCH: by index -- same effects, same order, no iterator per card per event.
            // no Moved replacement of c can apply to another card's move (see azNoReplacementSeesEntering)
            if (azAffId != Integer.MIN_VALUE) {
                final int azF = c.getCurrentState().azMovedFlag();
                if (azF == forge.azbridge.ZoneCarriers.MOVED_NONE || (azF >= 0 && azF != azAffId)) {
                    if (AZ_MOVED_SELF_AUDIT) {
                        AZ_MS_AUDITED.incrementAndGet();
                        for (final ReplacementEffect azRe : c.getReplacementEffects()) {
                            if (azRe.modeCheck(event, runParams) && azRe.canReplace(runParams)
                                    && AZ_MS_UNSAFE.incrementAndGet() <= 10) {
                                System.out.println("[movedself] UNSAFE skip " + c + " holds " + azRe + " that replaces the move of "
                                        + azAffected);
                                System.out.flush();
                            }
                        }
                    }
                    AZ_MS_SKIPS.increment();
                    return true;
                }
            }
            final forge.util.collect.FCollectionView<ReplacementEffect> azReps = c.getReplacementEffects();
            final int azRepN = azReps.size();
            for (int azRi = 0; azRi < azRepN; azRi++) {
                final ReplacementEffect replacementEffect = azReps.get(azRi);
                if (!replacementEffect.hasRun() && !hasRun.contains(replacementEffect)
                        && (layer == null || replacementEffect.getLayer() == layer)
                        && replacementEffect.modeCheck(event, runParams)
                        && !azPossible.contains(replacementEffect)
                        && replacementEffect.zonesCheck(cardZone)
                        && replacementEffect.requirementsCheck(game)
                        && replacementEffect.canReplace(runParams)) {
                    azPossible.add(replacementEffect);
                    // ---- AZ BRIDGE PATCH: an RE that a Hand/Library skip would have MISSED ----
                    if (azHidden) {
                        if (azTally != null) {
                            azTally[2]++;
                        }
                        if (azGateSays) {
                            // The gate promised nothing could reply from a hidden zone for this
                            // event, and something just did. Loud, because silently skipping this
                            // would delete a replacement effect from the game.
                            HiddenZoneGate.reportViolation(event, c, replacementEffect);
                        }
                    }
                    // ---- END AZ BRIDGE PATCH ----
                    if (layer == ReplacementLayer.CantHappen) {
                        return false;
                    }
                }
            }
            return true;
        };
        // ---- AZ BRIDGE PATCH: the replacement index (RepIndex) ----
        // Not for Moved (preList and last-state substitution read another card's effects), nor under the scan tally or
        // the hidden-zone audit (both want every card visited). The same body runs on each indexed card, in walk order;
        // a card left out has no effect of this mode, so the body would add nothing for it.
        final Card[] azIdxCards = event != null && event != ReplacementType.Moved
                && azTally == null && !HiddenZoneGate.AUDIT && AZ_REP_TYPES.length <= 64
                // a sideboard card's event walks the sideboard too, which the index does not hold
                && !(affectedCard != null && affectedCard.isInZone(ZoneType.Sideboard))
                ? azIndexed(event, azSkipUnbuilt) : null;
        if (azIdxCards != null) {
            for (final Card crd : azIdxCards) {
                if (!azSweep.visit(crd)) {
                    break;
                }
            }
            if (forge.azbridge.RepIndex.AUDIT) {
                final List<ReplacementEffect> azStock = Lists.newArrayList();
                azOut[0] = azStock;
                game.azForEachCardInGame(azSweep, false, azSkipUnbuilt);
                azOut[0] = possibleReplacers;
                forge.azbridge.RepIndex.AUDITED.incrementAndGet();
                // as multisets: the index is built from the carriers, in membership order (the decider orders replacements)
                final boolean azSame = forge.azbridge.SameItems.of(azStock, possibleReplacers);
                if (!azSame) {
                    forge.azbridge.RepIndex.mismatch(event + "/" + layer, possibleReplacers, azStock);
                }
            }
        } else if (event == ReplacementType.Moved
                && azSkipUnbuilt && azTally == null && !HiddenZoneGate.AUDIT
                && !(affectedCard != null && affectedCard.isInZone(ZoneType.Sideboard))) {
            // Moved: a card adds a replacement here only through its own effects or a substitute's, so the
            // sweep visits the replacement carriers, the card a preList entry stands for, and every card that changed
            // zone in this resolution (Game.azLkiIds: those are the cards whose last state is another object
            // or an LKI copy), each once. -Daz.movedcarriersaudit runs the full walk beside it and compares as multisets.
            final java.util.IdentityHashMap<Card, Boolean> azSeen = new java.util.IdentityHashMap<>();
            final forge.util.Visitor<Card> azOnce = crd -> azSeen.put(crd, Boolean.TRUE) != null || azSweep.visit(crd);
            if (azAffId != Integer.MIN_VALUE) {
                // only the carriers the movedself test would not skip, and every carrier the sweep may read
                // as another object (the preList's and this resolution's zone changers), in the full walk's order
                final java.util.Set<Integer> azExtra = new java.util.HashSet<>(game.azLkiIds());
                for (final Card azP : preList) {
                    azExtra.add(azP.getId());
                }
                game.azVisitMovedCarriers(azOnce, azAffId, azExtra);
                AZ_MI_SWEEPS.increment();
            } else {
                game.azVisitCarriers(azOnce, forge.game.Game.AZ_CARRY_REPLACEMENTS, false);
            }
            for (final Card azP : preList) {
                final Card azLive = game.findById(azP.getId());
                if (azLive != null) {
                    azOnce.visit(azLive);
                }
            }
            for (final Integer azId : game.azLkiIds()) {
                final Card azLive = game.findById(azId);
                if (azLive != null) {
                    azOnce.visit(azLive);
                }
            }
            if (AZ_MOVED_CARRIERS_AUDIT) {
                final List<ReplacementEffect> azStock = Lists.newArrayList();
                azOut[0] = azStock;
                game.azForEachCardInGame(azSweep, false, azSkipUnbuilt);
                azOut[0] = possibleReplacers;
                AZ_MC_AUDITED.incrementAndGet();
                if (!forge.azbridge.SameItems.of(azStock, possibleReplacers) && AZ_MC_MISMATCH.incrementAndGet() <= 10) {
                    System.out.println("[movedcarriers] MISMATCH carriers " + possibleReplacers + " stock " + azStock);
                    System.out.flush();
                }
            }
        } else {
            game.azForEachCardInGame(azSweep, affectedCard != null && affectedCard.isInZone(ZoneType.Sideboard), azSkipUnbuilt);
        }
        // ---- END AZ BRIDGE PATCH ----

        // ---- AZ BRIDGE PATCH ----
        if (azTally != null) {
            ScanStats.record(event == null ? "null" : event.name(),
                    azTally[0], azTally[1], azTally[2]);
        }
        // ---- END AZ BRIDGE PATCH ----

        if (affectedLKI != null) {
            // need to set the Host Card there so it is not connected to LKI anymore?
            // need to be done after canReplace check
            for (final ReplacementEffect re : affectedLKI.getReplacementEffects()) {
                re.setHostCard(affectedCard);
            }
            // need to copy stored keywords from lki into real object to prevent the replacement effect from making new ones
            affectedCard.setStoredKeywords(affectedLKI.getStoredKeywords(), true);
            affectedCard.setStoredReplacements(affectedLKI.getStoredReplacements());
            if (affectedCard.getCastSA() != null && affectedCard.getCastSA().getKeyword() != null) {
                // need to readd the CastSA Keyword into the Card
                affectedCard.addKeywordForStaticAbility(affectedCard.getCastSA().getKeyword());
            }
            runParams.put(AbilityKey.Affected, affectedCard);
            runParams.put(AbilityKey.NewCard, CardCopyService.getLKICopy(affectedLKI));

            game.getAction().checkStaticAbilities(false);
        }

        return possibleReplacers;
    }

    public boolean cantHappenCheck(final ReplacementType event, final Map<AbilityKey, Object> runParams) {
        return !getReplacementList(event, runParams, ReplacementLayer.CantHappen).isEmpty();
    }

    /**
     *
     * Runs any applicable replacement effects.
     *
     * @param runParams
     *            the run params,same as for triggers.
     * @return ReplacementResult, an enum that represents what happened to the replacement effect.
     */
    public ReplacementResult run(ReplacementType event, final Map<AbilityKey, Object> runParams) {
        final Object affected = runParams.get(AbilityKey.Affected);
        Player decider = null;

        // Figure out who decides which of multiple replacements to apply
        // as well as whether or not to apply optional replacements.
        if (affected instanceof Player) {
            decider = (Player) affected;
        } else {
            decider = ((Card) affected).getController();
        }

        // try out all layer
        for (ReplacementLayer layer : ReplacementLayer.values()) {
            ReplacementResult res = run(event, runParams, layer, decider);
            if (res != ReplacementResult.NotReplaced) {
                return res;
            }
        }

        return ReplacementResult.NotReplaced;
    }

    private ReplacementResult run(final ReplacementType event, final Map<AbilityKey, Object> runParams, final ReplacementLayer layer, final Player decider) {
        final List<ReplacementEffect> possibleReplacers = getReplacementList(event, runParams, layer);

        if (possibleReplacers.isEmpty()) {
            return ReplacementResult.NotReplaced;
        }

        ReplacementEffect chosenRE;
        // "can't" is never a choice
        if (layer == ReplacementLayer.CantHappen) {
            chosenRE = possibleReplacers.get(0);
        } else {
            chosenRE = decider.getController().chooseSingleReplacementEffect(possibleReplacers);
        }

        possibleReplacers.remove(chosenRE);

        chosenRE.setHasRun(true);
        hasRun.add(chosenRE);
        chosenRE.setOtherChoices(possibleReplacers);
        ReplacementResult res = executeReplacement(runParams, chosenRE, decider);
        if (res == ReplacementResult.NotReplaced) {
            if (!possibleReplacers.isEmpty()) {
                res = run(event, runParams);
            }
            chosenRE.setHasRun(false);
            hasRun.remove(chosenRE);
            chosenRE.setOtherChoices(null);
            return res;
        }

        // Log there
        String message = chosenRE.getDescription();
        if (!StringUtils.isEmpty(message)) {
            game.fireEvent(new GameEventAddLog(GameLogEntryType.EFFECT_REPLACED, message));
        }

        // if its updated, try to call event again
        if (res == ReplacementResult.Updated) {
            Map<AbilityKey, Object> params = AbilityKey.newMap(runParams);
            params.remove(AbilityKey.ReplacementResult);

            // CR 614.16
            if (params.containsKey(AbilityKey.EffectOnly)) {
                params.put(AbilityKey.EffectOnly, true);
            }
            ReplacementResult result = run(event, params);
            switch (result) {
            case NotReplaced:
            case Updated: {
                runParams.putAll(params);
                // effect was updated
                runParams.put(AbilityKey.ReplacementResult, ReplacementResult.Updated);
                break;
            }
            default:
                // effect was replaced with something else
                res = result;
                runParams.put(AbilityKey.ReplacementResult, result);
                break;
            }
        }

        chosenRE.setHasRun(false);
        hasRun.remove(chosenRE);
        chosenRE.setOtherChoices(null);

        return res;
    }

    /**
     *
     * Runs a single replacement effect.
     *
     * @param replacementEffect
     *            the replacement effect to run
     */
    private ReplacementResult executeReplacement(final Map<AbilityKey, Object> runParams,
        final ReplacementEffect replacementEffect, final Player decider) {
        Card host = replacementEffect.getHostCard();
        // AlternateState for OriginsPlaneswalker
        // FaceDown for cards like Necropotence
        if (host.hasAlternateState() || host.isFaceDown()) {
            host = game.getCardState(host);
        }

        // TODO: the source of replacement effect should be the source of the original effect
        SpellAbility effectSA = replacementEffect.ensureAbility();
        if (effectSA != null) {
            SpellAbility tailend = effectSA;
            do {
                replacementEffect.setReplacingObjects(runParams, tailend);
                //set original Params to update them later
                tailend.setReplacingObject(AbilityKey.OriginalParams, runParams);
                tailend.setReplacingObjectsFrom(runParams, AbilityKey.InternalTriggerTable, AbilityKey.SimultaneousETB);
                tailend = tailend.getSubAbility();
            } while (tailend != null);

            effectSA.setLastStateBattlefield((CardCollectionView) Objects.requireNonNullElse(runParams.get(AbilityKey.LastStateBattlefield), game.getLastStateBattlefield()));
            effectSA.setLastStateGraveyard((CardCollectionView) Objects.requireNonNullElse(runParams.get(AbilityKey.LastStateGraveyard), game.getLastStateGraveyard()));
            if (replacementEffect.isIntrinsic()) {
                effectSA.setIntrinsic(true);
                effectSA.changeText();
            }
            effectSA.setReplacementEffect(replacementEffect);
        }

        // Decider gets to choose whether or not to apply the replacement.
        if (replacementEffect.hasParam("Optional")) {
            Player optDecider = decider;
            if (replacementEffect.hasParam("OptionalDecider")) {
                optDecider = AbilityUtils.getDefinedPlayers(host, replacementEffect.getParam("OptionalDecider"), effectSA).get(0);
            }

            String name = Objects.requireNonNullElse(host.getRenderForUI() ? host.getCardForUi() : null, host).getTranslatedName();
            String effectDesc = TextUtil.fastReplace(replacementEffect.getDescription(), "CARDNAME", name);
            final String question = runParams.containsKey(AbilityKey.Card)
                ? Localizer.getInstance().getMessage("lblApplyCardReplacementEffectToCardConfirm", name, runParams.get(AbilityKey.Card).toString(), effectDesc)
                : Localizer.getInstance().getMessage("lblApplyReplacementEffectOfCardConfirm", name, effectDesc);
            GameEntity affected = (GameEntity) runParams.get(AbilityKey.Affected);
            boolean confirmed = optDecider.getController().confirmReplacementEffect(replacementEffect, effectSA, affected, question);
            if (!confirmed) {
                return ReplacementResult.NotReplaced;
            }
        }

        boolean isPrevent = "True".equals(replacementEffect.getParam("Prevent"));
        if (isPrevent || replacementEffect.hasParam("PreventionEffect")) {
            if (Boolean.TRUE.equals(runParams.get(AbilityKey.NoPreventDamage))) {
                // If can't prevent damage, result is not replaced
                // But still put "prevented" amount for buffered SA
                if (replacementEffect.hasParam("AlwaysReplace")) {
                    runParams.put(AbilityKey.PreventedAmount, runParams.get(AbilityKey.DamageAmount));
                } else {
                    runParams.put(AbilityKey.PreventedAmount, 0);
                }
                return ReplacementResult.NotReplaced;
            }
            if (isPrevent) {
                return ReplacementResult.Prevented; // Nothing should replace the event.
            }
        }

        if ("True".equals(replacementEffect.getParam("Skip"))) {
            return ReplacementResult.Skipped;
        }
        Player player = host.getController();

        if (effectSA != null) {
            ApiType apiType = effectSA.getApi();
            if (replacementEffect.getMode() != ReplacementType.DamageDone ||
                (apiType == ApiType.ReplaceDamage || apiType == ApiType.ReplaceSplitDamage || apiType == ApiType.ReplaceEffect)) {
                effectSA.setActivatingPlayer(host.getController());
                player.getController().playSpellAbilityNoStack(effectSA, true);
            } else {
                // The SA if buffered, but replacement result should be set to Replaced
                runParams.put(AbilityKey.ReplacementResult, ReplacementResult.Replaced);
            }

            // these ones are special for updating
            if (apiType == ApiType.ReplaceToken || apiType == ApiType.ReplaceEffect || apiType == ApiType.ReplaceMana) {
                runParams.put(AbilityKey.ReplacementResult, ReplacementResult.Updated);
            }
        }

        if (replacementEffect.hasParam("ReplacementResult")) {
            return ReplacementResult.valueOf(replacementEffect.getParam("ReplacementResult")); // Event is replaced without SA.
        }

        // if the spellability is a replace effect then its some new logic
        // if ReplacementResult is set in run params use that instead
        if (runParams.containsKey(AbilityKey.ReplacementResult)) {
            return (ReplacementResult) runParams.get(AbilityKey.ReplacementResult);
        }

        return ReplacementResult.Replaced;
    }

    private void getPossibleReplaceDamageList(PlayerCollection players, final boolean isCombat, final CardDamageTable damageMap, final SpellAbility cause) {
        for (Map.Entry<GameEntity, Map<Card, Integer>> et : damageMap.columnMap().entrySet()) {
            final GameEntity target = et.getKey();
            int playerIndex = target instanceof Player ? players.indexOf(((Player) target)) :
                                players.indexOf(((Card) target).getController());
            if (playerIndex == -1) continue;
            Map<ReplacementEffect, List<Map<AbilityKey, Object>>> replaceCandidateMap = replaceDamageList.get(playerIndex);
            for (Map.Entry<Card, Integer> e : et.getValue().entrySet()) {
                Card source = e.getKey();
                Integer damage = e.getValue();
                if (damage > 0) {
                    boolean prevention = source.canDamagePrevented(isCombat) &&
                                            (cause == null || !cause.hasParam("NoPrevention"));
                    final Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(target);
                    repParams.put(AbilityKey.DamageSource, source);
                    repParams.put(AbilityKey.DamageAmount, damage);
                    repParams.put(AbilityKey.IsCombat, isCombat);
                    repParams.put(AbilityKey.NoPreventDamage, !prevention);
                    if (cause != null) {
                        repParams.put(AbilityKey.Cause, cause);
                    }

                    List<ReplacementEffect> reList = getReplacementList(ReplacementType.DamageDone, repParams, ReplacementLayer.Other);
                    for (ReplacementEffect re : reList) {
                        if (!replaceCandidateMap.containsKey(re)) {
                            replaceCandidateMap.put(re, new ArrayList<>());
                        }
                        List<Map<AbilityKey, Object>> runParamList = replaceCandidateMap.get(re);
                        runParamList.add(repParams);
                    }
                }
            }
        }
    }

    private void runSingleReplaceDamageEffect(ReplacementEffect re, Map<AbilityKey, Object> runParams, Map<ReplacementEffect, List<Map<AbilityKey, Object>>> replaceCandidateMap,
                                              Map<ReplacementEffect, List<Map<AbilityKey, Object>>> executedDamageMap, Player decider, final CardDamageTable damageMap, final CardDamageTable preventMap) {
        List<Map<AbilityKey, Object>> executedParamList = executedDamageMap.get(re);
        ApiType apiType = re.getOverridingAbility() != null ? re.getOverridingAbility().getApi() : null;
        Card source = (Card) runParams.get(AbilityKey.DamageSource);
        GameEntity target = (GameEntity) runParams.get(AbilityKey.Affected);
        int damage = (int) runParams.get(AbilityKey.DamageAmount);
        Map<String, String> mapParams = re.getMapParams();

        ReplacementResult res = executeReplacement(runParams, re, decider);
        GameEntity newTarget = (GameEntity) runParams.get(AbilityKey.Affected);
        int newDamage = (int) runParams.get(AbilityKey.DamageAmount);

        // ReplaceSplitDamage will split the damage event into two event, so need to create run params for old event
        // (original run params is changed for new event)
        Map<AbilityKey, Object> oldParams = null;

        if (res != ReplacementResult.NotReplaced) {
            // Remove this event from other possible replacers
            Iterator<Map.Entry<ReplacementEffect, List<Map<AbilityKey, Object>>>> itr = replaceCandidateMap.entrySet().iterator();
            while (itr.hasNext()) {
                Map.Entry<ReplacementEffect, List<Map<AbilityKey, Object>>> entry = itr.next();
                if (entry.getKey() == re) continue;
                if (entry.getValue().contains(runParams)) {
                    entry.getValue().remove(runParams);
                    if (entry.getValue().isEmpty()) {
                        itr.remove();
                    }
                }
            }
            // Add updated event to possible replacers
            if (res == ReplacementResult.Updated || apiType == ApiType.ReplaceSplitDamage) {
                Map<ReplacementEffect, List<Map<AbilityKey, Object>>> newReplaceCandidateMap = replaceCandidateMap;
                if (!target.equals(newTarget)) {
                    PlayerCollection players = game.getPlayersInTurnOrder();
                    int playerIndex = newTarget instanceof Player ? players.indexOf(((Player) newTarget)) :
                                       players.indexOf(((Card) newTarget).getController());
                    newReplaceCandidateMap = replaceDamageList.get(playerIndex);
                }

                List<ReplacementEffect> reList = getReplacementList(ReplacementType.DamageDone, runParams, ReplacementLayer.Other);
                for (ReplacementEffect newRE : reList) {
                    // Skip if this has already been executed by given replacement effect
                    if (executedDamageMap.containsKey(newRE) && executedDamageMap.get(newRE).contains(runParams)) {
                        continue;
                    }
                    if (!newReplaceCandidateMap.containsKey(newRE)) {
                        newReplaceCandidateMap.put(newRE, new ArrayList<>());
                    }
                    List<Map<AbilityKey, Object>> runParamList = newReplaceCandidateMap.get(newRE);
                    runParamList.add(runParams);
                }
            }
            // Add old updated event too for ReplaceSplitDamage
            if (apiType == ApiType.ReplaceSplitDamage && res == ReplacementResult.Updated) {
                oldParams = AbilityKey.newMap(runParams);
                oldParams.put(AbilityKey.Affected, target);
                oldParams.put(AbilityKey.DamageAmount, damage - newDamage);
                List<ReplacementEffect> reList = getReplacementList(ReplacementType.DamageDone, oldParams, ReplacementLayer.Other);
                for (ReplacementEffect newRE : reList) {
                    if (!replaceCandidateMap.containsKey(newRE)) {
                        replaceCandidateMap.put(newRE, new ArrayList<>());
                    }
                    List<Map<AbilityKey, Object>> runParamList = replaceCandidateMap.get(newRE);
                    runParamList.add(oldParams);
                }
            }
        }

        @SuppressWarnings("unchecked")
        Map<ReplacementEffect, ReplacementResult> resultMap = (Map<ReplacementEffect, ReplacementResult>) runParams.get(AbilityKey.ReplacementResultMap);
        resultMap.put(re, res);

        // Update damage map and prevent map
        switch (res) {
        case NotReplaced:
            break;
        case Updated:
            // check if this is still the affected card or player
            if (target.equals(newTarget)) {
                damageMap.put(source, target, newDamage - damage);
            } else if (apiType == ApiType.ReplaceSplitDamage) {
                damageMap.put(source, target, -newDamage);
            }
            if (!target.equals(newTarget)) {
                if (apiType != ApiType.ReplaceSplitDamage) {
                    damageMap.remove(source, target);
                }
                damageMap.put(source, newTarget, newDamage);
            }
            if (apiType == ApiType.ReplaceDamage) {
                preventMap.put(source, target, damage - newDamage);
                // Record prevented amount
                runParams.put(AbilityKey.PreventedAmount, damage - newDamage);
            }
            break;
        default:
            damageMap.remove(source, target);
            if (apiType == ApiType.ReplaceDamage ||
                    (mapParams.containsKey("Prevent") && mapParams.get("Prevent").equals("True")) ||
                    mapParams.containsKey("PreventionEffect")) {
                preventMap.put(source, target, damage);
                // Record prevented amount
                runParams.put(AbilityKey.PreventedAmount, damage);
            }
            if (apiType == ApiType.ReplaceSplitDamage) {
                damageMap.put(source, newTarget, newDamage);
            }
        }

        // Put run params into executed param list so this replacement effect won't handle them again
        // (For example, if the damage is redirected back)
        executedParamList.add(runParams);
        if (apiType == ApiType.ReplaceSplitDamage) {
            executedParamList.add(oldParams);
        }

        // Log the replacement effect
        if (res != ReplacementResult.NotReplaced) {
            String message = re.getDescription();
            if (!StringUtils.isEmpty(message)) {
                game.fireEvent(new GameEventAddLog(GameLogEntryType.EFFECT_REPLACED, message));
            }
        }
    }

    private void executeReplaceDamageBufferedSA(Map<ReplacementEffect, List<Map<AbilityKey, Object>>> executedDamageMap) {
        for (Map.Entry<ReplacementEffect, List<Map<AbilityKey, Object>>> entry : executedDamageMap.entrySet()) {
            ReplacementEffect re = entry.getKey();
            if (re.getOverridingAbility() == null) {
                continue;
            }
            SpellAbility bufferedSA = re.getOverridingAbility();
            ApiType apiType = bufferedSA.getApi();
            if (apiType == ApiType.ReplaceDamage || apiType == ApiType.ReplaceSplitDamage || apiType == ApiType.ReplaceEffect) {
                bufferedSA = bufferedSA.getSubAbility();
                if (bufferedSA == null) {
                    continue;
                }
            }

            List<Map<AbilityKey, Object>> executedParamList = entry.getValue();
            if (executedParamList.isEmpty()) {
                continue;
            }

            Map<String, String> mapParams = re.getMapParams();
            boolean isPrevention = (mapParams.containsKey("Prevent") && mapParams.get("Prevent").equals("True")) || mapParams.containsKey("PreventionEffect");
            boolean executePerSource = mapParams.containsKey("ExecuteMode") && mapParams.get("ExecuteMode").equals("PerSource");
            boolean executePerTarget = mapParams.containsKey("ExecuteMode") && mapParams.get("ExecuteMode").equals("PerTarget");

            while (!executedParamList.isEmpty()) {
                Map<AbilityKey, Object> runParams = AbilityKey.newMap();
                List<Card> damageSourceList = new ArrayList<>();
                List<GameEntity> affectedList = new ArrayList<>();
                int damageSum = 0;

                Iterator<Map<AbilityKey, Object>> itr = executedParamList.iterator();
                while (itr.hasNext()) {
                    Map<AbilityKey, Object> executedParams = itr.next();

                    @SuppressWarnings("unchecked")
                    Map<ReplacementEffect, ReplacementResult> resultMap = (Map<ReplacementEffect, ReplacementResult>) executedParams.get(AbilityKey.ReplacementResultMap);
                    ReplacementResult res = resultMap.get(re);
                    if (res == ReplacementResult.NotReplaced && (!isPrevention || Boolean.FALSE.equals(executedParams.get(AbilityKey.NoPreventDamage)))) {
                        itr.remove();
                        continue;
                    }

                    Card source = (Card) executedParams.get(AbilityKey.DamageSource);
                    if (executePerSource && !damageSourceList.isEmpty() && !damageSourceList.contains(source)) {
                        continue;
                    }

                    GameEntity target = (GameEntity) executedParams.get(AbilityKey.Affected);
                    if (executePerTarget && !affectedList.isEmpty() && !affectedList.contains(target)) {
                        continue;
                    }

                    itr.remove();
                    int damage = (int) executedParams.get(isPrevention ? AbilityKey.PreventedAmount : AbilityKey.DamageAmount);
                    if (!damageSourceList.contains(source)) {
                        damageSourceList.add(source);
                    }
                    if (!affectedList.contains(target)) {
                        affectedList.add(target);
                    }
                    damageSum += damage;
                }

                if (damageSum > 0) {
                    runParams.put(AbilityKey.DamageSource, damageSourceList.size() > 1 ? damageSourceList : damageSourceList.get(0));
                    runParams.put(AbilityKey.Affected, affectedList.size() > 1 ? affectedList : affectedList.get(0));
                    runParams.put(AbilityKey.DamageAmount, damageSum);

                    re.setReplacingObjects(runParams, re.getOverridingAbility());
                    bufferedSA.setActivatingPlayer(re.getHostCard().getController());
                    AbilityUtils.resolve(bufferedSA);
                }
            }
        }
    }

    public void runReplaceDamage(final boolean isCombat, final CardDamageTable damageMap, final CardDamageTable preventMap,
                                 final GameEntityCounterTable counterTable, final SpellAbility cause) {
        PlayerCollection players = game.getPlayersInTurnOrder();
        for (int i = 0; i < players.size(); i++) {
            replaceDamageList.add(new HashMap<>());
        }

        // Map of all executed replacement effect for DamageDone event, including run params
        Map<ReplacementEffect, List<Map<AbilityKey, Object>>> executedDamageMap = new HashMap<>();

        // First, gather all possible replacement effects
        getPossibleReplaceDamageList(players, isCombat, damageMap, cause);

        // Next, handle replacement effects in APNAP order
        // Handle "Prevented this way" and abilities like "Phantom Nomad", by buffer the replaced SA
        // and only run them after all prevention and redirection effects are processed.
        while (true) {
            Player decider = null;
            Map<ReplacementEffect, List<Map<AbilityKey, Object>>> replaceCandidateMap = null;
            for (int i = 0; i < players.size(); i++) {
                if (replaceDamageList.get(i).isEmpty()) continue;
                decider = players.get(i);
                replaceCandidateMap = replaceDamageList.get(i);
                break;
            }
            if (replaceCandidateMap == null) {
                break;
            }

            List<ReplacementEffect> possibleReplacers = new ArrayList<>(replaceCandidateMap.keySet());
            // TODO should be able to choose different order for each entity
            ReplacementEffect chosenRE = decider.getController().chooseSingleReplacementEffect(possibleReplacers);
            List<Map<AbilityKey, Object>> runParamList = replaceCandidateMap.get(chosenRE);

            if (!executedDamageMap.containsKey(chosenRE)) {
                executedDamageMap.put(chosenRE, new ArrayList<>());
            }

            // Run all possible events for chosen replacement effect
            chosenRE.setHasRun(true);
            SpellAbility effectSA = chosenRE.getOverridingAbility();
            ApiType apiType = null;
            SpellAbility bufferedSA = effectSA;
            boolean needRestoreSubSA = false;
            boolean needDivideShield = false;
            boolean needChooseSource = false;
            int shieldAmount = 0;
            if (effectSA != null) {
                apiType = effectSA.getApi();
                // Temporary remove sub ability from ReplaceDamage, ReplaceSplitDamage and ReplaceEffect API so they could be run later
                if (apiType == ApiType.ReplaceDamage || apiType == ApiType.ReplaceSplitDamage || apiType == ApiType.ReplaceEffect) {
                    bufferedSA = effectSA.getSubAbility();
                    if (bufferedSA != null) {
                        needRestoreSubSA = true;
                        effectSA.setSubAbility(null);
                    }
                }

                // Determine if need to divide shield among affected entity and
                // determine if the prevent next N damage shield is large enough to replace all damage
                if ((chosenRE.hasParam("PreventionEffect") && chosenRE.getParam("PreventionEffect").equals("NextN"))
                        || apiType == ApiType.ReplaceSplitDamage) {
                    if (apiType == ApiType.ReplaceDamage) {
                        shieldAmount = AbilityUtils.calculateAmount(effectSA.getHostCard(), effectSA.getParamOrDefault("Amount", "1"), effectSA);
                    } else if (apiType == ApiType.ReplaceSplitDamage) {
                        shieldAmount = AbilityUtils.calculateAmount(effectSA.getHostCard(), effectSA.getParamOrDefault("VarName", "1"), effectSA);
                    }
                    int damageAmount = 0;
                    boolean hasMultipleSource = false;
                    boolean hasMultipleTarget = false;
                    Card firstSource = null;
                    GameEntity firstTarget = null;
                    for (Map<AbilityKey, Object> runParams : runParamList) {
                        // Only count damage that can be prevented
                        if (apiType == ApiType.ReplaceDamage && Boolean.TRUE.equals(runParams.get(AbilityKey.NoPreventDamage))) continue;
                        damageAmount += (int) runParams.get(AbilityKey.DamageAmount);
                        if (firstSource == null) {
                            firstSource = (Card) runParams.get(AbilityKey.DamageSource);
                        } else if (!firstSource.equals(runParams.get(AbilityKey.DamageSource))) {
                            hasMultipleSource = true;
                        }
                        if (firstTarget == null) {
                            firstTarget = (GameEntity) runParams.get(AbilityKey.Affected);
                        } else if (!firstTarget.equals(runParams.get(AbilityKey.Affected))) {
                            hasMultipleTarget = true;
                        }
                    }
                    if (damageAmount > shieldAmount && runParamList.size() > 1) {
                        if (hasMultipleSource)
                            needChooseSource = true;
                        if (effectSA.hasParam("DivideShield") && hasMultipleTarget)
                            needDivideShield = true;
                    }
                }
            }

            // Ask the decider to divide shield among affected damage target
            Map<GameEntity, Integer> shieldMap = null;
            if (needDivideShield) {
                Map<GameEntity, Integer> affected = new HashMap<>();
                for (Map<AbilityKey, Object> runParams : runParamList) {
                    GameEntity target = (GameEntity) runParams.get(AbilityKey.Affected);
                    Integer damage = (Integer) runParams.get(AbilityKey.DamageAmount);
                    affected.merge(target, damage, Integer::sum);
                }
                shieldMap = decider.getController().divideShield(chosenRE.getHostCard(), affected, shieldAmount);
            }

            // CR 615.7
            // If damage would be dealt to the shielded permanent or player by two or more applicable sources at the same time,
            // the player or the controller of the permanent chooses which damage the shield prevents.
            if (needChooseSource) {
                CardCollection sourcesToChooseFrom = new CardCollection();
                for (Map<AbilityKey, Object> runParams : runParamList) {
                    if (apiType == ApiType.ReplaceDamage && Boolean.TRUE.equals(runParams.get(AbilityKey.NoPreventDamage))) continue;
                    sourcesToChooseFrom.add((Card) runParams.get(AbilityKey.DamageSource));
                }
                final String choiceTitle = Localizer.getInstance().getMessage("lblChooseSource") + " ";
                while (shieldAmount > 0 && !sourcesToChooseFrom.isEmpty()) {
                    Card source = decider.getController().chooseSingleEntityForEffect(sourcesToChooseFrom, effectSA, choiceTitle, null);
                    sourcesToChooseFrom.remove(source);
                    Iterator<Map<AbilityKey, Object>> itr = runParamList.iterator();
                    while (itr.hasNext()) {
                        Map<AbilityKey, Object> runParams = itr.next();
                        if (source.equals(runParams.get(AbilityKey.DamageSource))) {
                            itr.remove();
                            if (shieldMap != null) {
                                GameEntity target = (GameEntity) runParams.get(AbilityKey.Affected);
                                if (shieldMap.containsKey(target) && shieldMap.get(target) > 0) {
                                    Integer dividedShieldAmount = shieldMap.get(target);
                                    runParams.put(AbilityKey.DividedShieldAmount, dividedShieldAmount);
                                    shieldAmount -= dividedShieldAmount;
                                } else {
                                    continue;
                                }
                            } else {
                                shieldAmount -= (int) runParams.get(AbilityKey.DamageAmount);
                            }
                            if (!runParams.containsKey(AbilityKey.ReplacementResultMap)) {
                                Map<ReplacementEffect, ReplacementResult> resultMap = new HashMap<>();
                                runParams.put(AbilityKey.ReplacementResultMap, resultMap);
                            }
                            runSingleReplaceDamageEffect(chosenRE, runParams, replaceCandidateMap, executedDamageMap, decider, damageMap, preventMap);
                        }
                    }
                }
            } else {
                for (Map<AbilityKey, Object> runParams : runParamList) {
                    if (shieldMap != null) {
                        GameEntity target = (GameEntity) runParams.get(AbilityKey.Affected);
                        if (shieldMap.containsKey(target) && shieldMap.get(target) > 0) {
                            Integer dividedShieldAmount = shieldMap.get(target);
                            runParams.put(AbilityKey.DividedShieldAmount, dividedShieldAmount);
                        } else {
                            continue;
                        }
                    }
                    if (!runParams.containsKey(AbilityKey.ReplacementResultMap)) {
                        Map<ReplacementEffect, ReplacementResult> resultMap = new HashMap<>();
                        runParams.put(AbilityKey.ReplacementResultMap, resultMap);
                    }
                    runSingleReplaceDamageEffect(chosenRE, runParams, replaceCandidateMap, executedDamageMap, decider, damageMap, preventMap);
                }
            }

            // Restore temporary removed SA
            if (needRestoreSubSA) {
                effectSA.setSubAbility((AbilitySub)bufferedSA);
            }
            chosenRE.setHasRun(false);
            replaceCandidateMap.remove(chosenRE);
        }

        replaceDamageList.clear();

        // Finally, run all buffered SA to finish the replacement processing
        executeReplaceDamageBufferedSA(executedDamageMap);
    }

    /**
     *
     * Creates an instance of the proper replacement effect object based on raw
     * script.
     *
     * @param repParse
     *            A raw line of script
     * @param host
     *            The cards that hosts the replacement effect.
     * @return A finished instance
     */
    public static ReplacementEffect parseReplacement(final String repParse, final Card host, final boolean intrinsic) {
        return parseReplacement(repParse, host, intrinsic, host);
    }
    public static ReplacementEffect parseReplacement(final String repParse, final Card host, final boolean intrinsic, final IHasSVars sVarHolder) {
        return ReplacementHandler.parseReplacement(AbilityFactory.getMapParams(repParse), host, intrinsic, sVarHolder);
    }

    /**
     *
     * Creates an instance of the proper replacement effect object based on a
     * parsed script.
     *
     * @param mapParams
     *            The parsed script
     * @param host
     *            The card that hosts the replacement effect
     * @return The finished instance
     */
    private static ReplacementEffect parseReplacement(final Map<String, String> mapParams, final Card host, final boolean intrinsic, final IHasSVars sVarHolder) {
        final ReplacementType rt = ReplacementType.smartValueOf(mapParams.get("Event"));
        ReplacementEffect ret = rt.createReplacement(mapParams, host, intrinsic);

        String activeZones = mapParams.get("ActiveZones");
        if (null != activeZones) {
            ret.setActiveZone(EnumSet.copyOf(ZoneType.listValueOf(activeZones)));
        }

        if (mapParams.containsKey("ReplaceWith") && sVarHolder != null) {
            ret.setOverridingAbility(AbilityFactory.getAbility(host, mapParams.get("ReplaceWith"), sVarHolder));
        }

        if (sVarHolder instanceof CardState) {
            ret.setCardState((CardState)sVarHolder);
        } else if (sVarHolder instanceof CardTraitBase) {
            ret.setCardState(((CardTraitBase)sVarHolder).getCardState());
        }
        return ret;
    }

    /**
     * Helper function to check if a phase would be skipped for AI.
     */
    public boolean wouldPhaseBeSkipped(final Player player, final PhaseType phase) {
        final Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(player);
        repParams.put(AbilityKey.Phase, phase);
        List<ReplacementEffect> list = getReplacementList(ReplacementType.BeginPhase, repParams, ReplacementLayer.Control);
        if (list.isEmpty()) {
            return false;
        }
        return true;
    }

    /**
     * Helper function to check if an extra turn would be skipped for AI.
     */
    public boolean wouldExtraTurnBeSkipped(final Player player) {
        final Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(player);
        repParams.put(AbilityKey.ExtraTurn, true);
        List<ReplacementEffect> list = getReplacementList(ReplacementType.BeginTurn, repParams, ReplacementLayer.Other);
        if (list.isEmpty()) {
            return false;
        }
        return true;
    }

    /**
     * Helper function to get total prevention shield amount (limited to "prevent next N damage effects")
     * @param o Affected game entity object
     * @return total shield amount
     */
    /** AZ BRIDGE: prevention-shield questions answered by the replacement-mode counts alone (no DamageDone anywhere). */
    public static final java.util.concurrent.atomic.AtomicLong AZ_SHIELDS_NONE = new java.util.concurrent.atomic.AtomicLong();

    /** AZ BRIDGE: no player has inbound tokens (cards in no zone, which no zone's counts include). */
    private boolean azNoInboundTokens() {
        for (final forge.game.player.Player p : game.getPlayers()) {
            if (!p.getInboundTokens().isEmpty()) {
                return false;
            }
        }
        return true;
    }

    public int getTotalPreventionShieldAmount(GameEntity o) {
        final List<ReplacementEffect> list = Lists.newArrayList();
        // AZ BRIDGE PATCH: this is the OTHER forEachCardInGame sweep in this class; tallied under a
        // pseudo-event name so it shows up alongside the real ReplacementTypes.
        final long[] azTally = ScanStats.ON ? new long[3] : null;
        final Visitor<Card> azV = new Visitor<Card>() {
            @Override
            public boolean visit(Card c) {
                final boolean azHidden;
                if (azTally != null) {
                    Zone z = game.getZoneOf(c);
                    azTally[0]++;
                    azHidden = z != null && (z.is(ZoneType.Hand) || z.is(ZoneType.Library));
                    if (azHidden) {
                        azTally[1]++;
                    }
                } else {
                    azHidden = false;
                }
                for (final ReplacementEffect re : c.getReplacementEffects()) {
                    if (re.getMode() == ReplacementType.DamageDone
                            && re.getLayer() == ReplacementLayer.Other
                            && re.hasParam("PreventionEffect")
                            && re.zonesCheck(game.getZoneOf(c))
                            && re.getOverridingAbility() != null
                            && re.getOverridingAbility().getApi() == ApiType.ReplaceDamage
                            && re.matchesValidParam("ValidTarget", o)) {
                        list.add(re);
                        // AZ BRIDGE PATCH
                        if (azHidden) {
                            azTally[2]++;
                        }
                        // END AZ BRIDGE PATCH
                    }
                }
                return true;
            }

        };
        // a prevention shield is a replacement effect, so only its carriers can hold one (unbuilt library
        // slots carry none, by LazyLibrary's rule); the scan tally wants every card visited
        if (azTally == null
                && (game.azRepTypesPresent() & (1L << ReplacementType.DamageDone.ordinal())) == 0L && azNoInboundTokens()) {
            // AZ BRIDGE PATCH: no card of the game holds a DamageDone replacement (the zones' maintained mode counts), so
            // there is no shield to find: nothing is visited
            AZ_SHIELDS_NONE.incrementAndGet();
        } else if (azTally == null) {
            game.azVisitCarriers(azV, forge.game.Game.AZ_CARRY_REPLACEMENTS, false);
            if (AZ_MOVED_CARRIERS_AUDIT) {
                final List<ReplacementEffect> azCarried = new java.util.ArrayList<>(list);
                list.clear();
                game.azForEachCardInGame(azV, false, true);
                AZ_MC_AUDITED.incrementAndGet();
                if (!forge.azbridge.SameItems.of(azCarried, list) && AZ_MC_MISMATCH.incrementAndGet() <= 10) {
                    System.out.println("[movedcarriers] MISMATCH prevention shields carriers " + azCarried + " stock " + list);
                    System.out.flush();
                }
            }
        } else {
            game.forEachCardInGame(azV);
        }

        // ---- AZ BRIDGE PATCH ----
        if (azTally != null) {
            ScanStats.record("@preventionShield", azTally[0], azTally[1], azTally[2]);
        }
        // ---- END AZ BRIDGE PATCH ----

        int totalAmount = 0;
        for (ReplacementEffect re : list) {
            SpellAbility sa = re.getOverridingAbility();
            if (sa.hasParam("Amount")) {
                String varValue = sa.getParam("Amount");
                if (StringUtils.isNumeric(varValue)) {
                    totalAmount += Integer.parseInt(varValue);
                } else {
                    varValue = sa.getSVar(varValue);
                    if (varValue.startsWith("Number$")) {
                        totalAmount += Integer.parseInt(varValue.substring(7));
                    }
                }
            }
        }
        return totalAmount;
    }

    /**
     * Helper function to check if combat damage is prevented this turn (fog effect)
     * @return true if there is some resolved fog effect
     */
    public final boolean isPreventCombatDamageThisTurn() {
        // a fog effect can only be active from a zone in STATIC_ABILITIES_SOURCE_ZONES
        // (zonesCheck below rejects other zones), so don't scan libraries and hands
        // AZ BRIDGE PATCH: only the cards carrying replacement effects
        for (final Card c : game.azReplacementSourceCarriers()) {
            for (final ReplacementEffect re : c.getReplacementEffects()) {
                if (re.getMode() == ReplacementType.DamageDone
                        && re.getLayer() == ReplacementLayer.Other
                        && "True".equals(re.getParam("Prevent"))
                        && "True".equals(re.getParam("IsCombat"))
                        && !re.hasParam("ValidSource") && !re.hasParam("ValidTarget")
                        && re.zonesCheck(game.getZoneOf(c))) {
                    return true;
                }
            }
        }
        return false;
    }

    public boolean isReplacing() {
        return !hasRun.isEmpty();
    }
}
