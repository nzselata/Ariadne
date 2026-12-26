package forge.azbridge;

import forge.game.spellability.SpellAbility;

/**
 * One selectable move in a pending decision, as exposed to the HTTP client and to search: a
 * stable moveId plus enough entity/ownership metadata (see field comments) for the Python side to
 * build features without a second lookup. {@link #placeholder} exists because building a real
 * option (description text, entity lookup) is wasted work when a scripted search replay already
 * knows the next moveId and will never read the option's other fields.
 */
final class ExternalDecisionOption {
    /**
     * The ability this option would play, when there is one. NULL for a mulligan keep, a scry
     * placement, a confirm -- decisions that are real but have no SpellAbility behind them.
     *
     * <p>*** ATTACHED HERE RATHER THAN LOOKED UP BY INDEX. ***
     * The alternative was to keep {@code pendingSpells} parallel to the option list and index into
     * it, which is true today and offset by one because the pass option comes first. Every consumer
     * would have to know that, and an off-by-one would silently give a candidate the WRONG ability's
     * features -- correct shapes, plausible numbers, no error. The feature vector is only meaningful
     * paired with its option, so the two travel together.
     *
     * <p>Not final only because the option constructors are numerous and this is set immediately
     * after construction at the one site that knows the ability.
     */
    SpellAbility sourceAbility;

    /**
     * The ability whose RESOLUTION asks this choice -- a tutor's pick, a target sub-decision, an edict, a mode, a
     * colour -- when the option plays no ability of its own. Read ONLY by CandidateFeatures' EFFECT block: the
     * older columns were learned with these options blind to their effect, so they keep what they always held.
     */
    SpellAbility contextAbility;
    /** A fight option (FightSearch): the fighter the search chose, cast with this option's target, the victim; -1 for none. */
    int fighterKey = -1;
    /**
     * *** AN OPTION THE GREEDY POLICY NEVER PLAYS. *** Offered so the solvers that read the board (pre-combat's root,
     * lethal, the trick plan) weigh it, and so sampled play and rollout deviations can pick it -- that is how the policy
     * learns it. Greedy play (the pilot) skips it: its argmax and the veto's walk to the next choice pass over it. A fight
     * that trades (FightSearch) is one: a two-for-one a policy that has never been trained on it cannot be trusted with.
     */
    boolean searchOnly;

    /**
     * The ability the FEATURES describe, when that is not the one played: a charm option plays the charm but is
     * featured as the charm with its bundled mode attached (a copy, never cast), so two modes of one charm differ
     * the way two spells do. Null = sourceAbility. Never read for anything but the feature vector: casting, the
     * cast probe and every lookup by ability use sourceAbility.
     */
    SpellAbility featureAbility;
    /** The most X this spell option can pay (XDecision.xBound), which its amount features read; null when it pays none. */
    Integer x;

    /** The colour a colour option names (a MagicColor mask); 0 for every other option. */
    byte colorMask;

    /**
     * Per-candidate action features, computed on demand.
     *
     * <p>Lazy because the option list is built for every decision but scored only for the ones the
     * net actually reaches, and because the cheap/placeholder path (a scripted replay that already
     * knows its next move) never needs them at all.
     */
    float[] actionFeatures() {
        if (holdOf != null) {
            final float[] v = holdOf.actionFeatures().clone();
            if (holdWindow != HoldOptions.PASS_TURN) {
                v[CandidateFeatures.EXTRA_OFF + CandidateFeatures.HOLD_AT] = 1f;
            }
            v[CandidateFeatures.EXTRA_OFF + CandidateFeatures.HOLD_AT + 1 + holdWindow] = 1f;
            return v;
        }
        return CandidateFeatures.vector(featureAbility != null ? featureAbility : sourceAbility, this);
    }

    /** A hold candidate (HoldOptions): the cast option it holds, the window, the card's name and the mana it keeps. */
    ExternalDecisionOption holdOf;
    int holdWindow = -1;
    String holdName;
    boolean holdSpell;
    forge.game.zone.ZoneType holdZone;
    int holdReserve;

    /**
     * Hand summary for a decision whose options carry NO ENTITY, chiefly the mulligan.
     *
     * <p>*** WHY THIS EXISTS. *** Net.scoreCandidate adds the trunk as a term SHARED by every
     * option in a decision, so it would cancel exactly in the softmax were it not for the GELU.
     * A spell or combat option differs from its rivals by which CREATURE it names, and that
     * creature's features are themselves state. Mulligan options both carry a pad entity and zero
     * features, so they differed only by a constant action-feature vector and the state reached
     * the choice solely as curvature: mulligan decisions came out with a handful of distinct
     * probabilities, all a hair from 0.5, while combat attacks spread over many distinct values.
     * Policy in form, blind in substance.
     *
     * <p>Null for every option that names a real entity -- those already see the state through it.
     */
    float[] handFeat;

    /**
     * The pairing block: what this action does to the entity it names. Computed where both cards
     * are in hand -- at option construction -- for the same reason handFeat is: {@code vector()}
     * sees only ids and has no Game to resolve them against.
     */
    float[] interactFeat;
    /** A land drop's CandidateFeatures.LAND_NAMES values (ManaPlans.landUnlock), or null for any other option. */
    float[] landFeat;
    /** A targeted option's CandidateFeatures.ALT_NAMES values (AltAnswers), or null when it names no card. */
    float[] altFeat;
    /** The opponent's card this option acts on -- one we may make them discard, or the target of our spell (their spell
     *  on the stack, their permanent): CandidateFeatures.THREAT_NAMES (AltAnswers.threat); else null. */
    float[] threatFeat;
    /** An option aimed at our own permanent that an opponent's stack item would remove: CandidateFeatures.PROTECT_NAMES'
     *  first two (Protect.forOwnTarget); else null. */
    float[] protectFeat;
    /** A protection colour choice (chooseProtectionType): its PROTECT_NAMES colour columns are read at scoring time. */
    boolean protectChoice;
    /** The "yes" of an unless-cost decision: what paying costs and does (UnlessFeatures); null on every other option. */
    float[] unlessFeat;

    final int moveId;
    final String description;
    final String optionType;
    final int entityId;
    /** Second entity in a paired decision (e.g. the attacker a blocker is assigned to); -1 if unused. */
    final int secondaryEntityId;
    final String cardName;
    final boolean isPass;
    /** True if entityId refers to a Player rather than a Card. */
    final boolean isPlayerEntity;
    /** True if entityId's owner/controller is the player who is making this decision. */
    final boolean ownedByDecider;
    /** Same as isPlayerEntity, for secondaryEntityId. */
    final boolean secondaryIsPlayerEntity;
    /** Same as ownedByDecider, for secondaryEntityId. */
    final boolean secondaryOwnedByDecider;
    /**
     * Identity of the bundled mana payment (residual colors + forgone side effects), or "" when the
     * option carries no plan. Two options for the same (spell, target) differ ONLY here, so without
     * it the Python side cannot tell them apart -- and az_search._dedupe_candidates then merges
     * them into one PUCT arm and search never evaluates the alternative payment.
     */
    final String planSignature;
    /** Mana still producible per color after the bundled payment (WUBRG+C); null when no plan. */
    final int[] planResidual;
    /** How many forgone side effects the bundled payment incurs (tapped creatures/manlands). */
    final int planSideEffects;

    ExternalDecisionOption(int moveId, String description, String optionType, int entityId, String cardName, boolean isPass) {
        this(moveId, description, optionType, entityId, -1, cardName, isPass, false, true, false, true);
    }

    ExternalDecisionOption(int moveId, String description, String optionType, int entityId, int secondaryEntityId,
                           String cardName, boolean isPass) {
        this(moveId, description, optionType, entityId, secondaryEntityId, cardName, isPass, false, true, false, true);
    }

    ExternalDecisionOption(int moveId, String description, String optionType, int entityId, int secondaryEntityId,
                           String cardName, boolean isPass, boolean isPlayerEntity, boolean ownedByDecider,
                           boolean secondaryIsPlayerEntity, boolean secondaryOwnedByDecider) {
        this(moveId, description, optionType, entityId, secondaryEntityId, cardName, isPass,
             isPlayerEntity, ownedByDecider, secondaryIsPlayerEntity, secondaryOwnedByDecider, "");
    }

    ExternalDecisionOption(int moveId, String description, String optionType, int entityId, int secondaryEntityId,
                           String cardName, boolean isPass, boolean isPlayerEntity, boolean ownedByDecider,
                           boolean secondaryIsPlayerEntity, boolean secondaryOwnedByDecider,
                           String planSignature) {
        this(moveId, description, optionType, entityId, secondaryEntityId, cardName, isPass,
             isPlayerEntity, ownedByDecider, secondaryIsPlayerEntity, secondaryOwnedByDecider,
             planSignature, null, 0);
    }

    ExternalDecisionOption(int moveId, String description, String optionType, int entityId, int secondaryEntityId,
                           String cardName, boolean isPass, boolean isPlayerEntity, boolean ownedByDecider,
                           boolean secondaryIsPlayerEntity, boolean secondaryOwnedByDecider,
                           String planSignature, int[] planResidual, int planSideEffects) {
        this.moveId = moveId;
        this.description = description;
        this.optionType = optionType;
        this.entityId = entityId;
        this.secondaryEntityId = secondaryEntityId;
        this.cardName = cardName;
        this.isPass = isPass;
        this.isPlayerEntity = isPlayerEntity;
        this.ownedByDecider = ownedByDecider;
        this.secondaryIsPlayerEntity = secondaryIsPlayerEntity;
        this.secondaryOwnedByDecider = secondaryOwnedByDecider;
        this.planSignature = planSignature == null ? "" : planSignature;
        this.planResidual = planResidual;
        this.planSideEffects = planSideEffects;
    }

    static ExternalDecisionOption pass(String label) {
        return new ExternalDecisionOption(0, label, "pass", -1, "", true);
    }

}
