package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.player.Player;
import forge.game.spellability.AbilityManaPart;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.zone.MagicStack;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * The SCALAR block of the Java gameplay encoder: life, turn, phase, hand/board counts, mana
 * availability and floating mana, then a phase one-hot, a decision-type one-hot and the format
 * flags. Zones, per-card features and candidates are encoded elsewhere ({@link NetAgent},
 * {@link ZoneEncode}, {@link CandidateFeatures}).
 *
 * <p>*** THE LAYOUT IS A SHARED CONTRACT, NOT A COMMENT. *** {@link EncoderLayout} checks every slot
 * name and both one-hot vocabularies against {@code data/encoder_layout.txt}, and the layout hash is
 * refused at load on mismatch. A second encoder kept in step by hand is exactly what drifted before
 * and silently made every in-JVM evaluation a different function from the trained net; change a
 * slot here only together with the layout file. The scalar layout is APPEND-ONLY for the same
 * reason: an inserted slot shifts every later one under a checkpoint trained on the old order.
 *
 * <p>Base prefix, in order: my life/20, opp life/20, turn/50, is_my_turn, phase_id/(N-1), my hand/10,
 * my board/20, opp hand/10, opp board/20, my [mana total,W,U,B,R,G]/10, opp [same]/10,
 * my floating [total,W,U,B,R,G,C]/10 -- then the phase one-hot, the decision-type one-hot, and the
 * format flags (sideboard_allowed, deck_size/60, is_limited).
 */
final class StateEncoder {

    /** Live games where the two player lists disagreed on order. MUST stay 0: seats come from getPlayers(). */
    static final java.util.concurrent.atomic.AtomicLong SEAT_ORDER_MISMATCH =
            new java.util.concurrent.atomic.AtomicLong();
    private StateEncoder() {
    }

    /**
     * The FULL scalar width, matching {@code mtg_az.encoding.SCALAR_DIM}.
     *
     * <p>Was 28 -- the base prefix -- with a comment claiming it mirrored Python's SCALAR_DIM
     * "because test_mana_plan_pool compares against it". Python's has been 73 since the phase and
     * decision one-hots were added, and that test no longer exists, so the comment was pinning a
     * constant against something that could not check it. {@link EncoderLayout} now verifies the
     * slot names and the one-hot vocabularies against Python's generated spec, which is a check
     * that can actually fail.
     */
    static final int SCALAR_DIM = EncoderLayout.SCALAR_SLOTS.length;
    /** Where the race block starts (mtg_az.encoding.RACE_SLOT_NAMES), found by name rather than by arithmetic. */
    static final int RACE_AT = java.util.Arrays.asList(EncoderLayout.SCALAR_SLOTS).indexOf("race_my_clock_inv");
    /** Where this turn's history starts (mtg_az.encoding.TURN_SLOT_NAMES). */
    static final int TURN_AT = java.util.Arrays.asList(EncoderLayout.SCALAR_SLOTS).indexOf("my_land_drop_left");

    /**
     * Phase -> id, keyed on {@code PhaseType.name()} -- the ENUM constant, never a display string.
     *
     * <p>*** THIS USED TO READ {@code PhaseType.nameForUi}, WHICH IS A LOCALISED UI STRING. ***
     * {@code nameForUi} resolves through {@code Localizer.getMessage(...)} against
     * {@code res/languages/en-US.properties}, so the table was comparing against text owned by a
     * third party and translated per locale. Three entries did not match Forge's actual strings --
     * "Draw Step" against {@code Draw step}, same for Untap and Cleanup -- and first-strike damage
     * was missing entirely. So {@code phase_is_Draw Step} and {@code phase_is_Cleanup Step} never
     * fired, and a real share of rows fell into slot 0, which is the SAME bucket as
     * pre-game/mulligan -- including mid-game spell decisions, each told the phase was unknown.
     *
     * <p>The guard could not see it. {@link EncoderLayout} compares this table against Python's
     * generated spec, and BOTH carried the same wrong strings; the one vocabulary that has to agree
     * with something outside this repo was the one nothing validated. An enum name is compiled in,
     * cannot be translated, and breaks the build rather than the data if Forge renames it.
     */
    static final String[] PHASE_NAMES = {
            "",                             // unknown / pre-game / mulligan
            "UNTAP",
            "UPKEEP",
            "DRAW",
            "MAIN1",
            "COMBAT_BEGIN",
            "COMBAT_DECLARE_ATTACKERS",
            "COMBAT_DECLARE_BLOCKERS",
            "COMBAT_FIRST_STRIKE_DAMAGE",
            "COMBAT_DAMAGE",
            "COMBAT_END",
            "MAIN2",
            "END_OF_TURN",
            "CLEANUP",
    };

    /**
     * Checked LAZILY, not in a static block, and the reason is itself a small lesson.
     *
     * <p>{@code PhaseType}'s CONSTRUCTOR calls {@code Localizer.getMessage} (PhaseType.java:63), so
     * merely naming the enum forces its class-init and throws a NullPointerException unless Forge's
     * resource bundle is already loaded. A static block here therefore broke every tool that does
     * not boot FModel -- {@code CorpusFormat} main among them. Which is a second illustration of
     * the point this whole change is about: Forge's phase identity is entangled with a localisation
     * bundle in more places than one.
     *
     * <p>Run on the first real phase lookup instead, by which time the game exists.
     */
    private static volatile boolean phasesChecked = false;

    private static void checkPhaseVocabulary() {
        if (phasesChecked) {
            return;
        }
        for (int i = 1; i < PHASE_NAMES.length; i++) {
            forge.game.phase.PhaseType.valueOf(PHASE_NAMES[i]);   // throws on a typo
        }
        if (PHASE_NAMES.length - 1 != forge.game.phase.PhaseType.values().length) {
            throw new IllegalStateException("PHASE_NAMES covers " + (PHASE_NAMES.length - 1)
                    + " phases but Forge has " + forge.game.phase.PhaseType.values().length
                    + ". A new phase would silently land in the pre-game bucket.");
        }
        phasesChecked = true;
    }

    private static final String[] MANA_COLORS = {"W", "U", "B", "R", "G"};

    static int phaseId(String name) {
        if (name == null) {
            return 0;
        }
        for (int i = 0; i < PHASE_NAMES.length; i++) {
            if (PHASE_NAMES[i].equals(name)) {
                return i;
            }
        }
        return 0;   // same bucket as "unknown", matching phase_name_to_id's default
    }

    static String phaseName(Game g) {
        var ph = g == null ? null : g.getPhaseHandler();
        if (ph == null || ph.getPhase() == null) {
            return "";
        }
        checkPhaseVocabulary();
        return CombatOverlay.phaseName(ph.getPhase().name());
    }

    /**
     * The full {@code mtg_az.encoding.SCALAR_DIM} vector -- 73 slots, matching
     * {@code state_scalars} exactly. Slot names and order are verified against Python's generated
     * spec by {@link EncoderLayout}.
     *
     * <p>*** THE TAIL IS NOT OPTIONAL, and it is not on the Game. ***
     * The base 28 come from the board. The remaining 45 are two positional one-hots (13 phases,
     * 29 decision types) plus three format flags, and three of those inputs -- the decision type,
     * the deck size and whether this is limited -- belong to the SESSION, not to
     * {@code Game}. That is why they are parameters. Passing a wrong or absent decision type does
     * not error: it silently selects the "unknown" bucket, and the net is then conditioned on
     * nothing while producing entirely plausible numbers. That is the single most expensive bug
     * class in this project ({@code conditioning-omission-is-the-top-bug-class}), so callers must
     * pass what they actually know rather than defaulting.
     *
     * <p>Python's defaults, reproduced here because an unset flag must describe LIMITED (which is
     * every corpus collected so far) rather than reading as constructed: {@code deck_size} 40,
     * {@code is_limited} true, {@code sideboard_allowed} false.
     */
    static float[] scalars(Game g, int perspSeat, String decisionType,
                           int deckSize, boolean isLimited, boolean sideboardAllowed,
                           int knownTop, int knownBottom) {
        float[] s = scalarsBase(g, perspSeat);

        // Phase one-hot. Slot 0 is unknown/pre-game, the same bucket phaseId uses, so the scalar
        // at index 4 and this block can never disagree about which phase it is.
        int phase = phaseId(phaseName(g));
        s[BASE_SCALARS + phase] = 1f;

        // Decision one-hot. Slot 0 is "unknown"; see the warning above about what that costs.
        int dt = decisionTypeId(decisionType);
        s[BASE_SCALARS + PHASE_NAMES.length + dt] = 1f;

        int tail = BASE_SCALARS + PHASE_NAMES.length + EncoderLayout.DECISION_TYPES.length;
        s[tail] = sideboardAllowed ? 1f : 0f;
        s[tail + 1] = deckSize / 60f;
        s[tail + 2] = isLimited ? 1f : 0f;
        aggregates(g, perspSeat, s, tail + 5);

        // *** LIBRARY KNOWLEDGE IS A REQUIRED PARAMETER, NOT A DEFAULTED ONE. ***
        // The obvious convenience -- an overload defaulting these to 0 -- is the exact shape of
        // this repo's most expensive bug class: an input the net was TRAINED with, left unfilled at
        // serve time, produces a plausible wrong number and raises nothing
        // (conditioning-omission-is-the-top-bug-class; six probe tools once zeroed the format pool
        // this way). A Game alone cannot answer "how many cards do I know" -- only the session
        // tracks it -- so the caller that HAS a session must pass it, and one that does not must
        // fail to compile rather than quietly encode zero.
        s[tail + 3] = knownTop / (float) Net.MAX_LIB_CARDS;
        s[tail + 4] = knownBottom / (float) Net.MAX_LIB_CARDS;
        RaceFeatures.fill(g, perspSeat, s, RACE_AT);
        turnHistory(g, perspSeat, s, TURN_AT);
        return s;
    }

    /**
     * THIS TURN'S HISTORY: a land drop still available (only on the seat's own turn), spells each side cast and cards
     * the seat drew this turn, and each side's command-zone effects (Forge's Fog-type prevention and emblems are effect
     * cards there). A land counts as played when it entered the battlefield under that player this turn.
     */
    static void turnHistory(Game g, int perspSeat, float[] s, int at) {
        final List<Player> players = g.getPlayers();
        List<Player> seats = g.getRegisteredPlayers();
        if (seats == null || seats.size() < players.size()) {
            seats = players;
        }
        final Player me = perspSeat >= 0 && perspSeat < seats.size() ? seats.get(perspSeat) : null;
        final Player opp = (1 - perspSeat) >= 0 && (1 - perspSeat) < seats.size() ? seats.get(1 - perspSeat) : null;
        final var ph = g.getPhaseHandler();
        final boolean myTurn = me != null && ph != null && me.equals(ph.getPlayerTurn());
        try {
            if (me != null && myTurn) {
                final int landsIn = LandsThisTurn.count(me);   // maintained, not a battlefield walk
                s[at] = Math.max(0, Math.min(1, me.getMaxLandPlays() - landsIn));
            }
            if (me != null) {
                s[at + 1] = me.getSpellsCastThisTurn() / 5f;
                s[at + 3] = me.getNumDrawnThisTurn() / 5f;
                s[at + 4] = me.getCardsIn(ZoneType.Command).size() / 5f;
            }
            if (opp != null) {
                s[at + 2] = opp.getSpellsCastThisTurn() / 5f;
                s[at + 5] = opp.getCardsIn(ZoneType.Command).size() / 5f;
            }
        } catch (RuntimeException ignored) {
            Failures.fail("StateEncoder.turnHistory", ignored);
            // a mid-transition game object: the history reads as nothing happened
        }
    }

    /** Index of a decision type, or 0 ("unknown") for absent/unrecognised -- as Python does. */
    static int decisionTypeId(String name) {
        if (name != null) {
            for (int i = 0; i < EncoderLayout.DECISION_TYPES.length; i++) {
                if (EncoderLayout.DECISION_TYPES[i].equals(name)) {
                    return i;
                }
            }
        }
        return 0;
    }

    /** How many scalars come from the board alone, before the one-hots and the format flags. */
    static final int BASE_SCALARS = 28;

    /** The first {@link #BASE_SCALARS} scalars -- everything derivable from the Game alone. */
    static float[] scalarsBase(Game g, int perspSeat) {
        List<Player> players = g.getPlayers();
        int me = perspSeat;
        int opp = 1 - perspSeat;
        // *** SEATS MUST RESOLVE AGAINST A LIST THAT DOES NOT SHRINK. ***
        // getPlayers() drops a player the moment they lose, so once the game is over it holds ONE
        // entry: players.get(seat) then returns the SURVIVOR for both seats and the missing one
        // falls through to the `null -> life 20` default below. Every terminal row recorded that way
        // said "opponent at 20 life, we won" -- the exact inverse of the lesson.
        // getRegisteredPlayers() keeps everyone, and is IDENTICAL to getPlayers()
        // while the game is live, which is every state the corpus has ever contained -- so this
        // changes no encoding that exists today and the layout is untouched.
        // Asserted rather than assumed: the two lists are compared on live games, because
        // ExternalController.seatIndex() is defined as getPlayers().indexOf(player) and a different
        // order here would silently swap seats everywhere.
        List<Player> seatList = g.getRegisteredPlayers();
        if (seatList == null || seatList.size() < players.size()) {
            seatList = players;
        } else if (players.size() == seatList.size()) {
            for (int i = 0; i < players.size(); i++) {
                if (players.get(i) != seatList.get(i)) {
                    SEAT_ORDER_MISMATCH.incrementAndGet();
                    seatList = players;
                    break;
                }
            }
        }
        Player myP = me >= 0 && me < seatList.size() ? seatList.get(me) : null;
        Player opP = opp >= 0 && opp < seatList.size() ? seatList.get(opp) : null;

        var ph = g.getPhaseHandler();
        int active = CombatOverlay.activeSeat(
                (ph == null || ph.getPlayerTurn() == null) ? -1 : players.indexOf(ph.getPlayerTurn()));
        int turn = CombatOverlay.turn(ph == null ? 0 : ph.getTurn());

        float[] s = new float[SCALAR_DIM];
        s[0] = (myP == null ? 20 : CombatOverlay.life(myP)) / 20f;
        s[1] = (opP == null ? 20 : CombatOverlay.life(opP)) / 20f;
        s[2] = turn / 50f;
        s[3] = active == me ? 1f : 0f;
        s[4] = phaseId(phaseName(g)) / (float) Math.max(1, PHASE_NAMES.length - 1);
        // cards we may play from exile now count as in hand, as the hand zone encodes them (ZoneEncode.playableFromExile)
        s[5] = (zoneSize(myP, ZoneType.Hand) + ZoneEncode.playableFromExile(myP, opP).size()) / 10f;
        s[6] = zoneSize(myP, ZoneType.Battlefield) / 20f;
        s[7] = zoneSize(opP, ZoneType.Hand) / 10f;
        s[8] = zoneSize(opP, ZoneType.Battlefield) / 20f;
        int[] myMana = manaAvailability(myP);
        int[] opMana = manaAvailability(opP);
        for (int i = 0; i < 6; i++) {
            s[9 + i] = myMana[i] / 10f;
            s[15 + i] = opMana[i] / 10f;
        }
        // APPENDED at the end, never inserted: a checkpoint records its own scalar_dim, so an older
        // net simply reads the first 21 and sees exactly the layout it was trained on.
        int[] floating = floatingMana(myP);
        for (int i = 0; i < 7; i++) {
            s[21 + i] = floating[i] / 10f;
        }
        return s;
    }

    /**
     * The 17 AGGREGATE scalars: counts and sums the pooling structurally cannot produce.
     *
     * <p>*** EVERY ZONE REACHES THE TRUNK AS A CONVEX COMBINATION. *** The attention pool
     * (network.py:569) softmaxes over occupied slots and takes a weighted sum -- a normalised MEAN,
     * scale-free by construction, so one 5/5 and five 5/5s produce the same vector. Before these,
     * the only cardinality anywhere in the input was four sizes (hand and battlefield, per side).
     * There was no total power, no untapped-blocker count, and no graveyard or library size, so
     * DECKING WAS INVISIBLE. Recovering a total from a mean requires multiplying by a count, which
     * is the discrete arithmetic this repo has already documented nets failing at.
     *
     * <p>Magic positions are judged on sums -- lethal on board, blockers outnumbered, who wins the
     * race. A value head fed only scale-free summaries keeps its error FLAT across the game: it does
     * not sharpen where the board becomes decisive.
     *
     * <p>Denominators match the existing block's scale (roughly unit range for a normal board) so
     * no slot saturates: counts over 10, power and toughness over 20, libraries over 60.
     *
     * <p>mana CAPACITY is deliberately distinct from the {@code my_mana_*} block, which counts only
     * producers untapped RIGHT NOW. {@code opp_mana_total} is often 0 with a non-empty opposing
     * battlefield, because their lands are tapped from their own turn -- so a tapped-out seven-land
     * board reads identically to a landless one.
     */
    static void aggregates(Game g, int perspSeat, float[] s, int at) {
        // Seats resolve against the registered players, as scalarsBase does: getPlayers() drops a player who has
        // lost, so on a terminal row it would describe the survivor as both sides.
        List<Player> players = g.getRegisteredPlayers();
        if (players == null || players.size() < g.getPlayers().size()) {
            players = g.getPlayers();
        }
        Player[] side = new Player[]{
                perspSeat >= 0 && perspSeat < players.size() ? players.get(perspSeat) : null,
                (1 - perspSeat) >= 0 && (1 - perspSeat) < players.size()
                        ? players.get(1 - perspSeat) : null};
        for (int k = 0; k < 2; k++) {
            final Player p = side[k];
            int creatures = 0;
            int untapped = 0;
            int power = 0;
            int toughLeft = 0;
            int lands = 0;
            int capacity = 0;
            if (p != null) {
                for (Card c : CombatOverlay.cardsIn(p, ZoneType.Battlefield)) {
                    if (c.isCreature()) {
                        creatures++;
                        power += CombatOverlay.power(c);
                        toughLeft += Math.max(0, CombatOverlay.toughness(c) - CombatOverlay.damage(c));
                        if (!CombatOverlay.isTapped(c)) {
                            untapped++;
                        }
                    }
                    if (c.isLand()) {
                        lands++;
                    }
                    // Capacity counts every mana producer whether or not it is currently untapped,
                    // which is the whole point: the block above already covers "available now". An untap-a-land
                    // ability is a producer (UntapRamp.hasUntapper), as a "{T}: add" is.
                    boolean producer = false;
                    for (forge.game.spellability.SpellAbility sa : c.getManaAbilities()) {
                        if (sa != null) {
                            producer = true;
                            break;
                        }
                    }
                    if (producer || UntapRamp.hasUntapper(c)) {
                        capacity++;
                    }
                }
            }
            s[at + k] = creatures / 10f;
            s[at + 2 + k] = power / 20f;
            s[at + 4 + k] = toughLeft / 20f;
            s[at + 6 + k] = untapped / 10f;
            s[at + 8 + k] = lands / 10f;
            s[at + 10 + k] = capacity / 10f;
            s[at + 12 + k] = zoneSize(p, ZoneType.Graveyard) / 20f;
            s[at + 14 + k] = zoneSize(p, ZoneType.Library) / 60f;
        }
        s[at + 16] = (g.getStack() == null ? 0 : g.getStack().size()) / 5f;
    }

    /**
     * {@code [total, W, U, B, R, G, C]} -- mana currently FLOATING in the player's pool.
     *
     * <p>Only this player's: the opponent's pool is public but is empty at every decision we ever
     * encode (pools empty at end of step, and we never observe a state mid-way through their
     * payment), so encoding it would spend seven scalars on a constant.
     *
     * <p>Shared with GameSession.floatingJson so the numbers the Python encoder reads out of the
     * state JSON and the ones this encoder computes cannot drift apart -- the same coupling
     * manaAvailability already has.
     */
    static int[] floatingMana(Player player) {
        int[] out = new int[7];
        int[] byColor = ManaPlans.poolCounts(player);
        for (int i = 0; i < byColor.length && i + 1 < out.length; i++) {
            out[i + 1] = byColor[i];
            out[0] += byColor[i];
        }
        return out;
    }

    /**
     * {@code [total, W, U, B, R, G]} -- total = count of untapped permanents with at least one
     * usable mana ability; per-color = count of untapped permanents that could currently produce
     * THAT color (a dual counts toward every color it could make). Counted per-CARD, not
     * per-ability. Shared with GameSession.manaJson so the numbers the Python encoder reads out of
     * the state JSON and the ones this encoder uses cannot drift apart.
     */
    static int[] manaAvailability(Player player) {
        int[] out = new int[6];
        if (player == null) {
            return out;
        }
        for (Card c : CombatOverlay.cardsIn(player, ZoneType.Battlefield)) {
            if (CombatOverlay.isTapped(c)) {
                continue;
            }
            boolean[] produced = new boolean[MANA_COLORS.length];
            boolean anyMana = false;
            for (SpellAbility sa : c.getManaAbilities()) {
                AbilityManaPart mp = sa.getManaPart();
                if (mp == null) {
                    continue;
                }
                // A summoning-sick creature cannot pay a {T} cost: a Llanowar Elves cast this turn is not mana now.
                if (c.isCreature() && c.isSick() && sa.getPayCosts() != null && sa.getPayCosts().hasTapCost()) {
                    continue;
                }
                for (int i = 0; i < MANA_COLORS.length; i++) {
                    if (produced[i]) {
                        continue;
                    }
                    try {
                        if (mp.canProduce(MANA_COLORS[i], sa)) {
                            produced[i] = true;
                            anyMana = true;
                        }
                    } catch (Exception ignored) {
                        Failures.fail("StateEncoder.manaAvailability", ignored);
                        // canProduce can depend on choice/context state that isn't safely
                        // queryable outside the actual payment flow.
                    }
                }
            }
            if (!anyMana) {
                // an untap-a-land ability is one more activation of a land: a producer, of its land type's colour
                // (RaceFeatures.untapperSource, the planner's rule), as a "{T}: add" is
                final int[] u = RaceFeatures.untapperSource(c);
                if (u != null) {
                    anyMana = true;
                    for (int i = 0; i < MANA_COLORS.length; i++) {
                        produced[i] = u[1 + i] > 0;
                    }
                }
            }
            if (anyMana) {
                out[0]++;
                for (int i = 0; i < MANA_COLORS.length; i++) {
                    if (produced[i]) {
                        out[1 + i]++;
                    }
                }
                // *** A LAND AN AURA MAKES TAP FOR MORE IS MORE MANA. *** Verdant Haven's extra mana of any colour counts
                // as one more source of each colour it can be, as the planner pays with it (ManaPlans.tapTriggerMana)
                if (c.isLand()) {
                    for (int[] tx : ManaPlans.tapTriggerMana(c)) {
                        out[0] += tx[0];
                        for (int i = 0; i < MANA_COLORS.length && i < tx.length - 1; i++) {
                            if (tx[1 + i] > 0) {
                                out[1 + i]++;
                            }
                        }
                    }
                }
            }
        }
        return out;
    }

    private static int zoneSize(Player p, ZoneType zone) {
        if (p == null) {
            return 0;
        }
        try {
            return CombatOverlay.zoneSize(p, zone);
        } catch (Throwable t) {
            Failures.fail("StateEncoder.zoneSize", t);
            return 0;
        }
    }

}
