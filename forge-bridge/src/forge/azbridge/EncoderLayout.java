package forge.azbridge;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/**
 * Java's view of the encoder layout, CHECKED against Python's at startup.
 *
 * <p>*** THIS IS THE GUARD FOR THE FAILURE THIS PROJECT HAS ALREADY PAID FOR. ***
 * A Java encoder can fall behind Python's layout while every in-JVM evaluation silently computes a
 * different function than the trained net, and nothing raises: the shapes match and the numbers are
 * plausible. So the two implementations are held to a shared, generated contract.
 *
 * <p>The contract is {@code data/encoder_layout.txt}, generated from {@code mtg_az/encoding.py} by
 * {@code tools/gen_encoder_layout.py}. It is TEXT, not JSON, for two reasons that are both about
 * this check being trustworthy rather than about convenience:
 * <ul>
 *   <li>Java has no JSON parser here. {@code JsonUtil} is a deliberate regex extractor, and the only
 *       gson on the Forge jar is Sentry's vendored internal copy.</li>
 *   <li>Hashing "canonical JSON" identically in two languages is a trap -- key order, separators and
 *       number formatting must all agree, and a mismatch surfaces as a spurious failure. A check
 *       that cries wolf gets disabled, which is worse than no check.</li>
 * </ul>
 *
 * <p>WHAT IS COMPARED: the ordered slot NAMES and the structural widths. Java does not need to know
 * what {@code my_floating_C} means to detect that Python now has it at a different index -- and an
 * index shift is exactly the failure mode, because a moved slot silently repoints every feature
 * after it.
 *
 * <p>Verification is unconditional: every corpus records the hash {@link #requireMatch} returns
 * ({@code CorpusFormat.layoutHash}, on the spec Pilot.layout names).
 */
final class EncoderLayout {
    private EncoderLayout() {}

    /** Slot names Java believes in, in order. Compared against the generated spec, never assumed. */
    static final String[] SCALAR_SLOTS = {
        "my_life", "opp_life", "turn", "is_my_turn", "phase_id", "my_hand_size",
        "my_battlefield_size", "opp_hand_size", "opp_battlefield_size", "my_mana_total",
        "my_mana_W", "my_mana_U", "my_mana_B", "my_mana_R", "my_mana_G", "opp_mana_total",
        "opp_mana_W", "opp_mana_U", "opp_mana_B", "opp_mana_R", "opp_mana_G",
        "my_floating_total", "my_floating_W", "my_floating_U", "my_floating_B",
        "my_floating_R", "my_floating_G", "my_floating_C",
        // ^ base prefix (28). Below: 14-phase one-hot, 29-decision one-hot, 3 format flags,
        // 2 library-knowledge slots, then 17 aggregates.
        // *** PHASES ARE PhaseType ENUM NAMES, NOT nameForUi. *** The display strings are resolved
        // through Localizer from res/languages/en-US.properties -- three of them did not match
        // Forge's actual text and first-strike damage was missing entirely, so a noticeable share of
        // rows fell into slot 0, the pre-game bucket. This guard could not see it because both sides carried
        // the same wrong strings. See StateEncoder.PHASE_NAMES.
        "phase_is_", "phase_is_UNTAP", "phase_is_UPKEEP", "phase_is_DRAW",
        "phase_is_MAIN1", "phase_is_COMBAT_BEGIN",
        "phase_is_COMBAT_DECLARE_ATTACKERS", "phase_is_COMBAT_DECLARE_BLOCKERS",
        "phase_is_COMBAT_FIRST_STRIKE_DAMAGE", "phase_is_COMBAT_DAMAGE",
        "phase_is_COMBAT_END", "phase_is_MAIN2", "phase_is_END_OF_TURN", "phase_is_CLEANUP",
        "decision_is_unknown", "decision_is_spell", "decision_is_combat_attack",
        "decision_is_combat_block", "decision_is_target", "decision_is_discard",
        "decision_is_mulligan_bottom", "decision_is_mulligan", "decision_is_mulligan_scry",
        "decision_is_scry", "decision_is_scry_order", "decision_is_surveil_order",
        "decision_is_confirm_trigger", "decision_is_confirm_pay",
        "decision_is_confirm_replacement", "decision_is_confirm", "decision_is_binary",
        "decision_is_cards", "decision_is_permanents", "decision_is_reveal",
        "decision_is_replacement", "decision_is_spell_choice", "decision_is_number",
        "decision_is_mode", "decision_is_optional_cost", "decision_is_color",
        "decision_is_colors", "decision_is_type", "decision_is_zone_change",
        "sideboard_allowed", "deck_size", "is_limited",
        // Library knowledge, added 2026-09-04. Mine only -- the opponent's is private.
        "my_known_top", "my_known_bottom",
        // AGGREGATES, added 2026-09-08: counts and sums the attention pool cannot produce, because
        // a softmax-weighted mean is scale-free. See StateEncoder.aggregates.
        "my_creature_count", "opp_creature_count",
        "my_total_power", "opp_total_power",
        "my_total_toughness_left", "opp_total_toughness_left",
        "my_untapped_creatures", "opp_untapped_creatures",
        "my_lands", "opp_lands",
        "my_mana_capacity", "opp_mana_capacity",
        "my_graveyard_size", "opp_graveyard_size",
        "my_library_size", "opp_library_size",
        "stack_depth",
        "race_my_clock_inv", "race_opp_clock_inv", "race_i_win", "race_margin",
        "my_land_drop_left", "my_spells_cast_this_turn", "opp_spells_cast_this_turn", "my_cards_drawn_this_turn",
        "my_command_effects", "opp_command_effects",
    };

    /**
     * mtg_az.encoding.CARD_FEAT_SLOT_NAMES -- the per-card feature vector, in order.
     *
     * <p>Declared here so {@link CorpusFormat#layoutHash} can be DERIVED in Java rather than read
     * out of Python's spec file. A hash Java merely copies proves the two agree only when someone
     * remembered to regenerate the spec; a hash Java computes proves it every time either side
     * moves. That is the difference between a guard and a comment.
     *
     * <p>*** THESE ARE NOT ALL IDENTITY-DERIVED, WHICH IS EASY TO ASSUME AND WRONG. ***
     * `power` and `toughness` are getNetPower/getNetToughness -- post-buff, post-counter -- and the
     * kw_* flags are the LIVE keyword list, so an aura moves them. What is safe to assume is about
     * ZONES: nothing continuous acts on a card in the library, hand, graveyard or exile.
     */
    static final String[] CARD_FEAT_SLOTS = {
        "tapped", "power", "toughness", "is_creature",
        "can_attack", "can_block", "damage", "is_attacking",
        "is_blocking", "flying", "reach", "first_strike",
        "n_blockers", "blockers_power", "blockers_toughness", "mine",
        "is_attached", "attached_hostile", "host_slot", "host_is_player",
        "n_attached", "n_attached_hostile", "counters", "exiled_is",
        "exiled_by_slot", "exiled_by_zone", "exiled_by_mine", "kw_deathtouch",
        "kw_trample", "kw_vigilance", "kw_menace", "kw_lifelink",
        "kw_indestructible", "kw_hexproof", "kw_protection",
        // Added 2026-09-08: the granted keywords this format actually uses.
        // kw_cant_untap is Sleep, which had no representation at all.
        "kw_haste", "kw_defender", "kw_double_strike", "kw_cant_untap",
        // can_attack is phase-relative and its zero is ambiguous; this one is not.
        "is_summoning_sick",
        "eot_power_boost", "eot_toughness_boost", "pump_capacity", "regen_shield", "regen_available",
        "kw_intimidate", "kw_fear", "kw_landwalk", "kw_unblockable", "kw_shroud", "kw_cant_block",
        "loyalty", "attacks_planeswalker", "is_blocked", "stack_index", "stack_is_activated", "stack_is_trigger",
        "p1p1_counters", "m1m1_counters",
        // what will still hold next turn, apart from sickness, and what is only this turn's
        "attack_prevented", "block_prevented", "eot_effect_power", "eot_effect_toughness", "eot_keyword",
        // what its controller can activate right now to save it, by what each save beats (Saves)
        "save_targeted", "save_destroy", "save_damage", "save_shrink", "save_all",
        // a bloodthirst card in hand or on the stack, its counters on if it resolved now (Bloodthirst.on)
        "bloodthirst_on",
        // ward and prowess as the card has them NOW (a granted one included), ward's cost in mana and in life
        "kw_ward", "ward_mana", "ward_life", "kw_prowess"
    };

    /** Where the keyword one-hots begin; a change here moves every keyword. */
    static final int KEYWORD_SLOT_START = 27;

    /**
     * Decision types, in Python's order. Drives a 29-slot one-hot inside the scalars.
     *
     * <p>Order IS the meaning here: the one-hot is positional, so a type inserted rather than
     * appended silently redefines every type after it. Verified against the spec's
     * {@code vocab_decision_types} rows by {@link #requireMatch}.
     */
    static final String[] DECISION_TYPES = {
        "unknown", "spell", "combat_attack", "combat_block", "target", "discard",
        "mulligan_bottom", "mulligan", "mulligan_scry", "scry", "scry_order", "surveil_order",
        "confirm_trigger", "confirm_pay", "confirm_replacement", "confirm", "binary", "cards",
        "permanents", "reveal", "replacement", "spell_choice", "number", "mode", "optional_cost",
        "color", "colors", "type", "zone_change",
    };

    static final class Mismatch extends RuntimeException {
        Mismatch(String msg) { super(msg); }
    }

    /**
     * One row of the spec: section, key, value.
     *
     * <p>The middle field is a STRING, not an int. Slot rows carry a numeric index
     * ("scalar &lt;tab&gt; 7 &lt;tab&gt; my_battlefield_size") but width rows carry a name
     * ("width &lt;tab&gt; num_zones &lt;tab&gt; 8"), so an int-only parser rejects the whole file
     * at the first width row -- which it did, reporting a "malformed index" for a perfectly
     * well-formed spec.
     */
    private record Row(String section, String key, String value) {}

    private static List<Row> read(Path spec) throws IOException {
        List<Row> rows = new ArrayList<>();
        try (BufferedReader r = Files.newBufferedReader(spec, StandardCharsets.UTF_8)) {
            String line;
            while ((line = r.readLine()) != null) {
                if (line.isEmpty()) {
                    continue;
                }
                String[] p = line.split("\t", 3);
                if (p.length != 3) {
                    throw new Mismatch("malformed spec line (expected 3 tab-separated fields): " + line);
                }
                rows.add(new Row(p[0], p[1], p[2]));
            }
        }
        return rows;
    }

    /** The generated spec's value for one section+key, or null. */
    private static String get(List<Row> rows, String section, String key) {
        for (Row row : rows) {
            if (row.section.equals(section) && row.key.equals(key)) {
                return row.value;
            }
        }
        return null;
    }

    static String layoutHash(List<Row> rows) {
        String h = get(rows, "layout_hash", "0");
        return h == null ? "" : h;
    }

    /**
     * Verify Java's slot names against the generated spec, and return its layout hash.
     *
     * <p>Covers every scalar and both one-hot vocabularies. It compares everything Java DECLARES,
     * so the check tightens on its own as the port grows.
     *
     * <p>NAMES AND ORDER ONLY. This proves the two encoders agree about what slot 41 IS; it proves
     * nothing about the number either of them puts there. Value parity is a separate check against
     * a live Game (tools/encoder_value_parity.py).
     */
    static String requireMatch(Path spec) {
        final List<Row> rows;
        try {
            rows = read(spec);
        } catch (IOException e) {
            throw new Mismatch("cannot read encoder layout spec " + spec + " (" + e
                    + "). Generate it with: python -m tools.gen_encoder_layout --write");
        }
        for (int i = 0; i < SCALAR_SLOTS.length; i++) {
            String want = SCALAR_SLOTS[i];
            String got = get(rows, "scalar", String.valueOf(i));
            if (got == null) {
                throw new Mismatch("scalar slot " + i + " is missing from " + spec
                        + "; Java expects '" + want + "'. Python's encoder has FEWER scalars than "
                        + "Java believes in.");
            }
            if (!got.equals(want)) {
                throw new Mismatch("ENCODER LAYOUT MISMATCH at scalar slot " + i + ": Java has '"
                        + want + "', Python has '" + got + "'. These are different encoders. A "
                        + "moved slot silently repoints every feature after it -- shapes still "
                        + "match and the numbers stay plausible, which is how this went unnoticed "
                        + "for a month in 2026-08. Fix the Java side, or regenerate the spec if "
                        + "Python moved deliberately.");
            }
        }
        if (get(rows, "scalar", String.valueOf(SCALAR_SLOTS.length)) != null) {
            throw new Mismatch(spec + " has a scalar slot " + SCALAR_SLOTS.length + " that Java does not fill; Python's "
                    + "encoder has MORE scalars than Java believes in. Append the slot to SCALAR_SLOTS and fill it.");
        }
        for (int i = 0; i < CARD_FEAT_SLOTS.length; i++) {
            String want = CARD_FEAT_SLOTS[i];
            String got = get(rows, "card_feat", String.valueOf(i));
            if (got == null) {
                throw new Mismatch("card feature slot " + i + " is missing from " + spec
                        + "; Java expects '" + want + "'.");
            }
            if (!got.equals(want)) {
                throw new Mismatch("ENCODER LAYOUT MISMATCH at card feature slot " + i + ": Java "
                        + "has '" + want + "', Python has '" + got + "'. Every per-card feature "
                        + "after this slot is repointed, with matching shapes and plausible "
                        + "numbers -- the 2026-08 failure exactly.");
            }
        }
        checkVocab(rows, "phases", StateEncoder.PHASE_NAMES);
        checkVocab(rows, "decision_types", DECISION_TYPES);
        return layoutHash(rows);
    }

    /**
     * Verify a VOCABULARY against the spec, in order.
     *
     * <p>These drive positional one-hots, so order is the meaning: a phase or decision type
     * INSERTED rather than appended redefines every entry after it, and the resulting net reads a
     * different feature for the same game situation. StateEncoder's PHASE_NAMES carried a comment
     * saying it "MUST match mtg_az.encoding.PHASE_NAMES exactly" -- this turns that comment into
     * something enforced.
     *
     * <p>A vocabulary that is SHORTER on the Java side is still an error, not a partial
     * implementation: the one-hot's width is part of the layout, so a missing tail shifts every
     * scalar that follows the block.
     */
    private static void checkVocab(List<Row> rows, String name, String[] java) {
        String section = "vocab_" + name;
        int pythonCount = 0;
        for (Row row : rows) {
            if (row.section.equals(section)) {
                pythonCount++;
            }
        }
        if (pythonCount != java.length) {
            throw new Mismatch("VOCABULARY SIZE MISMATCH for " + name + ": Java has " + java.length
                    + " entries, Python has " + pythonCount + ". This one-hot's WIDTH is part of "
                    + "the scalar layout, so every scalar after the block is now at a different "
                    + "index.");
        }
        for (int i = 0; i < java.length; i++) {
            String got = get(rows, section, String.valueOf(i));
            if (!java[i].equals(got)) {
                throw new Mismatch("VOCABULARY MISMATCH in " + name + " at index " + i
                        + ": Java has '" + java[i] + "', Python has '" + got + "'. These drive a "
                        + "POSITIONAL one-hot, so from here on the two encoders describe different "
                        + "game situations with the same numbers.");
            }
        }
    }

    /**
     * Standalone check: {@code java -cp ... forge.azbridge.EncoderLayout <spec>}.
     *
     * <p>Exists so the guard can be RUN, and shown to fail, without starting a bridge or a game.
     * A check that has never been observed failing is evidence of nothing -- and this one guards a
     * failure whose whole signature is that nothing happens.
     */
    public static void main(String[] args) {
        if (args.length < 1) {
            System.err.println("usage: EncoderLayout <path to encoder_layout.txt>");
            System.exit(2);
        }
        try {
            String hash = requireMatch(Paths.get(args[0]));
            // Report every block that was actually checked. This said "73 scalar slots" while it
            // was also verifying 35 card features, the phase vocabulary and the decision-type
            // vocabulary -- understating coverage, which is the mirror of the failure this suite
            // exists to prevent. A guard's own account of what it covered has to be accurate in
            // both directions, or nobody can tell a real pass from a partial one.
            System.out.println("layout OK: " + SCALAR_SLOTS.length + " scalars, "
                    + CARD_FEAT_SLOTS.length + " card features, "
                    + StateEncoder.PHASE_NAMES.length + " phases, "
                    + DECISION_TYPES.length + " decision types verified by name AND order; "
                    + "layout_hash " + hash);
        } catch (Mismatch e) {
            System.err.println("LAYOUT MISMATCH: " + e.getMessage());
            System.exit(1);
        }
    }
}
