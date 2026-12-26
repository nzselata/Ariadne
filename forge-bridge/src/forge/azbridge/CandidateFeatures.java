package forge.azbridge;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.cost.Cost;
import forge.game.cost.CostPart;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostSacrifice;
import forge.game.cost.CostTap;
import forge.game.cost.CostUntap;
import forge.card.mana.ManaCost;
import forge.card.mana.ManaCostShard;
import forge.game.spellability.OptionalCost;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

/**
 * What a candidate ACTION is, as features -- not merely which card it involves.
 *
 * <p>*** WHY THIS EXISTS: the candidate encoding could not tell two abilities apart. ***
 * Until now a candidate carried only (primary card, secondary target, 2 ownership flags). Two
 * different activated abilities of the same permanent, aimed at the same target, produced BYTE-
 * IDENTICAL inputs -- so the policy could not prefer one over the other except by accident, and
 * nothing anywhere reported a problem. The decision-type one-hot does not help: it describes the
 * DECISION ("spell"), not the option.
 *
 * <p>The sibling Root project solved the same problem with a 181-wide per-action vector over an
 * explicit class enumeration. This is the equivalent, built from what Forge already knows about a
 * {@link SpellAbility}.
 *
 * <h2>LAYOUT -- APPEND ONLY. THIS COMMENT IS AUTHORITATIVE.</h2>
 * <pre>
 *   0      is_pass                  the "done attacking" / "no action" option (E7)
 *   1      is_spell                 casting, as opposed to activating
 *   2      is_activated_ability
 *   3      is_trigger
 *   4      is_mana_ability          a mana ability is never a real decision on its own
 *   5      is_land_drop
 *   6      mana_value / 10
 *   7..12  req_W,U,B,R,G,C / 5      pips payable ONLY with that colour
 *   13..18 opt_W,U,B,R,G,C / 5      pips that colour CAN pay, among alternatives
 *   19     n_hybrid / 5             two-colour hybrid shards   {W/U}
 *   20     n_twobrid / 5            monocolour hybrid shards   {2/W}
 *   21     n_phyrexian / 5          payable with life          {W/P}
 *   22     n_snow / 5
 *   23     n_x / 5                  X and COLORED_X
 *   24     generic_mana / 10
 *   25     cost_has_tap
 *   26     cost_has_untap
 *   27     cost_has_sacrifice
 *   28     uses_targeting
 *   29     n_targets / 5
 *   30     has_plan                 a bundled mana payment (see ExternalDecisionOption)
 *   31..36 plan_residual W,U,B,R,G,C / 10
 *   37     plan_side_effects / 5
 *   38..56 from_zone one-hot        ZoneType, sorted by NAME (19)
 *   57..   api_type one-hot         ApiType, sorted by NAME (202)
 *   ...    option_type one-hot      the bridge's own option vocabulary, incl. an explicit unknown
 * </pre>
 *
 * <h2>REQUIRED vs OPTIONAL PIPS, because that is what castability turns on</h2>
 * A first version counted only {@code getShardCount(WHITE)} and friends, which counts NOTHING for a
 * hybrid: {@code {W/U}} is not WHITE, so a hybrid cost showed zero for both colours AND zero
 * generic -- its colour requirement was invisible. Worse, collapsing hybrids into the plain pip
 * counts would say {@code {W/U}} is as hard to cast as {@code {W}}, which is the opposite of true.
 *
 * <p>So each shard is decomposed into every colour it CAN be paid with, and split by whether that
 * colour is forced. {@code {W}} sets req_W. {@code {W/U}} sets opt_W and opt_U. {@code {2/W}} sets
 * opt_W (two generic also pays it). {@code {W/P}} sets opt_W (life also pays it). A deck's ability
 * to cast a card follows the OPTIONAL counts, and its colour commitment follows the REQUIRED ones.
 *
 * <pre>
 * </pre>
 *
 * <h2>VOCABULARIES ARE SORTED BY NAME, NEVER BY ORDINAL</h2>
 * {@code ApiType.values()} comes back in DECLARATION order, and Forge is free to insert a value
 * anywhere in that list. An ordinal-based one-hot would then silently redefine every effect after
 * the insertion -- the same positional-shift failure the decision-type vocabulary is pinned against.
 * Sorting by name means only ADDING or REMOVING an effect moves anything, and when that happens the
 * layout hash changes and old checkpoints are correctly refused rather than quietly misread.
 *
 * <h2>*** THIS BLOCK HAS NO PYTHON TWIN, SO IT HAS NO PARITY CHECK. ***</h2>
 * Every other encoder block is verified by {@code tools/encoder_value_parity.py} against Python's
 * implementation. There is no Python implementation of this one and there will not be: Python's
 * encoder is being retired, and it cannot enumerate Forge's ApiType in any case. So the guarantees
 * here have to come from somewhere else, and {@link #coverage} is the beginning of that -- it
 * reports which vocabulary entries were ever ACTUALLY seen, so a block that is structurally present
 * but never exercised is visible rather than assumed correct. Read it the way
 * {@code RootNetParityTest} reports its unused second-node slot.
 */
final class CandidateFeatures {

    /** ZoneType names, sorted. An ability is activated FROM somewhere and that matters. */
    static final String[] ZONES = sortedNames(ZoneType.values());
    /** ApiType names, sorted. This is what distinguishes two abilities of the same permanent. */
    static final String[] APIS = sortedNames(ApiType.values());
    /**
     * The bridge's own option vocabulary. Explicit and append-only rather than discovered, because
     * these are strings this code writes, not an enum something else owns. Slot 0 is UNKNOWN and is
     * counted: a new option type must show up as an unknown in the coverage report rather than
     * silently sharing a slot with something else.
     */
    /**
     * *** "spell" AND "ability" WERE EMITTED BUT NOT LISTED. ***
     * ExternalController writes {@code sa.isLandAbility() ? "land" : "spell"}, and neither "spell"
     * nor "ability" appeared here -- so {@code opt_unknown} fired on most candidates while
     * {@code opt_blank} fired on none. The explicit unknown bucket exists so that a NEW
     * option type is visible as unknown rather than silently absorbed; a bucket that catches the
     * single commonest case is not a signal, it is a constant.
     */
    static final String[] OPTION_TYPES = {
        "unknown", "", "ability", "attack", "attack_gate", "binary", "block", "block_gate", "land",
        "mode", "mulligan_keep", "mulligan_scry", "number", "pass", "scry_bottom", "scry_top",
        "spell", "type",
        // The card-selection paths pass the DECISION name through as the option type
        // (ExternalController.chooseCardsFromCollection / cardOption), so these arrive here too.
        // Measured landing in `unknown`: mostly mulligan_bottom, then discard, a little target.
        "discard", "mulligan_bottom", "permanents", "reveal", "target", "zone_change",
    };

    static final int FLAG_WIDTH = 38;
    static final int ZONE_OFF = FLAG_WIDTH;
    static final int API_OFF = ZONE_OFF + 19;
    static final int OPTION_OFF = API_OFF + 202;
    /**
     * Hand summary, for options that name no entity. See ExternalDecisionOption.handFeat for the
     * measurement that motivated it. Zero for every option that does name one, which is most of
     * them -- those already carry state through the entity's own features.
     */
    static final int HAND_OFF = OPTION_OFF + 24;
    static final String[] HAND_NAMES = {
        "hand_size", "hand_lands", "hand_mean_cmc", "hand_W", "hand_U", "hand_B", "hand_R",
        "hand_G", "hand_colourless", "hand_castable_t1", "mull_tuck", "mull_on_play",
    };
    static final int HAND_WIDTH = 12;

    /**
     * *** THE INTERACTION BLOCK: what this action DOES TO the thing it names. ***
     *
     * <p>Everything before this point describes the action in isolation -- its mana cost, its
     * ApiType, the zone it comes from -- and everything in the two entity feature vectors describes
     * the actor and the target SEPARATELY. Nothing anywhere described the RELATIONSHIP, so the net
     * had to derive "does this block trade favourably" by comparing four scalars across two 35-wide
     * vectors through an MLP, which is exactly the discrete arithmetic this project already
     * documented nets being bad at.
     *
     * <p>On a clone with high overall agreement with Forge, spells agreed nearly always, attacks less,
     * and BLOCKS far less -- and weighting combat heavily in the loss moved blocks not at all. Combat
     * is a small share of decisions and most of the disagreements. When it disagreed, Forge's
     * action was usually the net's SECOND choice: it was not misreading the board, it was failing
     * to order pairings whose distinction is arithmetic.
     *
     * <p>Removal is the same shape and worse: for "deal 3 damage to target creature" the damage
     * amount was not a feature anywhere, so lethality depended on comparing a number latent in the
     * card's text embedding against the target's toughness. Slots 14-15 make it explicit.
     */
    static final int INTERACT_OFF = HAND_OFF + HAND_WIDTH;
    static final String[] INTERACT_NAMES = {
        "has_pairing", "my_power", "my_toughness_left", "their_power", "their_toughness_left",
        "i_kill_them", "they_kill_me", "power_margin", "toughness_margin",
        "their_deathtouch", "their_first_strike", "their_trample", "their_indestructible",
        "my_indestructible", "effect_damage", "effect_kills_target",
        // *** ATTACKING IS ONE-TO-MANY, so the last five summarise the DEFENSE, not a pairing. ***
        // An attack declaration is almost always aimed at a PLAYER, so it has no opposing card to
        // pair with and the twelve slots above stay zero for it -- they were empty on every attack
        // candidate when this block first landed, against mostly filled on blocks. That is the
        // decision type where the clone was weakest, so leaving it empty would have re-collected
        // the corpus for half the fix. What an attack turns on is what could block it and how
        // those blocks go, which is a count over the defender's untapped creatures.
        "n_defenders", "n_defenders_kill_me", "n_defenders_i_kill", "n_profitable_blocks",
        "unblockable",
    };
    static final int INTERACT_WIDTH = 21;

    /**
     * *** ABILITY MAGNITUDE: what this ability does NUMERICALLY. ***
     *
     * <p>The {@code api_*} one-hot names the effect KIND, and that is what separates two abilities
     * of one permanent (see {@link #APIS}). It carries none of the ability's NUMBERS, so two
     * abilities of the SAME kind collapse to byte-identical candidates and the policy chooses
     * between them arbitrarily -- tied logits over options that are not tied.
     *
     * <p><b>Water Servant was byte-identical on nearly every offer</b>. Its two abilities are
     * {@code {U}: +1/-1} and {@code {U}: -1/+1} -- both ApiType.Pump, same cost, same target
     * (itself), so every encoded field matched. Wall of Fire, Nightwing Shade and Cemetery Reaper are
     * the same shape.
     *
     * <p>Loyalty was the same hole one level up: <b>+1/0/-3/-7 was encoded NOWHERE</b>. Planeswalkers
     * looked fine only because their abilities often differ in KIND (Garruk Primal Hunter is Token vs
     * Draw vs Token), and the cases that do share a kind were blind exactly as this predicts --
     * Nissa Worldwaker, and Liliana Vess abilities that differed only in a flag.
     *
     * <p>{@code effect_damage} is the precedent and the argument: DealDamage already got its
     * magnitude for exactly this reason, and Pump never did.
     */
    static final int ABIL_OFF = INTERACT_OFF + INTERACT_WIDTH;
    static final String[] ABIL_NAMES = {
        "is_loyalty_ability", "loyalty_cost", "loyalty_is_plus", "loyalty_is_minus",
        "loyalty_is_ultimate",
        // Signed, so +1/-1 and -1/+1 are opposite vectors rather than the same magnitude.
        "pump_power", "pump_toughness", "pump_amount_is_variable",
    };
    static final int ABIL_WIDTH = 8;

    /**
     * *** THE EFFECT BLOCK, appended after ABIL: what the ability does, all of it. ***
     *
     * <p>Everything before this point reads the ability's ROOT: its ApiType, its cost, one magnitude. A script is a
     * CHAIN (Mind Rot is Discard; Sign in Blood is Draw then LoseLife; Consume Spirit is DealDamage then GainLife)
     * and every link after the root was invisible, as were the numbers on the root when it was not damage or a
     * pump: how many cards, how much life, what size of token, where a ChangeZone moves a card from and to.
     *
     * <p>*** IT ALSO DESCRIBES CHOICES MADE WHILE AN EFFECT RESOLVES. *** A tutor's pick, a reanimation target, a
     * mode, a colour, an edict's sacrifice: those options play no ability of their own, so every column before this
     * one is blank for them and the net chose the card blind to the effect it feeds. They carry the effect as
     * {@link ExternalDecisionOption#contextAbility}, which ONLY this block reads. The older columns keep what they
     * always held for such options, because every net was trained on them that way.
     *
     * <p>Amounts are evaluated on the live board ({@link #liveAmount}); an X paid on casting reads 0 and sets
     * {@code amt_variable}, as the ABIL block does.
     */
    static final int EXTRA_OFF = ABIL_OFF + ABIL_WIDTH;
    /** Option types the first vocabulary never listed. They still fire {@code opt_unknown} there, unchanged. */
    static final String[] OPTION_TYPES_2 = {
        "color", "spell_choice", "replacement", "optional_cost", "card", "confirm", "cards", "mode_choice",
    };
    /** The effect kinds a chain link is marked with, a curated subset of {@link #APIS}: what Limited cards do. */
    static final String[] CHAIN_APIS = {
        "Draw", "Discard", "Mill", "GainLife", "LoseLife", "Token", "PutCounter", "PutCounterAll", "RemoveCounter",
        "DealDamage", "DamageAll", "EachDamage", "Destroy", "DestroyAll", "Sacrifice", "SacrificeAll", "ChangeZone",
        "ChangeZoneAll", "Counter", "Pump", "PumpAll", "Debuff", "Animate", "AnimateAll", "Effect", "Attach",
        "Regenerate", "Fog", "PreventDamage", "GainControl", "Tap", "TapAll", "Untap", "UntapAll", "Fight", "Scry",
        "Dig", "Surveil", "Protection", "ProtectionAll", "CopyPermanent", "Mana", "SetLife", "MustBlock", "Play",
        "RevealHand", "ChooseCard", "ChooseType", "ChooseColor", "Charm",
    };
    /** Granted keywords, matched in a Pump/PumpAll {@code KW$}, an Animate {@code Keywords$} or a Debuff (negative). */
    static final String[][] GRANTS = {
        {"grant_flying", "flying"}, {"grant_first_strike", "first strike"}, {"grant_double_strike", "double strike"},
        {"grant_trample", "trample"}, {"grant_deathtouch", "deathtouch"}, {"grant_lifelink", "lifelink"},
        {"grant_vigilance", "vigilance"}, {"grant_haste", "haste"}, {"grant_reach", "reach"},
        {"grant_indestructible", "indestructible"}, {"grant_hexproof", "hexproof"}, {"grant_shroud", "shroud"},
        {"grant_intimidate", "intimidate"}, {"grant_defender", "defender"},
        {"grant_unblockable", "unblockable"}, {"grant_cant_block", "can't block"},
        {"grant_must_attack", "attacks each"}, {"grant_must_block", "blocks each"},
        {"grant_protection", "protection"},
    };
    static final String[] EXTRA_HEAD = {
        "eff_from_context", "chain_len",
        "color_W", "color_U", "color_B", "color_R", "color_G",
        "amt_draw", "amt_discard", "amt_mill", "amt_life_gain", "amt_life_loss", "amt_tokens", "token_power",
        "token_toughness", "amt_counters_p1p1", "amt_counters_m1m1", "amt_damage_all", "amt_scry", "amt_prevent",
        "amt_variable",
        "cz_from_library", "cz_from_graveyard", "cz_from_hand", "cz_from_battlefield", "cz_from_exile",
        "cz_from_stack", "cz_to_hand", "cz_to_battlefield", "cz_to_graveyard", "cz_to_library", "cz_to_exile",
        "cz_hidden",
        // The option's target when it is a PLAYER: damage and life loss aimed at them, and whether that is lethal.
        "player_hit", "player_hit_lethal",
        // A choice made under an effect that names a CARD (the target sub-decision): what the effect does to it.
        // A spell option carries the same two numbers in the INTERACT block already.
        "tgt_effect_damage", "tgt_effect_kills", "removes_target",
        "cost_discard", "cost_pay_life", "cost_exile", "cost_tap_type", "cost_return", "cost_remove_counter",
        "cost_put_counter", "cost_mill",
        // Mass effects, split by side: how many permanents it touches and how many it kills, mine and theirs.
        "all_mine", "all_theirs", "all_kills_mine", "all_kills_theirs",
    };
    /**
     * *** WHAT A LAND DROP MAKES CASTABLE THIS TURN. *** On a land-drop candidate only: how many cards in hand become
     * castable now that are not castable without a land drop (/5), and the largest mana value castable after it (/10)
     * -- colours included, from the mana planner's own model of the untapped sources (ManaPlans.landUnlock). A tapped
     * land unlocks nothing this turn. The nets could see which lands enter tapped but not what that costs: that is
     * mana arithmetic over the hand and the board, which this column does for them.
     */
    static final String[] LAND_NAMES = {"land_unlocks", "land_max_castable_mv"};
    static final int OPT2_AT = 0;
    static final int HEAD_AT = OPT2_AT + OPTION_TYPES_2.length;
    static final int CHAIN_AT = HEAD_AT + EXTRA_HEAD.length;
    static final int GRANT_AT = CHAIN_AT + CHAIN_APIS.length;
    static final int LAND_AT = GRANT_AT + GRANTS.length;
    /**
     * A HOLD candidate (HoldOptions): is_hold, then the window one-hot (HoldOptions.WINDOWS order); pass_turn on the
     * pass-the-turn candidate, which is NOT a hold (is_hold 0). Set only on those candidates, which otherwise carry
     * their card's first cast option's vector (pass's, for pass the turn) unchanged -- the form tools/hold_relabel.py
     * rebuilds. Append-only: hold_main2 and pass_turn came after the first five.
     */
    static final String[] HOLD_NAMES = {"is_hold", "hold_early", "hold_combat", "hold_answer", "hold_end", "hold_main2",
            "pass_turn"};
    static final int HOLD_AT = LAND_AT + LAND_NAMES.length;
    /**
     * A targeted candidate aimed at a card: the other answers in our hand to that object (AltAnswers): castable now,
     * still castable after paying for this one, and -- for a permanent spell on the stack -- able to target it once it
     * resolves; then answer_breadth, the share of the opponent's estimated unseen nonland cards this candidate's own
     * effect answers (AltAnswers.breadth). Append-only, after the hold columns.
     */
    static final String[] ALT_NAMES = {"alt_answers_now", "alt_answers_after_pay", "alt_answers_on_resolve",
            "answer_breadth"};
    static final int ALT_AT = HOLD_AT + HOLD_NAMES.length;
    /**
     * The OPPONENT'S card an option acts on -- one we may make them discard (a Thoughtseize choice), or the target of
     * our spell (their spell on the stack, their permanent): the share of our nonland cards it answers, in our HAND and
     * in our library and board apart, and our answers to it, in hand (a count) and in the library (a share): an answer
     * in hand is usable now, one in the library only a draw away (AltAnswers.threat). "Take, counter or kill the card
     * that beats us" reads them. Append-only, after the alt-answer columns.
     */
    static final String[] THREAT_NAMES = {"threat_to_hand", "threat_to_deck", "our_answers_in_hand",
            "our_answers_in_deck"};
    static final int THREAT_AT = ALT_AT + ALT_NAMES.length;
    /**
     * Protection, priced by the rules (Protect): on an option aimed at our own permanent, whether an opponent's stack
     * item would remove it and whether what the option grants (indestructible, hexproof, protection) beats that; on a
     * protection colour choice, whether the colour beats a threat on the stack and the share of the opponent's
     * estimated cards of that colour. Append-only, after the threat columns.
     */
    static final String[] PROTECT_NAMES = {"target_under_attack", "protects_target", "colour_beats_incoming",
            "colour_share_estimate"};
    static final int PROTECT_AT = THREAT_AT + THREAT_NAMES.length;
    /**
     * Whether the card this option aims at can be saved from it right now by its controller (Saves.dodges: a hexproof,
     * protection or blink they can activate, or a regenerate / indestructible / toughness save that beats this kind of
     * removal). A feature, not a rule: making them spend the mana can still be the play. Append-only, after protection.
     */
    static final String[] DODGE_NAMES = {"target_dodges"};
    static final int DODGE_AT = PROTECT_AT + PROTECT_NAMES.length;
    /**
     * A permanent spell's own enters trigger, if it targets (EtbTargets): that it does, how many legal targets of the
     * opponent's and of ours it has on the board now (each /5, capped at 1), and IDLE -- it is removal and nothing of
     * theirs can be aimed at, so casting now wastes it. Append-only, after the dodge column.
     */
    static final String[] ETB_NAMES = {"etb_targets", "etb_targets_theirs", "etb_targets_ours", "etb_idle"};
    static final int ETB_AT = DODGE_AT + DODGE_NAMES.length;
    /** The "yes" of an unless-cost decision (UnlessFeatures): what we pay, what it leaves, which way it works, whose
     *  ability asks, what a counter has at stake. Append-only, after the enters-trigger columns. */
    static final String[] UNLESS_NAMES = UnlessFeatures.NAMES;
    static final int UNLESS_AT = ETB_AT + ETB_NAMES.length;
    /** The optional costs a cast pays. Each paid set is its own candidate (LegalMoves.azCostVariants), the way
     *  each charm mode is, so these name which version this is; what the version does reaches the effect columns
     *  through the kicker-gated walk (optionalGateMet) and the kicked-only enters trigger (EtbTargets). "Other" is any
     *  optional cost but these and an alternative cost. Append-only, after the unless-cost columns. */
    static final String[] OPTPAID_NAMES = {"paid_kicker", "paid_kicker_2", "paid_buyback", "paid_entwine",
            "paid_other_optional"};
    static final int OPTPAID_AT = UNLESS_AT + UNLESS_NAMES.length;
    /**
     * *** WHAT A PERMANENT'S OWN ENTERS TRIGGERS DO, ON A CAST OF IT. *** The effect walk reads the cast's own chain,
     * which for a permanent is only "put it onto the battlefield": Mulldrifter's draw, Massacre Wurm's sweep and a kicked
     * Bushwhacker's team pump are enters triggers, and the card vector knows them only as text, never at their size on
     * this board or for this version. This block walks each of the card's own enters triggers (EtbTargets.ownEtb: a
     * kicked-only one only for a kicked version) as the spell walk does: links, amounts, zones, damage or life loss to
     * a player, targeted removal, mass effects by side, effect kinds and granted keywords. Columns of its own, never the
     * spell's: writing triggers into the spell columns would change what every existing creature's inputs mean.
     * Append-only, after the paid-cost columns.
     */
    static final String[] ETBX_AMT = {"amt_draw", "amt_discard", "amt_mill", "amt_life_gain", "amt_life_loss",
            "amt_tokens", "token_power", "token_toughness", "amt_counters_p1p1", "amt_counters_m1m1", "amt_damage_all",
            "amt_scry", "amt_prevent", "amt_variable", "cz_from_library", "cz_from_graveyard", "cz_from_hand",
            "cz_from_battlefield", "cz_from_exile", "cz_from_stack", "cz_to_hand", "cz_to_battlefield", "cz_to_graveyard",
            "cz_to_library", "cz_to_exile", "cz_hidden", "all_mine", "all_theirs", "all_kills_mine", "all_kills_theirs"};
    static final int ETBX_AT = OPTPAID_AT + OPTPAID_NAMES.length;
    /** chain_len, then ETBX_AMT, then damage-or-loss to a player and targeted removal; then kinds, then grants */
    static final int ETBX_CHAIN = ETBX_AT + 1 + ETBX_AMT.length + 2;
    static final int ETBX_GRANT = ETBX_CHAIN + CHAIN_APIS.length;
    static final int ETBX_WIDTH = ETBX_GRANT + GRANTS.length - ETBX_AT;
    static final int EXTRA_WIDTH = ETBX_AT + ETBX_WIDTH;
    static final int DIM = EXTRA_OFF + EXTRA_WIDTH;

    private static final Map<String, Integer> OPTION2_IDX = index(OPTION_TYPES_2);
    private static final Map<String, Integer> HEAD_IDX = index(EXTRA_HEAD);
    private static final Map<ApiType, Integer> CHAIN_IDX = new java.util.EnumMap<>(ApiType.class);

    static {
        for (int i = 0; i < CHAIN_APIS.length; i++) {
            // valueOf throws on a name Forge does not have: a curated list that silently lost an entry would leave its
            // slot at zero forever.
            CHAIN_IDX.put(ApiType.valueOf(CHAIN_APIS[i]), i);
        }
    }

    private static int h(String name) {
        final Integer i = HEAD_IDX.get(name);
        if (i == null) {
            throw new IllegalStateException("no EXTRA slot named " + name);
        }
        return EXTRA_OFF + HEAD_AT + i;
    }

    private static final int H_CTX = h("eff_from_context"), H_LEN = h("chain_len"), H_COLOR = h("color_W"),
            H_DRAW = h("amt_draw"), H_DISCARD = h("amt_discard"), H_MILL = h("amt_mill"),
            H_GAIN = h("amt_life_gain"), H_LOSS = h("amt_life_loss"), H_TOKENS = h("amt_tokens"),
            H_TOKP = h("token_power"), H_TOKT = h("token_toughness"), H_P1 = h("amt_counters_p1p1"),
            H_M1 = h("amt_counters_m1m1"), H_DMGALL = h("amt_damage_all"), H_SCRY = h("amt_scry"),
            H_PREVENT = h("amt_prevent"), H_VAR = h("amt_variable"), H_FROM = h("cz_from_library"),
            H_TO = h("cz_to_hand"), H_HIDDEN = h("cz_hidden"), H_PHIT = h("player_hit"),
            H_PLETHAL = h("player_hit_lethal"), H_TDMG = h("tgt_effect_damage"), H_TKILL = h("tgt_effect_kills"),
            H_REMOVES = h("removes_target"), H_CDISC = h("cost_discard"), H_CLIFE = h("cost_pay_life"),
            H_CEXILE = h("cost_exile"), H_CTAPTYPE = h("cost_tap_type"), H_CRETURN = h("cost_return"),
            H_CREMOVE = h("cost_remove_counter"), H_CPUT = h("cost_put_counter"), H_CMILL = h("cost_mill"),
            H_ALLMINE = h("all_mine"), H_ALLTHEIRS = h("all_theirs"), H_KILLMINE = h("all_kills_mine"),
            H_KILLTHEIRS = h("all_kills_theirs");
    private static final String[] FROM_ZONES = {"Library", "Graveyard", "Hand", "Battlefield", "Exile", "Stack"};
    private static final String[] TO_ZONES = {"Hand", "Battlefield", "Graveyard", "Library", "Exile"};
    private static final java.util.regex.Pattern TOKEN_PT = java.util.regex.Pattern.compile("^[a-z]+_(\\d+)_(\\d+)_");
    private static final int MAX_CHAIN = 8;

    /** The EFFECT block (see {@link #EXTRA_OFF}). Never throws: a link that cannot be read contributes nothing. */
    static void fillExtra(float[] f, SpellAbility sa, ExternalDecisionOption opt) {
        if (opt != null) {
            final Integer o2 = OPTION2_IDX.get(opt.optionType == null ? "" : opt.optionType);
            if (o2 != null) {
                f[EXTRA_OFF + OPT2_AT + o2] = 1f;
            }
            final int cm = opt.colorMask & 0xFF;
            for (int i = 0; i < 5; i++) {
                if ((cm & forge.card.MagicColor.WUBRG[i]) != 0) {
                    f[H_COLOR + i] = 1f;
                }
            }
        }
        final boolean fromContext = sa == null && opt != null && opt.contextAbility != null;
        final SpellAbility eff = sa != null ? sa : (opt == null ? null : opt.contextAbility);
        if (eff == null) {
            return;
        }
        f[H_CTX] = fromContext ? 1f : 0f;
        final Card host = eff.getHostCard();
        final forge.game.Game game = host == null ? null : host.getGame();
        forge.game.player.Player me = null;
        try {
            me = eff.getActivatingPlayer();
        } catch (RuntimeException ignored) {
            Failures.fail("CandidateFeatures.fillExtra.activator", ignored);
            // an ability not yet activated names no activator; fall back to the host's controller below
        }
        if (me == null && host != null) {
            me = host.getController();
        }
        try {
            fillCostExtra(f, eff);
        } catch (RuntimeException ignored) {
            Failures.fail("CandidateFeatures.fillExtra.cost", ignored);
            // a cost that cannot be read leaves its slots at zero
        }
        if (sa != null) {
            for (OptionalCost oc : sa.getRootAbility().getOptionalCosts()) {
                switch (oc) {
                    case Kicker1 -> f[EXTRA_OFF + OPTPAID_AT] = 1f;
                    case Kicker2 -> {
                        f[EXTRA_OFF + OPTPAID_AT] = 1f;
                        f[EXTRA_OFF + OPTPAID_AT + 1] = 1f;
                    }
                    case Buyback -> f[EXTRA_OFF + OPTPAID_AT + 2] = 1f;
                    case Entwine -> f[EXTRA_OFF + OPTPAID_AT + 3] = 1f;
                    case AltCost -> { }
                    default -> f[EXTRA_OFF + OPTPAID_AT + 4] = 1f;
                }
            }
        }
        final int[] walked = walkChain(f, eff, game, me, host);
        final int n = walked[0];
        final int dmgToPlayer = walked[1];
        final boolean removes = walked[2] == 1;
        if (sa != null && game != null && me != null) {
            etbEffects(f, sa, game, me);
        }
        f[H_LEN] = n / 5f;
        f[H_REMOVES] = removes ? 1f : 0f;
        if (opt == null || game == null) {
            return;
        }
        try {
            // a damage chain's option is its biggest link's target (ExternalController.damageChainLink): that link's
            // damage is what the target takes, never the chain's sum (its links must aim at different targets)
            final SpellAbility chainLink = ExternalController.damageChainLink(eff);
            final int toTarget = chainLink == null ? dmgToPlayer
                    : Math.max(0, liveAmount(chainLink.getHostCard(), chainLink.getParam("NumDmg"), chainLink));
            final forge.game.player.Player tp = targetPlayer(opt, game);
            if (tp != null && toTarget > 0) {
                f[H_PHIT] = toTarget / 10f;
                f[H_PLETHAL] = toTarget >= tp.getLife() && tp.canLoseLife()
                        && !tp.cantLoseForZeroOrLessLife() ? 1f : 0f;
            }
            if (fromContext && !opt.isPlayerEntity && opt.entityId >= 0) {
                final Card tc = game.findById(opt.entityId);
                if (tc != null && tc.isCreature() && tc.isInZone(ZoneType.Battlefield)) {
                    final float[] pair = spellPairing(chainLink != null ? chainLink : eff, tc);
                    f[H_TDMG] = pair[14];
                    f[H_TKILL] = pair[15];
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CandidateFeatures.fillExtra.pairing", ignored);
            // a target that cannot be resolved leaves the pairing slots at zero
        }
    }

    /**
     * Whether a link's optional-cost condition ("if it was kicked", "if the bargain was paid", and their negations) holds
     * for the version being described, read from its root's paid costs the way SpellAbilityCondition reads them at
     * resolution. Any other condition is not checked here: a link gated on the board (threshold, metalcraft) still
     * describes what the card can do, and checking it would change every such card's columns.
     */
    static boolean optionalGateMet(SpellAbility s) {
        final String c = s.getParam("Condition");
        if (c == null) {
            return true;
        }
        try {
            return switch (c.trim()) {
                case "Kicked" -> s.isKicked();
                case "Kicked 1" -> s.isOptionalCostPaid(OptionalCost.Kicker1);
                case "Kicked 2" -> s.isOptionalCostPaid(OptionalCost.Kicker2);
                case "Bargain" -> s.isBargained();
                case "OptionalCost" -> Boolean.parseBoolean(s.getParamOrDefault("ConditionOptionalPaid", "true"))
                        == s.isOptionalCostPaid(OptionalCost.Generic);
                default -> true;
            };
        } catch (RuntimeException e) {
            Failures.fail("CandidateFeatures.optionalGateMet", e);
            return true;
        }
    }

    /** One ability chain walked into {@code f}'s chain, grant and amount slots: {links walked, damage and life loss
     *  dealt to a player, targeted removal 0/1}. Never throws: an unreadable link contributes nothing. */
    private static int[] walkChain(float[] f, SpellAbility eff, forge.game.Game game, forge.game.player.Player me,
                                   Card host) {
        int n = 0;
        int dmgToPlayer = 0;
        boolean removes = false;
        for (SpellAbility s = eff; s != null && n < MAX_CHAIN; s = s.getSubAbility()) {
            if (!optionalGateMet(s)) {
                continue;                      // "if kicked" on a version not kicked: not part of what it does
            }
            n++;
            try {
                final ApiType api = s.getApi();
                if (api == null) {
                    continue;
                }
                final Integer ci = CHAIN_IDX.get(api);
                if (ci != null) {
                    f[EXTRA_OFF + CHAIN_AT + ci] = 1f;
                }
                switch (api) {
                    case Draw -> f[H_DRAW] += amount(f, s, "NumCards", 1) / 10f;
                    case Discard -> f[H_DISCARD] += amount(f, s, "NumCards", 1) / 10f;
                    case Mill -> f[H_MILL] += amount(f, s, "NumCards", 1) / 10f;
                    case GainLife -> f[H_GAIN] += amount(f, s, "LifeAmount", 0) / 10f;
                    case LoseLife -> {
                        final int a = amount(f, s, "LifeAmount", 0);
                        f[H_LOSS] += a / 10f;
                        dmgToPlayer += a;
                    }
                    case DealDamage -> dmgToPlayer += amount(f, s, "NumDmg", 0);
                    case Token -> {
                        f[H_TOKENS] += amount(f, s, "TokenAmount", 1) / 10f;
                        final String script = s.getParam("TokenScript");
                        if (script != null) {
                            final java.util.regex.Matcher m = TOKEN_PT.matcher(script.split(",")[0].trim());
                            if (m.find()) {
                                f[H_TOKP] = Math.max(f[H_TOKP], Integer.parseInt(m.group(1)) / 10f);
                                f[H_TOKT] = Math.max(f[H_TOKT], Integer.parseInt(m.group(2)) / 10f);
                            }
                        }
                    }
                    case PutCounter, PutCounterAll -> {
                        final String type = String.valueOf(s.getParam("CounterType")).toUpperCase(Locale.ROOT);
                        final int a = amount(f, s, "CounterNum", 1);
                        if (type.contains("M1M1")) {
                            f[H_M1] += a / 10f;
                        } else if (type.contains("P1P1")) {
                            f[H_P1] += a / 10f;
                        }
                    }
                    case DamageAll -> f[H_DMGALL] += amount(f, s, "NumDmg", 0) / 10f;
                    case Scry -> f[H_SCRY] += amount(f, s, "ScryNum", 1) / 10f;
                    case Surveil -> f[H_SCRY] += amount(f, s, "Amount", 1) / 10f;
                    case PreventDamage -> f[H_PREVENT] += amount(f, s, "Amount", 0) / 10f;
                    case ChangeZone, ChangeZoneAll -> {
                        final String from = String.valueOf(s.getParam("Origin"));
                        final String to = String.valueOf(s.getParam("Destination"));
                        for (int i = 0; i < FROM_ZONES.length; i++) {
                            if (from.contains(FROM_ZONES[i])) {
                                f[H_FROM + i] = 1f;
                            }
                        }
                        for (int i = 0; i < TO_ZONES.length; i++) {
                            if (to.contains(TO_ZONES[i])) {
                                f[H_TO + i] = 1f;
                            }
                        }
                        if ("True".equalsIgnoreCase(s.getParam("Hidden"))) {
                            f[H_HIDDEN] = 1f;
                        }
                        if (s.usesTargeting() && from.contains("Battlefield") && !to.contains("Battlefield")) {
                            removes = true;
                        }
                    }
                    case Destroy, GainControl, Counter -> removes |= s.usesTargeting();
                    default -> { }
                }
                grants(f, s, api);
                if (game != null && me != null) {
                    massEffect(f, s, api, game, me, host);
                }
            } catch (RuntimeException ignored) {
                Failures.fail("CandidateFeatures.walkChain", ignored);
                // one unreadable link does not blank the others
            }
        }
        return new int[]{n, dmgToPlayer, removes ? 1 : 0};
    }

    /** The enters-trigger block of a cast, once per cast ability per option build: every candidate of it (one per
     *  target) shares it, and the board does not change while one decision's options are scored. */
    private static final ThreadLocal<java.util.IdentityHashMap<SpellAbility, float[]>> ETBX_MEMO =
            ThreadLocal.withInitial(java.util.IdentityHashMap::new);
    private static final float[] NO_ETBX = new float[0];

    /** A spell decision's options are being built: enters triggers are read afresh. */
    static void newOptions() {
        ETBX_MEMO.get().clear();
    }

    private static void etbEffects(float[] f, SpellAbility cast, forge.game.Game game, forge.game.player.Player me) {
        final java.util.IdentityHashMap<SpellAbility, float[]> memo = ETBX_MEMO.get();
        float[] e = memo.get(cast);
        if (e == null) {
            e = etbEffectsOf(cast, game, me);
            memo.put(cast, e);
        }
        System.arraycopy(e, 0, f, EXTRA_OFF + ETBX_AT, e.length);
    }

    private static float[] etbEffectsOf(SpellAbility cast, forge.game.Game game, forge.game.player.Player me) {
        final java.util.List<SpellAbility> etbs = EtbTargets.ownEtb(cast);
        if (etbs.isEmpty()) {
            return NO_ETBX;
        }
        final float[] s = new float[DIM];
        int n = 0;
        int dmg = 0;
        boolean removes = false;
        for (SpellAbility x : etbs) {
            final forge.game.player.Player prev = x.getActivatingPlayer();
            x.setActivatingPlayer(me);
            try {
                final int[] w = walkChain(s, x, game, me, cast.getHostCard());
                n += w[0];
                dmg += w[1];
                removes |= w[2] == 1;
            } finally {
                if (prev != null) {
                    x.setActivatingPlayer(prev);
                }
            }
        }
        final float[] e = new float[ETBX_WIDTH];
        e[0] = n / 5f;
        for (int i = 0; i < ETBX_AMT.length; i++) {
            e[1 + i] = s[h(ETBX_AMT[i])];
        }
        e[1 + ETBX_AMT.length] = dmg / 10f;
        e[2 + ETBX_AMT.length] = removes ? 1f : 0f;
        System.arraycopy(s, EXTRA_OFF + CHAIN_AT, e, ETBX_CHAIN - ETBX_AT, CHAIN_APIS.length);
        System.arraycopy(s, EXTRA_OFF + GRANT_AT, e, ETBX_GRANT - ETBX_AT, GRANTS.length);
        return e;
    }

    /** A chain link's amount parameter at its live value; a non-literal one also sets amt_variable. */
    private static int amount(float[] f, SpellAbility s, String param, int dflt) {
        final String a = s.getParam(param);
        if (a == null || a.isBlank()) {
            return dflt;
        }
        if (!isPlainInt(a)) {
            f[H_VAR] = 1f;
        }
        return liveAmount(s.getHostCard(), a, s);
    }

    private static forge.game.player.Player targetPlayer(ExternalDecisionOption opt, forge.game.Game game) {
        int id;
        if (opt.secondaryIsPlayerEntity && opt.secondaryEntityId >= 0) {
            id = opt.secondaryEntityId;
        } else if (opt.isPlayerEntity && opt.entityId >= 0) {
            id = opt.entityId;
        } else {
            return null;
        }
        if (id >= ExternalController.PLAYER_TARGET_BASE) {
            id -= ExternalController.PLAYER_TARGET_BASE;
        }
        for (forge.game.player.Player p : game.getPlayers()) {
            if (p.getId() == id) {
                return p;
            }
        }
        return null;
    }

    private static void fillCostExtra(float[] f, SpellAbility sa) {
        final Cost cost = sa.getPayCosts();
        if (cost == null) {
            return;
        }
        for (CostPart part : cost.getCostParts()) {
            if (part instanceof forge.game.cost.CostDiscard) {
                f[H_CDISC] = 1f;
            } else if (part instanceof forge.game.cost.CostPayLife) {
                f[H_CLIFE] += part.getAbilityAmount(sa) / 10f;
            } else if (part instanceof forge.game.cost.CostExile) {
                f[H_CEXILE] = 1f;
            } else if (part instanceof forge.game.cost.CostTapType) {
                f[H_CTAPTYPE] = 1f;
            } else if (part instanceof forge.game.cost.CostReturn) {
                f[H_CRETURN] = 1f;
            } else if (part instanceof forge.game.cost.CostMill) {
                f[H_CMILL] = 1f;
            } else if (!sa.isPwAbility() && part instanceof forge.game.cost.CostRemoveCounter) {
                f[H_CREMOVE] = 1f;       // a walker's loyalty cost is the ABIL block's; this is every other counter
            } else if (!sa.isPwAbility() && part instanceof forge.game.cost.CostPutCounter) {
                f[H_CPUT] = 1f;
            }
        }
    }

    /** Keywords a link grants (+1) or removes (-1), matched on the script text of its keyword parameter. */
    private static void grants(float[] f, SpellAbility s, ApiType api) {
        final String kw;
        final float sign;
        if (api == ApiType.Pump || api == ApiType.PumpAll) {
            kw = s.getParam("KW");
            sign = 1f;
        } else if (api == ApiType.Animate || api == ApiType.AnimateAll) {
            kw = s.getParam("Keywords");
            sign = 1f;
        } else if (api == ApiType.Debuff) {
            kw = s.getParam("Keywords");
            sign = -1f;
        } else if (api == ApiType.Protection || api == ApiType.ProtectionAll) {
            f[EXTRA_OFF + GRANT_AT + GRANTS.length - 1] = 1f;
            return;
        } else if (api == ApiType.MustBlock) {
            f[EXTRA_OFF + GRANT_AT + GRANTS.length - 2] = 1f;
            return;
        } else {
            return;
        }
        if (kw == null) {
            return;
        }
        final String t = kw.toLowerCase(Locale.ROOT);
        for (int i = 0; i < GRANTS.length; i++) {
            if (t.contains(GRANTS[i][1])) {
                f[EXTRA_OFF + GRANT_AT + i] = sign;
            }
        }
    }

    /** A mass effect's reach, split by side: permanents it touches, and creatures it kills. */
    private static void massEffect(float[] f, SpellAbility s, ApiType api, forge.game.Game game,
                                   forge.game.player.Player me, Card host) {
        if (api != ApiType.DamageAll && api != ApiType.DestroyAll && api != ApiType.PumpAll
                && api != ApiType.TapAll && api != ApiType.PutCounterAll && api != ApiType.SacrificeAll
                && api != ApiType.UntapAll) {
            return;
        }
        if (s.getParam("ValidCards") == null) {
            return;
        }
        final int[] r = massReach(s, api, game, me, host);
        f[H_ALLMINE] += r[0] / 10f;
        f[H_ALLTHEIRS] += r[1] / 10f;
        f[H_KILLMINE] += r[2] / 10f;
        f[H_KILLTHEIRS] += r[3] / 10f;
    }

    /**
     * A mass effect's reach split by side: {permanents of mine it touches, of theirs, my creatures it kills, theirs}.
     * {@code s} carries ValidCards and is one of massEffect's kinds. Read by massEffect's features.
     */
    static int[] massReach(SpellAbility s, ApiType api, forge.game.Game game, forge.game.player.Player me, Card host) {
        final String valid = s.getParam("ValidCards");
        final int dmg = api == ApiType.DamageAll ? liveAmount(host, s.getParam("NumDmg"), s) : 0;
        final int def = api == ApiType.PumpAll ? liveAmount(host, s.getParam("NumDef"), s) : 0;
        int mine = 0, theirs = 0, killMine = 0, killTheirs = 0;
        for (Card c : forge.game.card.CardLists.getValidCards(game.getCardsIn(ZoneType.Battlefield), valid, me, host,
                s)) {
            final boolean ours = me.equals(c.getController());
            if (ours) {
                mine++;
            } else {
                theirs++;
            }
            boolean dies = false;
            if (c.isCreature()) {
                final int tl = toughnessLeft(c);
                final boolean ind = kw(c, forge.game.keyword.Keyword.INDESTRUCTIBLE);
                // as spellPairing's kill flag reads one target: damage a prevention effect in play would stop (Forge's
                // prediction, asked only when one exists or the creature has protection), a shield already up unless
                // the spell says it can't be regenerated; a shrink to zero toughness and a sacrifice stop at neither
                int dealt = dmg;
                boolean shield = false;
                try {
                    if (dmg > 0 && (kw(c, forge.game.keyword.Keyword.PROTECTION)
                            || !EnumScope.repTypeAbsentNow(game, forge.game.replacement.ReplacementType.DamageDone))) {
                        dealt = Math.max(0, forge.ai.ComputerUtilCombat.predictDamageTo(c, dmg, host, false));
                    }
                    shield = (api == ApiType.DamageAll || api == ApiType.DestroyAll) && c.getShieldCount() > 0
                            && !cantRegenerate(s);
                } catch (RuntimeException e) {
                    Failures.fail("CandidateFeatures.massEffect.survives", e);
                }
                dies = (api == ApiType.DamageAll && !ind && !shield && dealt > 0 && dealt >= tl)
                        || (api == ApiType.DestroyAll && !ind && !shield)
                        || (api == ApiType.PumpAll && def < 0 && tl + def <= 0)
                        || api == ApiType.SacrificeAll;
            }
            if (dies) {
                if (ours) {
                    killMine++;
                } else {
                    killTheirs++;
                }
            }
        }
        return new int[]{mine, theirs, killMine, killTheirs};
    }


    private static final Map<String, Integer> ZONE_IDX = index(ZONES);
    private static final Map<String, Integer> API_IDX = index(APIS);
    private static final Map<String, Integer> OPTION_IDX = index(OPTION_TYPES);

    /** Which vocabulary entries have actually been seen. Reported, so a vacuous block is visible. */
    private static final boolean[] API_SEEN = new boolean[202];
    private static final boolean[] ZONE_SEEN = new boolean[19];
    private static final boolean[] OPTION_SEEN = new boolean[24];
    private static int unknownOptionTypes = 0;
    /** WHICH strings fell through, not just how many. A count says an unknown type
     *  exists; only the name says which line to fix, and this bucket held most of
     *  all candidates for months while the counter faithfully reported a number
     *  nobody could act on. Bounded so a pathological stream cannot grow it. */
    private static final java.util.Set<String> UNKNOWN_OPTION_NAMES =
            java.util.concurrent.ConcurrentHashMap.newKeySet();


    /**
     * Shard families Forge does not expose a predicate for, named explicitly.
     *
     * <p>Name sets rather than inferred predicates, and an UNCLASSIFIED COUNTER rather than a silent
     * default: {@code W2} and {@code CW} both have a single colour bit and would otherwise be
     * indistinguishable from plain {@code W}, which would record a flexible cost as a forced one. If
     * Forge adds a shard family, it lands in neither set and shows up in {@link #coverage} as
     * unclassified instead of quietly being treated as mono-coloured.
     */
    private static final java.util.Set<String> TWOBRID =
            java.util.Set.of("W2", "U2", "B2", "R2", "G2");
    private static final java.util.Set<String> COLORLESS_HYBRID =
            java.util.Set.of("CW", "CU", "CB", "CR", "CG");
    private static final java.util.Set<String> MONO =
            java.util.Set.of("WHITE", "BLUE", "BLACK", "RED", "GREEN", "COLORLESS");
    private static final java.util.Set<String> XSHARDS = java.util.Set.of("X", "COLORED_X");
    private static int unclassifiedShards = 0;

    private CandidateFeatures() {
    }

    static {
        if (ZONES.length != 19 || APIS.length != 202 || OPTION_TYPES.length != 24) {
            throw new IllegalStateException(
                    "vocabulary sizes moved: zones=" + ZONES.length + " apis=" + APIS.length
                    + " options=" + OPTION_TYPES.length + ". The widths above are baked into DIM "
                    + "and into every checkpoint's layout hash -- update them deliberately, do not "
                    + "let DIM float, or a corpus and a net will disagree about where a feature is.");
        }
    }

    private static String[] sortedNames(Enum<?>[] values) {
        String[] out = new String[values.length];
        for (int i = 0; i < values.length; i++) {
            out[i] = values[i].name();
        }
        Arrays.sort(out);
        return out;
    }

    private static Map<String, Integer> index(String[] names) {
        Map<String, Integer> m = new HashMap<>();
        for (int i = 0; i < names.length; i++) {
            m.put(names[i], i);
        }
        return m;
    }

    /**
     * Features for one candidate. {@code sa} may be null (a non-spell decision), in which case only
     * the option-level flags are set -- which is correct, not a degradation: a mulligan keep really
     * does have no mana cost or source zone.
     */
    /** Remaining toughness: what still has to be dealt before it dies. */
    private static int toughnessLeft(forge.game.card.Card c) {
        return Math.max(0, c.getNetToughness() - c.getDamage());
    }

    private static boolean kw(forge.game.card.Card c, forge.game.keyword.Keyword k) {
        try {
            return c.hasKeyword(k);
        } catch (RuntimeException e) {
            Failures.fail("CandidateFeatures.kw", e);
            return false;
        }
    }

    /**
     * The pairing block for a COMBAT option: {@code mine} fights {@code theirs}.
     *
     * <p>Deathtouch makes any nonzero power lethal, and indestructible makes nothing lethal; both
     * are resolved HERE rather than left as flags for the net to combine, because combining them is
     * the arithmetic it was demonstrably not doing.
     */
    static float[] combatPairing(forge.game.card.Card mine, forge.game.card.Card theirs) {
        final float[] f = new float[INTERACT_WIDTH];
        if (mine == null || theirs == null) {
            return f;
        }
        final int mp = mine.getNetPower();
        final int tp = theirs.getNetPower();
        final int ml = toughnessLeft(mine);
        final int tl = toughnessLeft(theirs);
        final boolean myDt = kw(mine, forge.game.keyword.Keyword.DEATHTOUCH);
        final boolean theirDt = kw(theirs, forge.game.keyword.Keyword.DEATHTOUCH);
        final boolean myInd = kw(mine, forge.game.keyword.Keyword.INDESTRUCTIBLE);
        final boolean theirInd = kw(theirs, forge.game.keyword.Keyword.INDESTRUCTIBLE);
        f[0] = 1f;
        f[1] = mp / 10f;
        f[2] = ml / 10f;
        f[3] = tp / 10f;
        f[4] = tl / 10f;
        f[5] = (!theirInd && (mp >= tl || (myDt && mp > 0))) ? 1f : 0f;
        f[6] = (!myInd && (tp >= ml || (theirDt && tp > 0))) ? 1f : 0f;
        f[7] = (mp - tl) / 10f;
        f[8] = (ml - tp) / 10f;
        f[9] = theirDt ? 1f : 0f;
        f[10] = kw(theirs, forge.game.keyword.Keyword.FIRST_STRIKE) ? 1f : 0f;
        f[11] = kw(theirs, forge.game.keyword.Keyword.TRAMPLE) ? 1f : 0f;
        f[12] = theirInd ? 1f : 0f;
        f[13] = myInd ? 1f : 0f;
        return f;
    }

    /**
     * An attack declaration, summarised by what can BLOCK it.
     *
     * <p>{@link #combatPairing} cannot serve this: an attack names a player, not a card, so there
     * is no opposing creature to resolve against. The counts here answer the questions an attack
     * decision actually turns on -- can it be blocked at all, does any block trade in the
     * defender's favour, and how many of their creatures die if they take one.
     *
     * <p>PROFITABLE means profitable FOR THE DEFENDER: their creature kills mine and survives. A
     * defender with two such blockers is a different board from one with two chump blockers, and
     * both look identical to a raw count.
     *
     * <p>Counts are scaled by 10 like every other quantity here, so a board of five potential
     * blockers reads 0.5 rather than saturating the trunk.
     */
    static float[] attackPairing(forge.game.card.Card attacker, forge.game.player.Player defender) {
        final float[] f = new float[INTERACT_WIDTH];
        if (attacker == null || defender == null) {
            return f;
        }
        final int mp = attacker.getNetPower();
        final int ml = toughnessLeft(attacker);
        final boolean myDt = kw(attacker, forge.game.keyword.Keyword.DEATHTOUCH);
        final boolean myInd = kw(attacker, forge.game.keyword.Keyword.INDESTRUCTIBLE);
        f[0] = 1f;
        f[1] = mp / 10f;
        f[2] = ml / 10f;
        int n = 0;
        int killMe = 0;
        int iKill = 0;
        int profitable = 0;
        for (forge.game.card.Card b : defender.getCardsIn(
                forge.game.zone.ZoneType.Battlefield)) {
            if (!b.isCreature() || b.isTapped()) {
                continue;
            }
            if (!forge.game.combat.CombatUtil.canBlock(attacker, b)) {
                continue;
            }
            n++;
            final int bp = b.getNetPower();
            final int bl = toughnessLeft(b);
            final boolean bDt = kw(b, forge.game.keyword.Keyword.DEATHTOUCH);
            final boolean bInd = kw(b, forge.game.keyword.Keyword.INDESTRUCTIBLE);
            final boolean theyKillMe = !myInd && (bp >= ml || (bDt && bp > 0));
            final boolean iKillThem = !bInd && (mp >= bl || (myDt && mp > 0));
            if (theyKillMe) {
                killMe++;
            }
            if (iKillThem) {
                iKill++;
            }
            if (theyKillMe && !iKillThem) {
                profitable++;
            }
        }
        f[16] = n / 10f;
        f[17] = killMe / 10f;
        f[18] = iKill / 10f;
        f[19] = profitable / 10f;
        f[20] = n == 0 ? 1f : 0f;
        return f;
    }

    /**
     * The pairing block for a TARGETED SPELL. Slots 14-15 carry the effect's magnitude and whether
     * it is lethal to this target -- the two numbers "deal 3 damage to target creature" turns on,
     * neither of which existed anywhere in the encoding.
     */
    /** A fight option's pairing context while its features are built (FightSearch): its victim link and fighter. */
    static final ThreadLocal<FightSearch.Ctx> FIGHT = new ThreadLocal<>();

    static float[] spellPairing(SpellAbility sa, forge.game.card.Card target) {
        final float[] f = new float[INTERACT_WIDTH];
        if (sa == null || target == null) {
            return f;
        }
        // a fight option's target is its victim: paired on the fight or bite link, with the fighter the search chose
        final FightSearch.Ctx fight = FIGHT.get();
        if (fight != null && fight.victim() == target) {
            sa = fight.victimLink();
        }
        final int tl = toughnessLeft(target);
        final boolean ind = kw(target, forge.game.keyword.Keyword.INDESTRUCTIBLE);
        f[0] = 1f;
        f[3] = target.getNetPower() / 10f;
        f[4] = tl / 10f;
        f[9] = kw(target, forge.game.keyword.Keyword.DEATHTOUCH) ? 1f : 0f;
        f[12] = ind ? 1f : 0f;
        int dmg = 0;
        boolean destroys = false;
        boolean shrinksToDeath = false;
        boolean deathtouch = false;
        forge.game.card.Card dmgSource = sa.getHostCard();
        try {
            final forge.game.ability.ApiType api = sa.getApi();
            if (api == forge.game.ability.ApiType.DealDamage) {
                // A calculated amount (Corrupt: one per Swamp) at its live value; an X paid on casting stays 0; a host
                // that sacrifices itself, its own power (CombatTricks.selfSacrificePower: Forge's amount is 0 before it)
                final Integer selfSac = CombatTricks.selfSacrificePower(sa);
                dmg = selfSac != null ? selfSac : Math.max(0, liveAmount(sa.getHostCard(), sa.getParam("NumDmg"), sa));
            } else if (api == forge.game.ability.ApiType.Destroy
                    || api == forge.game.ability.ApiType.DestroyAll) {
                destroys = true;
            } else if (api == forge.game.ability.ApiType.Attach) {
                // A -N/-N aura kills what it enchants when N covers the toughness left, indestructible or not:
                // zero toughness is a state-based death, not destruction.
                final int[] pt = attachDelta(sa);
                shrinksToDeath = pt[1] < 0 && tl + pt[1] <= 0;
            } else if (api == forge.game.ability.ApiType.Pump) {
                // A -N/-N pump (Tragic Slip at its live morbid value, Bile Blight) kills on the same terms as an aura:
                // without this the net saw only the raw pump size and the toughness left, and had to learn the
                // comparison itself, so a shrink that kills and one that does nothing looked nearly alike.
                final int[] pt = pumpDelta(sa);
                shrinksToDeath = pt[1] < 0 && tl + pt[1] <= 0;
            }
            if (fight != null && fight.victim() == target) {
                // the search's fighter, with the spell's buff, deals the damage of a fight or a bite
                dmg = Math.max(0, fight.fighter().getNetPower() + fight.buffP());
                deathtouch = fight.deathtouch() || kw(fight.fighter(), forge.game.keyword.Keyword.DEATHTOUCH);
                dmgSource = fight.fighter();
            } else if (api == forge.game.ability.ApiType.Fight) {
                // A fight is damage equal to the fighter's power (Domri Rade, Pit Fight: the fighter is the parent's
                // target, chosen before this one). An unresolved fighter leaves the pair at zero, never a guess.
                for (final forge.game.card.Card fighter : forge.game.ability.AbilityUtils.getDefinedCards(
                        sa.getHostCard(), sa.getParam("Defined"), sa)) {
                    if (fighter == target) {
                        continue;
                    }
                    dmg = Math.max(0, fighter.getNetPower());
                    deathtouch = kw(fighter, forge.game.keyword.Keyword.DEATHTOUCH);
                    dmgSource = fighter;
                    break;
                }
            }
            if (api == forge.game.ability.ApiType.DealDamage && !(fight != null && fight.victim() == target)) {
                deathtouch = kw(sa.getHostCard(), forge.game.keyword.Keyword.DEATHTOUCH);
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CandidateFeatures.spellPairing", ignored);
            // an ability that cannot report its api contributes nothing rather than a wrong number
        }
        f[14] = dmg / 10f;
        // *** "KILLS THIS" READS THE BOARD AS IT STANDS, FROM WHAT IS MAINTAINED. *** Damage that a prevention effect
        // already in play would stop: only when one exists at all (a DamageDone replacement in the game: the maintained
        // per-mode carrier counts, EnumScope.repTypeAbsentNow) or the target has protection is Forge's prediction asked,
        // so a board with neither costs nothing. A regeneration shield already up saves it from destruction and lethal
        // damage unless the spell says it can't be regenerated. What its controller COULD still do -- regenerate,
        // grant indestructible, pump -- is the target's own save columns (Saves), never searched again here. Any
        // damage from a deathtouch source that lands is lethal to a creature that is not indestructible; a shrink to zero
        // toughness is a state-based death that neither indestructible nor regeneration stops.
        int dealt = dmg;
        boolean regen = false;
        try {
            if (dmg > 0 && dmgSource != null && (kw(target, forge.game.keyword.Keyword.PROTECTION)
                    || !EnumScope.repTypeAbsentNow(target.getGame(), forge.game.replacement.ReplacementType.DamageDone))) {
                dealt = Math.max(0, forge.ai.ComputerUtilCombat.predictDamageTo(target, dmg, dmgSource, false));
            }
            regen = (destroys || dmg > 0) && target.getShieldCount() > 0 && !cantRegenerate(sa);
        } catch (RuntimeException e) {
            Failures.fail("CandidateFeatures.spellPairing.survives", e);
        }
        f[15] = (shrinksToDeath || (!ind && !regen && ((dealt > 0 && (dealt >= tl || deathtouch)) || destroys))) ? 1f : 0f;
        return f;
    }

    /** Does any link of {@code sa} say what it destroys or damages can't be regenerated (NoRegen: Incinerate, Wrath)? */
    static boolean cantRegenerate(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.hasParam("NoRegen")) {
                return true;
            }
        }
        return false;
    }

    /**
     * A planeswalker ability's loyalty change: {@code +N} from a loyalty CostPutCounter, {@code -N} from a loyalty
     * CostRemoveCounter (a -X counts as -1: a minus of a size decided later), 0 for a "0:" ability.
     *
     * <p>*** READ THE COUNTER TYPE, NOT THE COST'S TEXT. *** This matched "LOYALTY" in the cost part's toString, which
     * Forge prints as "+2" / "-X" with no counter name, so every walker ability encoded cost 0, never plus, minus or
     * ultimate: the policy and the judge told a +2 from an ultimate only by what the ability does.
     */
    private static int loyaltyDelta(SpellAbility sa) {
        final Cost cost = sa.getPayCosts();
        if (cost == null) {
            return 0;
        }
        for (final CostPart part : cost.getCostParts()) {
            final forge.game.card.CounterType type = part instanceof forge.game.cost.CostPutCounter put ? put.getCounter()
                    : part instanceof forge.game.cost.CostRemoveCounter rem ? rem.counter : null;
            if (type == null || !String.valueOf(type).toUpperCase(Locale.ROOT).contains("LOYALTY")) {
                continue;
            }
            final Integer n = part.convertAmount();
            final int size = n == null ? 1 : Math.abs(n);
            return part instanceof forge.game.cost.CostRemoveCounter ? -size : size;
        }
        return 0;
    }

    /**
     * {@code {power, toughness, variableFlag}} for a Pump, from its NumAtt/NumDef script params, a variable amount
     * evaluated on the CURRENT board ({@link #liveAmount}). The flag still marks it variable, so "+3 because I have
     * three Forests" and a printed +3 stay distinguishable.
     */
    private static int[] pumpDelta(SpellAbility sa) {
        final String att = sa.getParam("NumAtt");
        final String def = sa.getParam("NumDef");
        final int[] out = new int[3];
        if ((att != null && !isPlainInt(att)) || (def != null && !isPlainInt(def))) {
            out[2] = 1;
        }
        out[0] = liveAmount(sa.getHostCard(), att, sa);
        out[1] = liveAmount(sa.getHostCard(), def, sa);
        return out;
    }

    /**
     * *** A VARIABLE AMOUNT AT ITS VALUE NOW. *** Quag Sickness is -1/-1 per Swamp its controller has, Corrupt deals
     * damage equal to that count: the card says only "variable", so the decision has to read the board to know
     * whether the effect kills its target. Forge's own calculator evaluates the script's SVar on the live game, the
     * same one the effect will use when it resolves. An X PAID on casting reads at the most X the option can pay while
     * that option's features are computed ({@link #withOptionX}: Heat Ray's option says "4 damage, kills this" as
     * Lightning Bolt's says 3); anywhere else it is 0 (the caller's variable flag says so), never whatever X the ability
     * last held.
     */
    static int liveAmount(forge.game.card.Card host, String amount, forge.game.CardTraitBase trait) {
        if (amount == null || amount.isBlank()) {
            return 0;
        }
        if (isPlainInt(amount)) {
            return parseSigned(amount);
        }
        if (host == null) {
            return 0;
        }
        try {
            final String ref = amount.trim().replaceFirst("^[+-]", "");
            final String def = host.hasSVar(ref) ? host.getSVar(ref) : "";
            if (def.contains("xPaid") && !X_IN_FORCE.get()) {
                return 0;
            }
            return forge.game.ability.AbilityUtils.calculateAmount(host, amount.trim(), trait);
        } catch (RuntimeException e) {
            Failures.fail("CandidateFeatures.liveAmount", e);
            return 0;                      // an amount this game state cannot evaluate: unknown, not an error
        }
    }

    /**
     * {@code {power, toughness, variableFlag}} an AURA or EQUIPMENT grants the creature it attaches to, from the
     * host's continuous statics on its enchanted/equipped creature, each amount at its live value. Weakness is
     * -2/-1, Quag Sickness -N/-N with N Swamps, Armored Ascension +N/+N with N Plains.
     */
    static int[] attachDelta(SpellAbility sa) {
        final int[] out = new int[3];
        final forge.game.card.Card host = sa == null ? null : sa.getHostCard();
        if (host == null) {
            return out;
        }
        try {
            for (forge.game.staticability.StaticAbility st : host.getStaticAbilities()) {
                final String aff = st.getParam("Affected");
                if (!"Continuous".equals(st.getParam("Mode")) || aff == null
                        || !(aff.contains("EnchantedBy") || aff.contains("EquippedBy"))) {
                    continue;
                }
                final String ap = st.getParam("AddPower");
                final String at = st.getParam("AddToughness");
                if ((ap != null && !isPlainInt(ap)) || (at != null && !isPlainInt(at))) {
                    out[2] = 1;
                }
                out[0] += liveAmount(host, ap, st);
                out[1] += liveAmount(host, at, st);
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CandidateFeatures.attachDelta", ignored);
            // a host whose statics cannot be read contributes nothing rather than a wrong number
        }
        return out;
    }

    private static boolean isPlainInt(String s) {
        final String t = s.trim();
        return !t.isEmpty() && t.replaceFirst("^[+-]", "").chars().allMatch(Character::isDigit);
    }

    private static int parseSigned(String s) {
        if (s == null) {
            return 0;
        }
        String t = s.trim();
        if (t.startsWith("+")) {
            t = t.substring(1);
        }
        try {
            return Integer.parseInt(t);
        } catch (NumberFormatException e) {
            Failures.fail("CandidateFeatures.parseSigned", e);
            return 0;
        }
    }

    private static int firstInt(String s) {
        int i = 0;
        while (i < s.length() && !Character.isDigit(s.charAt(i))) {
            i++;
        }
        int j = i;
        while (j < s.length() && Character.isDigit(s.charAt(j))) {
            j++;
        }
        if (i == j) {
            return 0;
        }
        try {
            return Integer.parseInt(s.substring(i, j));
        } catch (NumberFormatException e) {
            Failures.fail("CandidateFeatures.firstInt", e);
            return 0;
        }
    }

    /** Set while an option's features are read with its X applied ({@link #withOptionX}). */
    private static final ThreadLocal<Boolean> X_IN_FORCE = ThreadLocal.withInitial(() -> Boolean.FALSE);

    /**
     * {@code body} with {@code sa}'s X set to the most its option can pay ({@code x}: XDecision.xBound; null: none) and
     * put back after: an X spell's damage, kill and lethal features read what it can do, as a fixed amount's do. The
     * kill flag is exact at the bound: the X the cast plays (XExpand: exactly lethal on the target, or the most) kills
     * exactly when the most does.
     */
    static <T> T withOptionX(SpellAbility sa, Integer x, java.util.function.Supplier<T> body) {
        if (x == null || sa == null) {
            return body.get();
        }
        final SpellAbility root = sa.getRootAbility();
        final Integer was = root.getXManaCostPaid();
        final Boolean inForce = X_IN_FORCE.get();
        root.setXManaCostPaid(x);
        X_IN_FORCE.set(Boolean.TRUE);
        try {
            return body.get();
        } finally {
            root.setXManaCostPaid(was);
            X_IN_FORCE.set(inForce);
        }
    }

    /** The option's feature vector, its amounts read at its X ({@link #withOptionX}). */
    static float[] vector(SpellAbility sa, ExternalDecisionOption opt) {
        return withOptionX(sa, opt == null ? null : opt.x, () -> vector0(sa, opt));
    }

    private static float[] vector0(SpellAbility sa, ExternalDecisionOption opt) {
        float[] f = new float[DIM];
        if (opt != null && opt.handFeat != null) {
            System.arraycopy(opt.handFeat, 0, f, HAND_OFF,
                    Math.min(HAND_WIDTH, opt.handFeat.length));
        }
        if (opt != null && opt.interactFeat != null) {
            System.arraycopy(opt.interactFeat, 0, f, INTERACT_OFF,
                    Math.min(INTERACT_WIDTH, opt.interactFeat.length));
        }
        if (opt != null) {
            f[0] = opt.isPass ? 1f : 0f;
            f[30] = (opt.planSignature != null && !opt.planSignature.isEmpty()) ? 1f : 0f;
            if (opt.planResidual != null) {
                for (int i = 0; i < 6 && i < opt.planResidual.length; i++) {
                    f[31 + i] = opt.planResidual[i] / 10f;
                }
            }
            f[37] = opt.planSideEffects / 5f;
            String ot = opt.optionType == null ? "" : opt.optionType;
            Integer oi = OPTION_IDX.get(ot);
            if (oi == null) {
                oi = 0;                          // the explicit unknown slot
                unknownOptionTypes++;
                if (UNKNOWN_OPTION_NAMES.size() < 64) {
                    UNKNOWN_OPTION_NAMES.add(ot);
                }
            }
            f[OPTION_OFF + oi] = 1f;
            OPTION_SEEN[oi] = true;
            if (oi == 0 && OPTION2_IDX.containsKey(ot)) {
                unknownOptionTypes--;            // named in the second vocabulary: not unknown, only unlisted in the first
            }
            if ("land".equals(ot)) {
                f[5] = 1f;
            }
            if (opt.landFeat != null) {
                System.arraycopy(opt.landFeat, 0, f, EXTRA_OFF + LAND_AT, Math.min(LAND_NAMES.length, opt.landFeat.length));
            }
            if (opt.altFeat != null) {
                System.arraycopy(opt.altFeat, 0, f, EXTRA_OFF + ALT_AT, Math.min(3, opt.altFeat.length));
            }
            // read at scoring time, after the state (and with it the opponent estimate) is encoded
            f[EXTRA_OFF + ALT_AT + 3] = AltAnswers.breadth(sa);
            if (opt.threatFeat != null) {
                System.arraycopy(opt.threatFeat, 0, f, EXTRA_OFF + THREAT_AT,
                        Math.min(THREAT_NAMES.length, opt.threatFeat.length));
            }
            if (opt.protectFeat != null) {
                System.arraycopy(opt.protectFeat, 0, f, EXTRA_OFF + PROTECT_AT, Math.min(2, opt.protectFeat.length));
            }
            if (opt.unlessFeat != null) {
                System.arraycopy(opt.unlessFeat, 0, f, EXTRA_OFF + UNLESS_AT,
                        Math.min(UNLESS_NAMES.length, opt.unlessFeat.length));
            }
            if (opt.protectChoice && opt.contextAbility != null) {
                // read at scoring time, like answer_breadth: the share reads the decision's opponent estimate
                final float[] pc = Protect.forColour(opt.contextAbility.getActivatingPlayer(), opt.contextAbility,
                        opt.colorMask & 0xFF);
                if (pc != null) {
                    f[EXTRA_OFF + PROTECT_AT + 2] = pc[0];
                    f[EXTRA_OFF + PROTECT_AT + 3] = pc[1];
                }
            }
            // the card this option aims at: the bundled target of a cast, or the entity of a target choice
            final SpellAbility act = sa != null ? sa : opt.contextAbility;
            if (act != null && act.getHostCard() != null && !opt.isPass) {
                final int tid = sa != null ? (opt.secondaryIsPlayerEntity ? -1 : opt.secondaryEntityId)
                        : (opt.isPlayerEntity ? -1 : opt.entityId);
                if (tid >= 0) {
                    final Card tc = act.getHostCard().getGame().findById(tid);
                    if (tc != null && Saves.dodges(act, tc)) {
                        f[EXTRA_OFF + DODGE_AT] = 1f;
                    }
                }
            }
            if (sa != null && !opt.isPass) {
                final int[] e = EtbTargets.of(sa, sa.getActivatingPlayer() != null ? sa.getActivatingPlayer()
                        : sa.getHostCard() == null ? null : sa.getHostCard().getController());
                if (e != null) {
                    f[EXTRA_OFF + ETB_AT] = 1f;
                    f[EXTRA_OFF + ETB_AT + 1] = Math.min(1f, e[EtbTargets.THEIRS] / 5f);
                    f[EXTRA_OFF + ETB_AT + 2] = Math.min(1f, e[EtbTargets.OURS] / 5f);
                    f[EXTRA_OFF + ETB_AT + 3] = EtbTargets.idle(e) ? 1f : 0f;
                }
            }
        }
        try {
            fillExtra(f, sa, opt);
        } catch (RuntimeException ignored) {
            Failures.fail("CandidateFeatures.vector.extra", ignored);
            // the EFFECT block is best-effort per slot; a failure here must not cost the columns below
        }
        if (sa == null) {
            return f;
        }
        try {
            f[1] = sa.isSpell() ? 1f : 0f;
            f[2] = sa.isAbility() ? 1f : 0f;
            f[3] = sa.isTrigger() ? 1f : 0f;
            f[4] = sa.isManaAbility() ? 1f : 0f;

            Cost cost = sa.getPayCosts();
            if (cost != null) {
                CostPartMana mp = cost.getCostMana();
                if (mp != null && mp.getMana() != null) {
                    decomposeCost(mp.getMana(), f);
                }
                for (CostPart part : cost.getCostParts()) {
                    if (part instanceof CostTap) {
                        f[25] = 1f;
                    } else if (part instanceof CostUntap) {
                        f[26] = 1f;
                    } else if (part instanceof CostSacrifice) {
                        f[27] = 1f;
                    }
                }
            }

            // --- ABILITY MAGNITUDE (see ABIL_OFF): the numbers the api_* bit does not carry. ---
            if (sa.isPwAbility()) {
                final int loy = loyaltyDelta(sa);
                f[ABIL_OFF] = 1f;
                f[ABIL_OFF + 1] = loy / 10f;
                f[ABIL_OFF + 2] = loy > 0 ? 1f : 0f;
                f[ABIL_OFF + 3] = loy < 0 ? 1f : 0f;
                // An ultimate is a different KIND of decision from a plus, not just a bigger cost.
                f[ABIL_OFF + 4] = loy <= -6 ? 1f : 0f;
            }
            final ApiType papi = sa.getApi();
            if (papi == ApiType.Pump || papi == ApiType.PumpAll) {
                // Signed and separate, because +1/-1 and -1/+1 must not share a representation.
                final int[] pt = pumpDelta(sa);
                f[ABIL_OFF + 5] = pt[0] / 10f;
                f[ABIL_OFF + 6] = pt[1] / 10f;
                f[ABIL_OFF + 7] = pt[2];
            } else if (papi == ApiType.Attach) {
                // An aura or equipment is a standing pump on whatever it attaches to: the same signed slots, so a
                // curse (Weakness, Quag Sickness) reads as the opposite of a buff (Unholy Strength) on any target.
                final int[] pt = attachDelta(sa);
                f[ABIL_OFF + 5] = pt[0] / 10f;
                f[ABIL_OFF + 6] = pt[1] / 10f;
                f[ABIL_OFF + 7] = pt[2];
            }

            f[28] = sa.usesTargeting() ? 1f : 0f;
            // *** THE TARGET IS ON THE OPTION, NOT YET ON THE SpellAbility. ***
            // The harness enumerates one candidate per (ability, target) pair and carries the
            // choice in opt.secondaryEntityId; sa.getTargets() is not populated at option-build
            // time, so this fired on a small fraction of the rows uses_targeting marks -- a feature
            // that missed most of the rows it describes. Count the option's own target, falling back to
            // the ability's if one is somehow already attached.
            final int attached = sa.getTargets() == null ? 0 : sa.getTargets().size();
            final int chosen = (opt != null && opt.secondaryEntityId >= 0) ? 1 : 0;
            f[29] = Math.max(attached, chosen) / 5f;

            Card host = sa.getHostCard();
            if (host != null && host.getZone() != null && host.getZone().getZoneType() != null) {
                Integer zi = ZONE_IDX.get(host.getZone().getZoneType().name());
                if (zi != null) {
                    f[ZONE_OFF + zi] = 1f;
                    ZONE_SEEN[zi] = true;
                }
            }

            ApiType api = sa.getApi();
            if (api != null) {
                Integer ai = API_IDX.get(api.name());
                if (ai != null) {
                    f[API_OFF + ai] = 1f;
                    API_SEEN[ai] = true;
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CandidateFeatures.vector", ignored);
            // A partially-constructed ability can throw on any of these. A feature left at zero is
            // survivable; killing a game in progress to encode it is not.
        }
        return f;
    }


    /**
     * Fill the mana-cost slots from a {@link ManaCost}, decomposing every shard family.
     *
     * <p>Separate from {@link #vector} so it can be exercised directly on hand-written costs -- see
     * {@link #main}. This block has no Python twin and therefore no parity check, so a probe that
     * prints {@code {W/U}} landing in opt_W and opt_U rather than nowhere is the only evidence the
     * decomposition works at all. The first version of this code counted
     * {@code getShardCount(WHITE)} and silently recorded a hybrid cost as having NO colour
     * requirement whatsoever.
     */
    static void decomposeCost(ManaCost mc, float[] f) {
        f[6] = mc.getCMC() / 10f;
        f[24] = mc.getGenericCost() / 10f;

                    f[6] = mc.getCMC() / 10f;
                    f[24] = mc.getGenericCost() / 10f;
                    // Decompose SHARD BY SHARD. getShardCount(WHITE) counts only literal {W}, so a
                    // cost built of hybrids would read as empty; iterating asks each shard which
                    // colours can actually pay it.
                    for (ManaCostShard sh : mc) {
                        // ONLY the literal GENERIC shard is skipped -- it is already counted by
                        // getGenericCost(). isGeneric() is TRUE for two-brid ({2/W}), snow and X as
                        // well, because generic mana can pay them, so skipping on that predicate
                        // dropped those families entirely: {2/W} set no colour at all and {S} set
                        // no snow flag. Caught by the cost probe below, not by any type error.
                        if (sh == null) {
                            continue;
                        }
                        String nm = sh.name();
                        if ("GENERIC".equals(nm)) {
                            continue;
                        }
                        if (XSHARDS.contains(nm)) {
                            f[23] += 0.2f;
                            continue;
                        }
                        boolean phy = sh.isPhyrexian();
                        boolean twobrid = TWOBRID.contains(nm);
                        boolean chyb = COLORLESS_HYBRID.contains(nm);
                        int nColors = Integer.bitCount(sh.getColorMask() & 0x1F);
                        boolean multi = nColors >= 2;
                        if (!phy && !twobrid && !chyb && !multi && !MONO.contains(nm)
                                && !sh.isSnow()) {
                            unclassifiedShards++;
                        }
                        // Forced only when this colour is the ONLY way to pay the shard.
                        boolean flexible = phy || twobrid || chyb || multi;
                        int base = flexible ? 13 : 7;
                        if (sh.isWhite()) {
                            f[base] += 0.2f;
                        }
                        if (sh.isBlue()) {
                            f[base + 1] += 0.2f;
                        }
                        if (sh.isBlack()) {
                            f[base + 2] += 0.2f;
                        }
                        if (sh.isRed()) {
                            f[base + 3] += 0.2f;
                        }
                        if (sh.isGreen()) {
                            f[base + 4] += 0.2f;
                        }
                        if (sh.isColorless()) {
                            f[base + 5] += 0.2f;
                        }
                        // n_hybrid counts shards payable with more than one mana SYMBOL, which
                        // includes colourless-hybrid ({C/W}) as well as two-colour ({W/U}).
                        // Two-brid and phyrexian have their own counters because their alternative
                        // payment is not mana at all -- generic, and life.
                        if (multi || chyb) {
                            f[19] += 0.2f;
                        }
                        if (twobrid) {
                            f[20] += 0.2f;
                        }
                        if (phy) {
                            f[21] += 0.2f;
                        }
                        if (sh.isSnow()) {
                            f[22] += 0.2f;
                        }
                    }
    }

    /**
     * One line saying how much of this block was ever exercised.
     *
     * <p>*** THIS IS NOT DIAGNOSTIC COLOUR, IT IS THE ONLY EVIDENCE THIS BLOCK HAS. ***
     * With no Python twin there is no parity check here, so "did the corpus ever contain a
     * DealDamage?" is the substitute. 202 ApiTypes against a two-deck limited format will be mostly
     * unseen and that is expected -- what matters is noticing when the answer is ZERO, which would
     * mean the block is structurally present and carrying no information at all.
     */
    static String coverage() {
        return String.format(
                "candidate features: dim %d; seen %d/%d api types, %d/%d zones, %d/%d option types"
                + "%s", DIM, count(API_SEEN), API_SEEN.length, count(ZONE_SEEN), ZONE_SEEN.length,
                count(OPTION_SEEN), OPTION_SEEN.length,
                (unclassifiedShards > 0 ? "; " + unclassifiedShards + " UNCLASSIFIED mana shards "
                        + "-- a shard family this code does not know, recorded as forced when it "
                        + "may be flexible; add it to TWOBRID/COLORLESS_HYBRID/MONO" : "")
                + (unknownOptionTypes > 0
                        ? "; " + unknownOptionTypes + " options had an UNKNOWN option_type "
                          + UNKNOWN_OPTION_NAMES + " -- add them to OPTION_TYPES (append only) or "
                          + "they all share one slot"
                        : ""));
    }

    private static int count(boolean[] b) {
        int n = 0;
        for (boolean v : b) {
            if (v) {
                n++;
            }
        }
        return n;
    }

    /** Every slot name, in order, for the corpus contract and the layout hash. */
    static String[] names() {
        String[] out = new String[DIM];
        String[] flags = {
            "is_pass", "is_spell", "is_activated_ability", "is_trigger", "is_mana_ability",
            "is_land_drop", "mana_value",
            "req_W", "req_U", "req_B", "req_R", "req_G", "req_C",
            "opt_W", "opt_U", "opt_B", "opt_R", "opt_G", "opt_C",
            "n_hybrid", "n_twobrid", "n_phyrexian", "n_snow", "n_x",
            "generic_mana", "cost_has_tap", "cost_has_untap", "cost_has_sacrifice",
            "uses_targeting", "n_targets", "has_plan", "plan_residual_W", "plan_residual_U",
            "plan_residual_B", "plan_residual_R", "plan_residual_G", "plan_residual_C",
            "plan_side_effects",
        };
        if (flags.length != FLAG_WIDTH) {
            throw new IllegalStateException("flag names (" + flags.length + ") do not match "
                    + "FLAG_WIDTH (" + FLAG_WIDTH + ")");
        }
        System.arraycopy(flags, 0, out, 0, FLAG_WIDTH);
        for (int i = 0; i < ZONES.length; i++) {
            out[ZONE_OFF + i] = "zone_" + ZONES[i].toLowerCase(Locale.ROOT);
        }
        for (int i = 0; i < APIS.length; i++) {
            out[API_OFF + i] = "api_" + APIS[i].toLowerCase(Locale.ROOT);
        }
        for (int i = 0; i < OPTION_TYPES.length; i++) {
            out[OPTION_OFF + i] = "opt_" + (OPTION_TYPES[i].isEmpty() ? "blank" : OPTION_TYPES[i]);
        }
        if (HAND_NAMES.length != HAND_WIDTH) {
            throw new IllegalStateException("hand names (" + HAND_NAMES.length + ") do not match "
                    + "HAND_WIDTH (" + HAND_WIDTH + ")");
        }
        System.arraycopy(HAND_NAMES, 0, out, HAND_OFF, HAND_WIDTH);
        if (INTERACT_NAMES.length != INTERACT_WIDTH) {
            throw new IllegalStateException("interact names (" + INTERACT_NAMES.length + ") do not "
                    + "match INTERACT_WIDTH (" + INTERACT_WIDTH + ")");
        }
        System.arraycopy(INTERACT_NAMES, 0, out, INTERACT_OFF, INTERACT_WIDTH);
        if (ABIL_NAMES.length != ABIL_WIDTH) {
            throw new IllegalStateException("ability names (" + ABIL_NAMES.length + ") do not "
                    + "match ABIL_WIDTH (" + ABIL_WIDTH + ")");
        }
        System.arraycopy(ABIL_NAMES, 0, out, ABIL_OFF, ABIL_WIDTH);
        for (int i = 0; i < OPTION_TYPES_2.length; i++) {
            out[EXTRA_OFF + OPT2_AT + i] = "opt2_" + OPTION_TYPES_2[i];
        }
        System.arraycopy(EXTRA_HEAD, 0, out, EXTRA_OFF + HEAD_AT, EXTRA_HEAD.length);
        for (int i = 0; i < CHAIN_APIS.length; i++) {
            out[EXTRA_OFF + CHAIN_AT + i] = "chain_" + CHAIN_APIS[i].toLowerCase(Locale.ROOT);
        }
        for (int i = 0; i < GRANTS.length; i++) {
            out[EXTRA_OFF + GRANT_AT + i] = GRANTS[i][0];
        }
        System.arraycopy(LAND_NAMES, 0, out, EXTRA_OFF + LAND_AT, LAND_NAMES.length);
        System.arraycopy(HOLD_NAMES, 0, out, EXTRA_OFF + HOLD_AT, HOLD_NAMES.length);
        System.arraycopy(ALT_NAMES, 0, out, EXTRA_OFF + ALT_AT, ALT_NAMES.length);
        System.arraycopy(THREAT_NAMES, 0, out, EXTRA_OFF + THREAT_AT, THREAT_NAMES.length);
        System.arraycopy(PROTECT_NAMES, 0, out, EXTRA_OFF + PROTECT_AT, PROTECT_NAMES.length);
        System.arraycopy(DODGE_NAMES, 0, out, EXTRA_OFF + DODGE_AT, DODGE_NAMES.length);
        System.arraycopy(ETB_NAMES, 0, out, EXTRA_OFF + ETB_AT, ETB_NAMES.length);
        System.arraycopy(UNLESS_NAMES, 0, out, EXTRA_OFF + UNLESS_AT, UNLESS_NAMES.length);
        System.arraycopy(OPTPAID_NAMES, 0, out, EXTRA_OFF + OPTPAID_AT, OPTPAID_NAMES.length);
        out[EXTRA_OFF + ETBX_AT] = "etbx_chain_len";
        for (int i = 0; i < ETBX_AMT.length; i++) {
            out[EXTRA_OFF + ETBX_AT + 1 + i] = "etbx_" + ETBX_AMT[i];
        }
        out[EXTRA_OFF + ETBX_AT + 1 + ETBX_AMT.length] = "etbx_damage_or_loss_to_player";
        out[EXTRA_OFF + ETBX_AT + 2 + ETBX_AMT.length] = "etbx_removes_target";
        for (int i = 0; i < CHAIN_APIS.length; i++) {
            out[EXTRA_OFF + ETBX_CHAIN + i] = "etbx_chain_" + CHAIN_APIS[i].toLowerCase(Locale.ROOT);
        }
        for (int i = 0; i < GRANTS.length; i++) {
            out[EXTRA_OFF + ETBX_GRANT + i] = "etbx_" + GRANTS[i][0];
        }
        return out;
    }

    /**
     * Summarise a hand for a mulligan decision.
     *
     * <p>Scaled to roughly unit range so an untrained net does not saturate: sizes over 7, mana
     * value over 5. The colour channels count PRODUCERS (lands and mana creatures) rather than
     * pips, because what a keep decision turns on is whether the hand can cast what it holds.
     */
    static float[] handSummary(java.util.List<forge.game.card.Card> hand, int tuckCount,
                               boolean onPlay) {
        final float[] h = new float[HAND_WIDTH];
        if (hand == null || hand.isEmpty()) {
            h[10] = tuckCount / 7f;
            h[11] = onPlay ? 1f : 0f;
            return h;
        }
        int lands = 0;
        int castableT1 = 0;
        float cmcSum = 0f;
        for (final forge.game.card.Card c : hand) {
            if (c == null) {
                continue;
            }
            if (c.isLand()) {
                lands++;
            }
            final int cmc = c.getCMC();
            cmcSum += cmc;
            if (cmc <= 1) {
                castableT1++;
            }
            final forge.card.ColorSet cs = c.getColor();
            if (cs != null) {
                if (cs.hasWhite()) { h[3] += 1f; }
                if (cs.hasBlue()) { h[4] += 1f; }
                if (cs.hasBlack()) { h[5] += 1f; }
                if (cs.hasRed()) { h[6] += 1f; }
                if (cs.hasGreen()) { h[7] += 1f; }
                if (cs.isColorless()) { h[8] += 1f; }
            }
        }
        final float n = hand.size();
        h[0] = n / 7f;
        h[1] = lands / n;
        h[2] = (cmcSum / n) / 5f;
        for (int i = 3; i <= 8; i++) {
            h[i] /= n;
        }
        h[9] = castableT1 / n;
        h[10] = tuckCount / 7f;
        h[11] = onPlay ? 1f : 0f;
        return h;
    }

    public static void main(String[] args) throws java.io.IOException {
        if (args.length > 0 && "costs".equals(args[0])) {
            // FORGE'S OWN FORMAT: space-separated shards, no braces. Brace syntax silently
            // MIS-PARSES rather than failing -- "{W}{U}" came back as a single WU hybrid, because
            // the parser read the "}{"-separated letters as one two-colour shard. A probe whose
            // inputs are wrong is worse than no probe: it reported the decomposition broken when
            // the decomposition was fine.
            String[] probes = {
                "W", "W U", "2 W W", "W/U", "2/W", "W/P", "W/U/P",
                "C", "C/W", "X R", "S", "W U B R G", "0", "3",
            };
            String[] nm = names();
            for (String probe : probes) {
                float[] f = new float[DIM];
                decomposeCost(new ManaCost(probe), f);
                StringBuilder sb = new StringBuilder();
                for (int i = 0; i < FLAG_WIDTH; i++) {
                    if (f[i] != 0f) {
                        sb.append(sb.length() > 0 ? ", " : "").append(nm[i]).append('=')
                          .append(String.format("%.2f", f[i]));
                    }
                }
                System.out.printf("%-16s %s%n", probe, sb.length() == 0 ? "(nothing set)" : sb);
            }
            System.out.println();
            System.out.println(coverage());
            return;
        }
        String[] n = names();
        if (args.length >= 2 && "write".equals(args[0])) {
            // *** THIS SPEC FLOWS JAVA -> PYTHON, unlike every other block. ***
            // The encoder layout is generated FROM Python and Java checks itself against it.
            // This one cannot be: its vocabulary is Forge's own ApiType enum, which Python has
            // no way to enumerate. So Java writes it and Python reads it -- which is also the
            // direction everything moves once Python's encoder retires (docs/sibling_review G1).
            StringBuilder sb = new StringBuilder();
            sb.append("# cand_feat_dim ").append(DIM).append('\n');
            sb.append("# flags ").append(FLAG_WIDTH).append("  zones ").append(ZONES.length)
              .append("  apis ").append(APIS.length).append("  option_types ")
              .append(OPTION_TYPES.length).append('\n');
            for (int i = 0; i < n.length; i++) {
                sb.append(i).append('\t').append(n[i]).append('\n');
            }
            java.nio.file.Path out = java.nio.file.Paths.get(args[1]);
            java.nio.file.Path dir = out.toAbsolutePath().getParent();
            if (dir != null) {
                java.nio.file.Files.createDirectories(dir);
            }
            java.nio.file.Files.write(out,
                    sb.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8));
            System.out.println("wrote " + out + "  cand_feat_dim " + DIM);
            return;
        }
        System.out.println("CAND_FEAT_DIM " + DIM + "  (flags " + FLAG_WIDTH + ", zones "
                + ZONES.length + ", apis " + APIS.length + ", option types "
                + OPTION_TYPES.length + ")");
        for (int i = 0; i < n.length; i++) {
            System.out.println(i + "\t" + n[i]);
        }
    }
}
