package forge.azbridge;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Properties;

/**
 * The corpus contract: versions, the layout hash, and the run conditions a hash cannot see.
 *
 * <p>Ported in shape from the sibling Root project's {@code RootDataFormat}, which solved this
 * first.
 *
 * <h2>TWO VERSIONS, DELIBERATELY SEPARATE</h2>
 * {@link #VERSION} protects the RECORD layout and is checked by the reader.
 * {@link #VERSION_AT_LAST_FEATURE_CHANGE} is what feeds the layout hash. Appending a training
 * TARGET -- a new column, like {@code mu} -- must not invalidate every checkpoint trained on the
 * same FEATURES, and the sibling TM project learned that the expensive way: a 60-iteration run
 * could not be resumed because a float had been appended to a record. One hash cannot express the
 * difference between "the features moved" and "there is a new label", and those have opposite
 * consequences for a checkpoint.
 *
 * <p>{@link #MIN_READABLE_VERSION} is the oldest RECORD layout this build can parse. A version
 * floor that lies is worse than none: a reader that accepts a record whose fields moved will parse
 * the next record's bytes as this one's and report nothing.
 *
 * <h2>THE LAYOUT HASH IS DERIVED HERE, NOT READ</h2>
 * FNV-1a over every feature NAME in every block plus the sizes that change what an index MEANS.
 * Java computes it from its own declarations rather than copying Python's number, so a Java-side
 * encoder change is caught even when nobody regenerated the spec. A hash you copy proves the two
 * sides agree only when someone remembered; a hash you compute proves it every time.
 *
 * <h2>*** THE RUN CONDITIONS ARE PART OF THE CORPUS. ***</h2>
 * A hash over feature names cannot see a {@code -D} flag that changes the GAME. This is not
 * hypothetical here: {@code -Daz.pinstatics} is recorded in this project's own notes as CORRUPTING
 * COMBAT LEGALITY, and a corpus generated under it is a different game with a byte-identical layout
 * and an identical hash. Nothing mechanical would stop it being merged with a clean one. Root
 * writes its game mode into every shard header for exactly this reason, citing this project.
 *
 * <p>So {@link #runConditions} records EVERY {@code az.*} system property, RESOLVED -- the value the
 * JVM actually holds, not the switch someone believed they set. Recording every one rather than a
 * curated "these change the game" list is deliberate: which flags matter is precisely the judgement
 * that gets made wrong, and {@code az-flags-parseboolean-never-fired} is the note about a flag whose
 * effect never fired because {@code parseBoolean("1")} is false. Print the resolved value.
 */
public final class CorpusFormat {

    public static final String MAGIC = "MTGAZ1";

    /**
     * VERSION 1 is the first Java-native corpus. Nothing earlier is readable: every prior corpus was
     * written by the Python bridge client against a different encoder layout, and is refused by the
     * layout hash rather than misparsed.
     */
    public static final int VERSION = 1;
    public static final int VERSION_AT_LAST_FEATURE_CHANGE = 1;
    public static final int MIN_READABLE_VERSION = 1;

    private CorpusFormat() {
    }

    /**
     * The encoder layout identity -- READ FROM THE SPEC, verified against Java's own declarations.
     *
     * <p>*** THERE IS EXACTLY ONE LAYOUT IDENTITY, AND JAVA DOES NOT MINT A SECOND. ***
     * This method used to compute its own FNV-1a over Java's feature names. That was a mistake, and
     * a self-inflicted one: `weights.bin` carries the hash Python stamped
     * (mtg_az/layout.py), so the two numbers described the same concept and disagreed --
     * ba417e836a4a5df6 against 958fbf53c39ec6d4 -- and the first end-to-end run refused to start.
     * The refusal was correct; the design was not. Two hashes for one property means every consumer
     * must know which one it holds, and a mismatch reads as drift when it is only arithmetic.
     *
     * <p>What Java derives instead is a CHECK, not an identity: {@link EncoderLayout#requireMatch}
     * compares every declared slot NAME and ORDER against the spec and refuses on the first
     * difference. That is strictly more informative than comparing digests -- it says WHICH slot
     * moved -- and it leaves one number in circulation.
     *
     * <p>The card matrix is deliberately NOT folded in here. It is a separate identity travelling
     * in its own field, exactly as {@code weights.bin} carries `layout_hash` and `matrix_sig`
     * apart; mixing them would make a re-embedded matrix look like a moved feature.
     */
    public static String layoutHash() {
        return EncoderLayout.requireMatch(java.nio.file.Paths.get(Pilot.layout()));
    }


    /**
     * Every {@code az.*} system property, resolved, sorted, as {@code name=value} lines.
     *
     * <p>Two corpora whose run conditions differ must not be merged, and this is the only record of
     * that. Note {@code az.pilot} appears here too: it is a path rather than a rule change, but the
     * matrix in it is already covered by {@code matrixSig} in the layout hash, and its pilot.json records every file
     * by digest.
     */
    /** The two decks a one-shot run takes as positional arguments, recorded as az.deck0 / az.deck1. */
    private static volatile String[] decks;

    static void recordDecks(String d0, String d1) {
        decks = new String[]{d0, d1};
    }

    public static List<String> runConditions() {
        List<String> out = new ArrayList<>();
        Properties props = System.getProperties();
        for (String key : props.stringPropertyNames()) {
            if (key.startsWith("az.")) {
                out.add(key + "=" + props.getProperty(key));
            }
        }
        // the job's settings and the pilot's, under the az.<name> spelling a recorded corpus has always used
        out.addAll(Job.entries());
        final String[] d = decks;
        if (d != null) {
            out.add(String.format("az.deck0=%s", d[0]));
            out.add(String.format("az.deck1=%s", d[1]));
        }
        for (String k : Pilot.SETTINGS.keySet()) {
            out.add(String.format("az.%s=%s", k, Pilot.setting(k)));
        }
        Collections.sort(out);
        return out;
    }

    /**
     * The contract as JSON: every length, every name, and the run conditions.
     *
     * <p>Written beside the corpus so the Python loader hardcodes no offsets -- it reads columns and
     * looks rows up in static tables, and never encodes a game state. That division is the whole
     * point of {@code java-encoder-verified-complete}: one encoder, not two behind a guard.
     */
    public static String formatJson() {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"magic\": \"").append(MAGIC).append("\",\n");
        sb.append("  \"version\": ").append(VERSION).append(",\n");
        sb.append("  \"version_at_last_feature_change\": ")
                .append(VERSION_AT_LAST_FEATURE_CHANGE).append(",\n");
        sb.append("  \"min_readable_version\": ").append(MIN_READABLE_VERSION).append(",\n");
        sb.append("  \"layout_hash\": \"").append(layoutHash()).append("\",\n");
        sb.append("  \"card_matrix\": \"").append(ZoneEncode.matrixSig()).append("\",\n");
        sb.append("  \"num_zones\": ").append(ZoneEncode.NUM_ZONES).append(",\n");
        sb.append("  \"max_cards\": ").append(ZoneEncode.MAX_CARDS).append(",\n");
        sb.append("  \"num_lib_zones\": ").append(ZoneEncode.NUM_LIB_ZONES).append(",\n");
        sb.append("  \"max_lib_cards\": ").append(ZoneEncode.MAX_LIB_CARDS).append(",\n");
        sb.append("  \"max_card_edges\": ").append(ZoneEncode.MAX_CARD_EDGES).append(",\n");
        sb.append("  \"card_edge_cols\": ").append(ZoneEncode.CARD_EDGE_COLS).append(",\n");
        sb.append("  \"card_feat_dim\": ").append(ZoneEncode.CARD_FEAT_DIM).append(",\n");
        // *** THE CANDIDATE BLOCK IS NOT COVERED BY layoutHash(). ***
        // The layout hash is Python's, derived from `data/encoder_layout.txt`, and that spec has
        // no candidate section -- the vocabulary is Forge's own ApiType enum, which Python cannot
        // enumerate, so CandidateFeatures owns it and writes `data/candidate_layout.txt` instead.
        // The consequence is exact, and was live until 2026-09-07: widening the candidate vector
        // leaves layoutHash() UNCHANGED, so a corpus written at the old width loads against the
        // new spec, PASSES the hash check, and is reshaped with every candidate feature off by
        // the difference. Loudly wrong is the whole design of this file; this was the one block
        // that could be quietly wrong. Recording the width and the names puts it under a check.
        sb.append("  \"cand_feat_dim\": ").append(CandidateFeatures.DIM).append(",\n");
        appendNames(sb, "cand_feat", CandidateFeatures.names());
        appendNames(sb, "scalars", EncoderLayout.SCALAR_SLOTS);
        appendNames(sb, "card_feat", EncoderLayout.CARD_FEAT_SLOTS);
        appendNames(sb, "phases", StateEncoder.PHASE_NAMES);
        appendNames(sb, "decision_types", EncoderLayout.DECISION_TYPES);
        List<String> cond = runConditions();
        sb.append("  \"run_conditions\": [");
        for (int i = 0; i < cond.size(); i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(JsonUtil.quote(cond.get(i)));
        }
        sb.append("]\n}\n");
        return sb.toString();
    }

    private static void appendNames(StringBuilder sb, String key, String[] names) {
        sb.append("  \"").append(key).append("\": [");
        for (int i = 0; i < names.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append('"').append(names[i]).append('"');
        }
        sb.append("],\n");
    }

    /** {@code java ... forge.azbridge.CorpusFormat [card_index.txt]} -- prints the contract. */
    public static void main(String[] args) throws Exception {
        ZoneEncode.loadCardIndex(java.nio.file.Paths.get(
                args.length > 0 ? args[0] : "data/card_index.txt"));
        System.out.print(formatJson());
    }
}
