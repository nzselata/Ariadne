package forge.azbridge;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * *** ONE STACK, ONE PARAMETER. *** {@code -Daz.stack=<dir>} names a directory holding every net and table a draft and
 * build reads, each under a FIXED file name ({@link #DRAFTER} ...). A stack is a whole configuration: the files a run
 * reads cannot be paired wrongly on a launch line, because the launch line names only the directory. A loop
 * generation or an eval arm is its own stack directory (files hard-linked, tools/stack.py); an arm that differs by one
 * file is a directory that differs by that file.
 *
 * <p>Each entry point asks for the files it reads: a net or matrix it needs is {@link #need required} (a stack missing it
 * is refused, so a run cannot fall back to Forge's drafter or builder because a file was misnamed); a table is
 * {@link #file optional}, absent meaning that part is off (no colour terms, no residual column). Every file is printed
 * resolved at startup ({@link #describe}).
 * The names are mirrored in tools/stack.py, and tests/test_stack_names.py fails when the two disagree.
 */
final class Stack {
    private Stack() {
    }

    /** The stack directory, or "" when none is named (Forge drafts and builds, the repo's default matrix/universe). */
    static final String DIR = Job.str("stack", "").trim();

    static final String DRAFTER = "drafter.bin";
    static final String BUILDER_SPELL = "builder_spell.bin";
    /** The spell net's sidecar: each card's within-set win-when-drawn z its sideboard head reads. */
    static final String BUILDER_SPELL_WWD = "builder_spell.bin.wwd.tsv";
    static final String BUILDER_LAND = "builder_land.bin";
    static final String DRAFT_MATRIX = "draft_matrix.bin";
    static final String DRAFT_UNIVERSE = "draft_universe.bin";
    /** The value table the forced shape pass ranks spells by. */
    static final String BUILD_VALUES = "build_values.tsv";
    /** The limited mana solve's worth table. */
    static final String MANA_WORTH = "mana_worth.tsv";
    /** The limited land facts (the goldfish's and the mana solve's). */
    static final String GOLDFISH_FACTS = "goldfish_facts.tsv";
    /** Colour terms the drafter reads (its residual column shifted by the pool's colours). */
    static final String DRAFT_COLOUR_TERMS = "draft_colour_terms.tsv";
    /** Colour terms the shape pass reads (a colour-dependent card valued in the deck's colours). The served stack links
     *  both names to one table; a run whose drafter was trained without colour terms has only this one. */
    static final String BUILD_COLOUR_TERMS = "build_colour_terms.tsv";
    /** The published residual column the colour terms are scaled by, and its pinned scale. */
    static final String RESIDUAL = "residual.tsv";
    static final String RESIDUAL_SCALE = "residual.tsv.scale";
    /** Constructed: the mana teacher's land facts and the option net. */
    static final String LAND_FACTS = "land_facts.tsv";
    static final String MANA_OPTION = "mana_option.bin";
    /** Each pair of commons/uncommons' bonus drawn together, beyond each alone (tools/pair_values): the shape pass adds
     *  it to the value table when it picks the deck's spells; absent = off. */
    static final String PAIR_VALUES = "pair_values.tsv";
    /** The drafter's synergy feature's rates (tools/pair_values): per card and colour pair, how often our decks play it. */
    static final String PAIR_RATES = "pair_rates.tsv";
    /** Each measured pair's value in decks of one colour pair (tools/pair_values --pair-colours): its own term measured
     *  in those colours; the builder and drafter read it in place of the pair's row for decks of those colours. */
    static final String PAIR_COLOURS = "pair_colours.tsv";
    /** The drafter's play input's tables (tools/card_play_rates): each card's play rate when its colours lie in its
     *  deck's pair, and the depth model of which pair a pool ends in (DraftPlayRate); absent = no play input. */
    static final String PLAY_ONCOLOUR = "play_oncolour.tsv";
    static final String PLAY_DEPTH = "play_depth.tsv";
    /** How late each card goes in our pods (tools/card_play_rates: ATA, ALSA): the drafter's lateness and seen-timing
     *  inputs read it (DraftLateness); absent = the drafter gets neither. */
    static final String DRAFT_POSITION = "card_draft_position.tsv";
    /** The joint spell-and-land search's weights (tools/joint_weights): each goldfish turn's reach and pp per unit of
     *  per-cast value cast; with CAST_VALUE it turns the search on, absent = off. */
    static final String JOINT_WEIGHTS = "joint_weights.tsv";
    /** Each card's value per cast (tools/cast_value): served wwd floored at 0 over its cast rate in our games. */
    static final String CAST_VALUE = "cast_value.tsv";
    /** The drafter's curve inputs' table (tools/draft_castability, from the builder's goldfish): read with the joint
     *  weights and cast values (DraftCastability); absent = the drafter gets no curve inputs. */
    static final String DRAFT_CASTABILITY = "draft_castability.tsv";
    /** Each card's partners in its deck -- what its own effect searches for, counts, triggers on, or the cards that make
     *  the event it cares about -- and the value of the first and of each further one beyond what drawing them adds
     *  (tools/partner_classes, tools/partner_lift): the shape pass's swaps add it (PartnerTerm); absent = off. */
    static final String BUILD_PARTNERS = "build_partners.tsv";

    static final String[] FILES = {DRAFTER, BUILDER_SPELL, BUILDER_SPELL_WWD, BUILDER_LAND, DRAFT_MATRIX, DRAFT_UNIVERSE,
            BUILD_VALUES, MANA_WORTH, GOLDFISH_FACTS, DRAFT_COLOUR_TERMS, BUILD_COLOUR_TERMS, RESIDUAL, RESIDUAL_SCALE, LAND_FACTS,
            MANA_OPTION, PAIR_VALUES, PAIR_RATES, PAIR_COLOURS, PLAY_ONCOLOUR, PLAY_DEPTH, JOINT_WEIGHTS, CAST_VALUE,
            DRAFT_CASTABILITY, DRAFT_POSITION, BUILD_PARTNERS};

    /** The manifest tools/agent_bundle.py make_stack writes: each file's sha256, and the stack's settings. */
    static final String MANIFEST = "stack.json";

    /**
     * The builder's settings and their defaults, read from stack.json's "settings": they decide how this stack's nets
     * build, so they travel with the nets.
     * <ul>
     * <li>buildfixedlands: the land count (NetBuilder.FIXED_LANDS); 0 or below = the land net's count.
     * <li>buildshape: 1, 2 or 3 = the FORCED SHAPE pass (NetBuilder.SHAPE); 0 off.
     * <li>buildspellrequery: the spell net queried again before every spell step with the spells already placed as its
     * deck (NetBuilder.SPELL_REQUERY). A spell net trained only at the empty prefix answers arbitrarily at partial
     * decks until it is distilled into them (tools/distill_spell_requery.py).
     * <li>buildergpu: the re-query decode's spell-net queries on the GPU (GpuBuilderJ), batched across the seats
     * building at once. Within float tolerance of the CPU net, not bit-exact: a corpus built with it is its own run
     * condition. Only with buildspellrequery.
     * </ul>
     */
    static final java.util.Map<String, String> SETTINGS = java.util.Map.of(
            "buildfixedlands", "17", "buildshape", "0", "buildspellrequery", "false", "buildergpu", "false");
    private static java.util.Map<String, String> settings = java.util.Map.of();

    /*
     * *** A STACK IS CHECKED AGAINST ITS MANIFEST BEFORE ANYTHING READS IT. *** Its files are hard links where they can
     * be, so a writer that rewrites a source in place would change a stack after it was made; every file is hashed and
     * compared with stack.json, and a file the manifest does not list is refused too. The run then plays exactly the
     * stack that was recorded.
     */
    static {
        if (!DIR.isEmpty()) {
            final Path d = Paths.get(DIR);
            if (!d.isAbsolute()) {
                throw new IllegalArgumentException("-Daz.stack=" + DIR + ": an absolute path (the JVM runs in the Forge home)");
            }
            final java.util.Map<String, String> want = manifest(d.resolve(MANIFEST));
            settings = settingsOf(d.resolve(MANIFEST));
            for (final String f : FILES) {
                final Path p = d.resolve(f);
                final boolean have = Files.isRegularFile(p);
                if (have != want.containsKey(f)) {
                    throw new IllegalStateException("-Daz.stack=" + DIR + ": " + f + (have ? " is not in " : " is listed in ")
                            + MANIFEST + (have ? "" : " but absent"));
                }
                if (have && !sha256(p).equals(want.get(f))) {
                    throw new IllegalStateException("-Daz.stack=" + DIR + ": " + f + " changed after the stack was made");
                }
            }
        }
    }

    /** stack.json's {"files": {name: sha256}} (a flat JSON object of strings, read without a JSON library). */
    private static java.util.Map<String, String> manifest(Path p) {
        final String s;
        try {
            s = Files.readString(p);
        } catch (java.io.IOException e) {
            throw new IllegalStateException("-Daz.stack: no readable " + p + " (tools/stack.py writes it)", e);
        }
        final int at = s.indexOf("\"files\"");
        if (at < 0) {
            throw new IllegalStateException(p + ": no \"files\" object");
        }
        final String body = s.substring(s.indexOf('{', at) + 1, s.indexOf('}', at));
        final java.util.Map<String, String> m = new java.util.HashMap<>();
        final java.util.regex.Matcher mt = java.util.regex.Pattern.compile("\"([^\"]+)\"\\s*:\\s*\"([0-9a-f]{64})\"")
                .matcher(body);
        while (mt.find()) {
            m.put(mt.group(1), mt.group(2));
        }
        return m;
    }

    private static String sha256(Path p) {
        try (java.io.InputStream in = Files.newInputStream(p)) {
            final java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            final byte[] buf = new byte[1 << 20];
            for (int n; (n = in.read(buf)) > 0; ) {
                md.update(buf, 0, n);
            }
            return java.util.HexFormat.of().formatHex(md.digest());
        } catch (java.io.IOException | java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException("-Daz.stack: cannot hash " + p, e);
        }
    }

    /** stack.json's {"settings": {name: value}} (flat strings); refused for a name that is no stack setting. */
    private static java.util.Map<String, String> settingsOf(Path p) {
        final String s;
        try {
            s = Files.readString(p);
        } catch (java.io.IOException e) {
            throw new IllegalStateException("-Daz.stack: no readable " + p, e);
        }
        final java.util.Map<String, String> m = new java.util.TreeMap<>();
        final int at = s.indexOf("\"settings\"");
        if (at < 0) {
            return m;
        }
        final String body = s.substring(s.indexOf('{', at) + 1, s.indexOf('}', at));
        final java.util.regex.Matcher mt = java.util.regex.Pattern.compile("\"([^\"]+)\"\\s*:\\s*\"([^\"]*)\"")
                .matcher(body);
        while (mt.find()) {
            if (!SETTINGS.containsKey(mt.group(1))) {
                throw new IllegalStateException(p + ": setting " + mt.group(1) + " is not a stack setting "
                        + SETTINGS.keySet());
            }
            m.put(mt.group(1), mt.group(2));
        }
        return m;
    }

    /** A setting of the stack's manifest, else its default ({@link #SETTINGS}). */
    static String setting(String name) {
        final String def = SETTINGS.get(name);
        if (def == null) {
            throw new IllegalArgumentException("no stack setting " + name);
        }
        return settings.getOrDefault(name, def);
    }

    /** A boolean stack setting, parsed as AzFlags parses a switch: "0", "false", "off", "no" are off. */
    static boolean flag(String name) {
        final String v = setting(name);
        return !("0".equals(v) || "false".equalsIgnoreCase(v) || "off".equalsIgnoreCase(v) || "no".equalsIgnoreCase(v));
    }

    /** Whether a stack is named. */
    static boolean on() {
        return !DIR.isEmpty();
    }

    /** {@code name}'s path in the stack, or "" when no stack is named or (an optional table) the stack lacks it. */
    static String file(String name) {
        if (DIR.isEmpty()) {
            return "";
        }
        final Path p = Paths.get(DIR).resolve(name);
        return Files.isRegularFile(p) ? p.toString() : "";
    }

    /**
     * {@code name}'s path in the stack, REQUIRED: an entry point asks for what it reads, and a stack lacking it is refused
     * rather than letting the run fall back to Forge's drafter or builder or the repo's default tables.
     */
    static String need(String name) {
        final String f = file(name);
        if (f.isEmpty()) {
            throw new IllegalArgumentException("-Daz.stack=" + DIR + " has no " + name + " (tools/stack.py builds a stack)");
        }
        return f;
    }

    /** One line naming the stack and every file it resolved, present or absent. */
    static String describe() {
        if (DIR.isEmpty()) {
            return "STACK: none (Forge drafts and builds; the repo's default matrix and universe)";
        }
        final StringBuilder sb = new StringBuilder("STACK: " + DIR + " |");
        for (final String f : FILES) {
            sb.append(' ').append(f).append(file(f).isEmpty() ? "=absent" : "=yes");
        }
        sb.append(" | settings ").append(settings);
        return sb.toString();
    }
}
