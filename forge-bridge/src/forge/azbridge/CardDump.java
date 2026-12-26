package forge.azbridge;

import forge.StaticData;
import forge.card.CardStateName;
import forge.game.CardTraitBase;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardState;
import forge.game.keyword.KeywordInterface;
import forge.game.player.Player;
import forge.game.replacement.ReplacementEffect;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.SpellAbility;
import forge.game.staticability.StaticAbility;
import forge.game.trigger.Trigger;
import forge.item.PaperCard;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Every card as Forge BUILDS it, not as its script reads: a keyword whose rules Forge defines in Java (Prowess is a
 * SpellCast trigger made in code) appears here as the triggers, statics, replacements and abilities it creates, each
 * marked with the keyword that made it. One JSON line per card name, flushed per line, every face state of the card
 * (front, back, split halves, face-down), each with its type line, cost, base P/T, keywords and every trait's full
 * parameter map; a trigger or ability carries its resolved effect chain (sub-abilities and the additional-ability
 * lists, e.g. a charm's choices). The encoder that turns this into card features is tools/card_structure.py.
 *
 * Run inside LoopFinder's game host ({@code --carddump=<out.jsonl>}, a program argument); a card already in the output file is
 * skipped, so a killed dump resumes.
 */
final class CardDump {
    private CardDump() {
    }

    static void dump(Game game, Player me, Path out) throws IOException {
        final java.util.Set<String> done = new java.util.HashSet<>();
        if (Files.exists(out)) {
            for (String l : Files.readAllLines(out, StandardCharsets.UTF_8)) {
                final int a = l.indexOf("{\"name\":\"");
                if (a == 0 && l.endsWith("}")) {
                    done.add(unq(l.substring(9, l.indexOf("\",\"states\""))));
                }
            }
        }
        final List<PaperCard> cards = new ArrayList<>();
        final java.util.Set<String> seen = new java.util.HashSet<>();
        for (PaperCard pc : StaticData.instance().getCommonCards().getUniqueCards()) {
            if (seen.add(pc.getName())) {
                cards.add(pc);
            }
        }
        System.out.printf("CARDDUMP %d unique cards, %d already in %s%n", cards.size(), done.size(), out);
        int n = 0;
        int failed = 0;
        final long t0 = System.nanoTime();
        try (BufferedWriter w = Files.newBufferedWriter(out, StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND)) {
            for (PaperCard pc : cards) {
                if (done.contains(pc.getName())) {
                    continue;
                }
                String line;
                try {
                    line = card(forge.game.card.CardFactory.getCard(pc, me, game), pc.getName());
                } catch (RuntimeException ex) {
                    Failures.fail("CardDump.dump", ex);
                    failed++;
                    line = "{\"name\":" + q(pc.getName()) + ",\"states\":[],\"error\":" + q(ex.toString()) + "}";
                }
                w.write(line);
                w.newLine();
                w.flush();
                if (++n % 2000 == 0) {
                    System.out.printf("CARDDUMP %d written (%d failed), %.0fs%n", n, failed, (System.nanoTime() - t0) / 1e9);
                }
            }
        }
        System.out.printf("CARDDUMP done: %d written, %d failed -> %s%n", n, failed, out);
        final String base = out.toString().endsWith(".jsonl") ? out.toString().substring(0, out.toString().length() - 6)
                : out.toString();
        tokens(game, me, Paths.get(base + "_tokens.jsonl"));
    }

    /**
     * Every token script in Forge's res/tokenscripts, keyed by its script name (what a TokenScript$ parameter
     * names), built like a card. Rewritten whole each run: it is small and takes seconds.
     */
    static void tokens(Game game, Player me, Path out) throws IOException {
        final Path dir = Paths.get(forge.localinstance.properties.ForgeConstants.TOKEN_DATA_DIR);
        final List<String> names = new ArrayList<>();
        try (java.util.stream.Stream<Path> st = Files.list(dir)) {
            st.filter(x -> x.toString().endsWith(".txt")).forEach(x -> {
                final String f = x.getFileName().toString();
                names.add(f.substring(0, f.length() - 4));
            });
        }
        java.util.Collections.sort(names);
        int n = 0;
        int missing = 0;
        try (BufferedWriter w = Files.newBufferedWriter(out, StandardCharsets.UTF_8)) {
            for (String name : names) {
                final forge.item.PaperToken pt = StaticData.instance().getAllTokens().getToken(name);
                if (pt == null) {
                    missing++;
                    continue;
                }
                String line;
                try {
                    line = card(forge.game.card.CardFactory.getCard(pt, me, game), name);
                } catch (RuntimeException ex) {
                    Failures.fail("CardDump.tokens", ex);
                    line = "{\"name\":" + q(name) + ",\"states\":[],\"error\":" + q(ex.toString()) + "}";
                }
                w.write(line);
                w.newLine();
                w.flush();
                n++;
            }
        }
        System.out.printf("CARDDUMP tokens: %d written, %d not in Forge's token db -> %s%n", n, missing, out);
    }

    private static String card(Card c, String name) {
        final StringBuilder b = new StringBuilder();
        b.append("{\"name\":").append(q(name)).append(",\"states\":[");
        boolean first = true;
        for (CardStateName sn : c.getStates()) {
            final CardState st = c.getState(sn);
            if (st == null) {
                continue;
            }
            if (!first) {
                b.append(',');
            }
            first = false;
            b.append("{\"state\":").append(q(sn.name()))
                    .append(",\"face\":").append(q(st.getName()))
                    .append(",\"types\":").append(q(String.valueOf(st.getType())))
                    .append(",\"cost\":").append(q(String.valueOf(st.getManaCost())))
                    .append(",\"colors\":").append(q(String.valueOf(st.getColor())))
                    .append(",\"power\":").append(q(st.getBasePowerString()))
                    .append(",\"toughness\":").append(q(st.getBaseToughnessString()));
            // traits already listed under a keyword are not repeated in the state's own lists
            final IdentityHashMap<Object, Boolean> fromKw = new IdentityHashMap<>();
            b.append(",\"keywords\":[");
            boolean kf = true;
            for (KeywordInterface k : st.getCachedKeywords()) {
                if (!kf) {
                    b.append(',');
                }
                kf = false;
                b.append("{\"kw\":").append(q(k.getOriginal())).append(",\"traits\":[");
                final List<String> ts = new ArrayList<>();
                for (Trigger t : k.getTriggers()) {
                    fromKw.put(t, true);
                    ts.add(trigger(t));
                }
                for (StaticAbility s : k.getStaticAbilities()) {
                    fromKw.put(s, true);
                    ts.add(trait("S", s.getParam("Mode"), s, null));
                }
                for (ReplacementEffect r : k.getReplacements()) {
                    fromKw.put(r, true);
                    ts.add(replacement(r));
                }
                for (SpellAbility sa : k.getAbilities()) {
                    fromKw.put(sa, true);
                    ts.add(ability(sa, 0));
                }
                b.append(String.join(",", ts)).append("]}");
            }
            b.append("],\"traits\":[");
            final List<String> ts = new ArrayList<>();
            for (Trigger t : st.getTriggers()) {
                if (!fromKw.containsKey(t)) {
                    ts.add(trigger(t));
                }
            }
            for (StaticAbility s : st.getStaticAbilities()) {
                if (!fromKw.containsKey(s)) {
                    ts.add(trait("S", s.getParam("Mode"), s, null));
                }
            }
            for (ReplacementEffect r : st.getReplacementEffects()) {
                if (!fromKw.containsKey(r)) {
                    ts.add(replacement(r));
                }
            }
            for (SpellAbility sa : st.getSpellAbilities()) {
                if (!fromKw.containsKey(sa)) {
                    ts.add(ability(sa, 0));
                }
            }
            b.append(String.join(",", ts)).append("],\"svars\":").append(map(st.getSVars())).append('}');
        }
        return b.append("]}").toString();
    }

    private static String trigger(Trigger t) {
        String exec = null;
        try {
            final SpellAbility sa = t.ensureAbility();
            exec = sa == null ? null : ability(sa, 0);
        } catch (RuntimeException ex) {
            Failures.fail("CardDump.trigger", ex);
            exec = "{\"error\":" + q(ex.toString()) + "}";
        }
        return trait("T", t.getMode() == null ? null : t.getMode().name(), t, exec);
    }

    private static String replacement(ReplacementEffect r) {
        String exec = null;
        try {
            final SpellAbility sa = r.ensureAbility();
            exec = sa == null ? null : ability(sa, 0);
        } catch (RuntimeException ex) {
            Failures.fail("CardDump.replacement", ex);
            exec = "{\"error\":" + q(ex.toString()) + "}";
        }
        return trait("R", r.getMode() == null ? null : r.getMode().name(), r, exec);
    }

    /** An ability and its resolved chain; depth-capped because a chain can name itself (a repeat effect). */
    private static String ability(SpellAbility sa, int depth) {
        final StringBuilder b = new StringBuilder();
        b.append("{\"kind\":").append(q(sa.isSpell() ? "SP" : sa.isTrigger() ? "TA" : sa instanceof AbilitySub ? "DB" : "AB"))
                .append(",\"api\":").append(q(sa.getApi() == null ? null : sa.getApi().name()))
                .append(",\"params\":").append(map(sa.getMapParams()))
                .append(",\"cost\":").append(q(sa.getPayCosts() == null ? null : sa.getPayCosts().toSimpleString()));
        if (depth < 8) {
            final AbilitySub sub = sa.getSubAbility();
            if (sub != null) {
                b.append(",\"sub\":").append(ability(sub, depth + 1));
            }
            final Map<String, List<AbilitySub>> add = sa.getAdditionalAbilityLists();
            if (add != null && !add.isEmpty()) {
                b.append(",\"lists\":{");
                boolean f = true;
                for (Map.Entry<String, List<AbilitySub>> e : new TreeMap<>(add).entrySet()) {
                    if (!f) {
                        b.append(',');
                    }
                    f = false;
                    final List<String> xs = new ArrayList<>();
                    for (AbilitySub x : e.getValue()) {
                        xs.add(ability(x, depth + 1));
                    }
                    b.append(q(e.getKey())).append(":[").append(String.join(",", xs)).append(']');
                }
                b.append('}');
            }
        }
        return b.append('}').toString();
    }

    private static String trait(String kind, String mode, CardTraitBase t, String exec) {
        final StringBuilder b = new StringBuilder();
        b.append("{\"kind\":").append(q(kind)).append(",\"mode\":").append(q(mode))
                .append(",\"params\":").append(map(t.getMapParams()));
        if (exec != null) {
            b.append(",\"exec\":").append(exec);
        }
        return b.append('}').toString();
    }

    private static String map(Map<String, String> m) {
        if (m == null) {
            return "{}";
        }
        final StringBuilder b = new StringBuilder("{");
        boolean f = true;
        for (Map.Entry<String, String> e : new TreeMap<>(m).entrySet()) {
            if (!f) {
                b.append(',');
            }
            f = false;
            b.append(q(e.getKey())).append(':').append(q(e.getValue()));
        }
        return b.append('}').toString();
    }

    static String q(String s) {
        if (s == null) {
            return "null";
        }
        final StringBuilder b = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            final char c = s.charAt(i);
            switch (c) {
                case '"' -> b.append("\\\"");
                case '\\' -> b.append("\\\\");
                case '\n' -> b.append("\\n");
                case '\r' -> b.append("\\r");
                case '\t' -> b.append("\\t");
                default -> {
                    if (c < 0x20) {
                        b.append(String.format("\\u%04x", (int) c));
                    } else {
                        b.append(c);
                    }
                }
            }
        }
        return b.append('"').toString();
    }

    private static String unq(String s) {
        return s.replace("\\\"", "\"").replace("\\\\", "\\");
    }
}
