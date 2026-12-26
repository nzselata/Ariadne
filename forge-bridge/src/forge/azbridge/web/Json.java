package forge.azbridge.web;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The play server's JSON: a writer that builds one document in a StringBuilder, and a parser for the small request
 * bodies the browser sends. Forge's jar carries no JSON library we may rely on (only a vendored copy inside another
 * library), and both directions here are a few dozen lines.
 */
final class Json {

    private Json() {
    }

    /** A JSON string literal, with every control character escaped. */
    static String quote(String s) {
        if (s == null) {
            return "null";
        }
        final StringBuilder b = new StringBuilder(s.length() + 2).append('"');
        for (int i = 0; i < s.length(); i++) {
            final char c = s.charAt(i);
            switch (c) {
                case '"' -> b.append("\\\"");
                case '\\' -> b.append("\\\\");
                case '\n' -> b.append("\\n");
                case '\r' -> b.append("\\r");
                case '\t' -> b.append("\\t");
                default -> {
                    if (c < 0x20 || c == 0x2028 || c == 0x2029) {
                        b.append(String.format("\\u%04x", (int) c));
                    } else {
                        b.append(c);
                    }
                }
            }
        }
        return b.append('"').toString();
    }

    /**
     * Builds one JSON value. Objects and arrays are opened and closed explicitly; commas are inserted by the writer,
     * so a caller never tracks "first element" itself.
     */
    static final class W {
        private final StringBuilder b = new StringBuilder(256);
        /** Per open container: whether an element was written yet. */
        private final java.util.ArrayDeque<boolean[]> stack = new java.util.ArrayDeque<>();
        private boolean keyPending;

        private void sep() {
            if (keyPending) {
                keyPending = false;
                return;
            }
            final boolean[] top = stack.peek();
            if (top != null) {
                if (top[0]) {
                    b.append(',');
                }
                top[0] = true;
            }
        }

        W obj() {
            sep();
            b.append('{');
            stack.push(new boolean[1]);
            return this;
        }

        W endObj() {
            stack.pop();
            b.append('}');
            return this;
        }

        W arr() {
            sep();
            b.append('[');
            stack.push(new boolean[1]);
            return this;
        }

        W endArr() {
            stack.pop();
            b.append(']');
            return this;
        }

        W key(String k) {
            sep();
            b.append(quote(k)).append(':');
            keyPending = true;
            return this;
        }

        W str(String v) {
            sep();
            b.append(quote(v));
            return this;
        }

        W num(long v) {
            sep();
            b.append(v);
            return this;
        }

        W num(double v) {
            sep();
            b.append(Double.isFinite(v) ? Double.toString(v) : "null");
            return this;
        }

        W bool(boolean v) {
            sep();
            b.append(v);
            return this;
        }

        W nul() {
            sep();
            b.append("null");
            return this;
        }

        /** An already-serialised JSON value, inserted as is. */
        W raw(String json) {
            sep();
            b.append(json == null ? "null" : json);
            return this;
        }

        W kv(String k, String v) {
            return key(k).str(v);
        }

        W kv(String k, long v) {
            return key(k).num(v);
        }

        W kv(String k, boolean v) {
            return key(k).bool(v);
        }

        @Override
        public String toString() {
            return b.toString();
        }
    }

    /** Parses a JSON document into Map / List / String / Double / Boolean / null. Throws on malformed input. */
    static Object parse(String s) {
        final Parser p = new Parser(s);
        p.ws();
        final Object v = p.value();
        p.ws();
        if (p.i != s.length()) {
            throw new IllegalArgumentException("trailing characters at " + p.i);
        }
        return v;
    }

    @SuppressWarnings("unchecked")
    static Map<String, Object> obj(String s) {
        final Object v = parse(s == null || s.isBlank() ? "{}" : s);
        if (!(v instanceof Map)) {
            throw new IllegalArgumentException("expected a JSON object");
        }
        return (Map<String, Object>) v;
    }

    static String str(Map<String, Object> m, String k, String dflt) {
        final Object v = m.get(k);
        return v == null ? dflt : v.toString();
    }

    static int integer(Map<String, Object> m, String k, int dflt) {
        final Object v = m.get(k);
        if (v instanceof Number n) {
            return n.intValue();
        }
        if (v instanceof String s && !s.isBlank()) {
            return Integer.parseInt(s.trim());
        }
        return dflt;
    }

    @SuppressWarnings("unchecked")
    static List<Object> list(Map<String, Object> m, String k) {
        final Object v = m.get(k);
        return v instanceof List ? (List<Object>) v : List.of();
    }

    private static final class Parser {
        final String s;
        int i;

        Parser(String s) {
            this.s = s;
        }

        void ws() {
            while (i < s.length() && Character.isWhitespace(s.charAt(i))) {
                i++;
            }
        }

        Object value() {
            if (i >= s.length()) {
                throw new IllegalArgumentException("unexpected end");
            }
            final char c = s.charAt(i);
            return switch (c) {
                case '{' -> object();
                case '[' -> array();
                case '"' -> string();
                case 't' -> literal("true", Boolean.TRUE);
                case 'f' -> literal("false", Boolean.FALSE);
                case 'n' -> literal("null", null);
                default -> number();
            };
        }

        Object literal(String word, Object v) {
            if (!s.startsWith(word, i)) {
                throw new IllegalArgumentException("bad literal at " + i);
            }
            i += word.length();
            return v;
        }

        Map<String, Object> object() {
            final Map<String, Object> m = new LinkedHashMap<>();
            i++;
            ws();
            if (i < s.length() && s.charAt(i) == '}') {
                i++;
                return m;
            }
            while (true) {
                ws();
                final String k = string();
                ws();
                expect(':');
                ws();
                m.put(k, value());
                ws();
                if (i < s.length() && s.charAt(i) == ',') {
                    i++;
                    continue;
                }
                expect('}');
                return m;
            }
        }

        List<Object> array() {
            final List<Object> l = new ArrayList<>();
            i++;
            ws();
            if (i < s.length() && s.charAt(i) == ']') {
                i++;
                return l;
            }
            while (true) {
                ws();
                l.add(value());
                ws();
                if (i < s.length() && s.charAt(i) == ',') {
                    i++;
                    continue;
                }
                expect(']');
                return l;
            }
        }

        String string() {
            expect('"');
            final StringBuilder b = new StringBuilder();
            while (i < s.length()) {
                final char c = s.charAt(i++);
                if (c == '"') {
                    return b.toString();
                }
                if (c == '\\') {
                    final char e = s.charAt(i++);
                    switch (e) {
                        case 'n' -> b.append('\n');
                        case 'r' -> b.append('\r');
                        case 't' -> b.append('\t');
                        case 'b' -> b.append('\b');
                        case 'f' -> b.append('\f');
                        case 'u' -> {
                            b.append((char) Integer.parseInt(s.substring(i, i + 4), 16));
                            i += 4;
                        }
                        default -> b.append(e);
                    }
                } else {
                    b.append(c);
                }
            }
            throw new IllegalArgumentException("unterminated string");
        }

        Double number() {
            final int st = i;
            while (i < s.length() && "+-0123456789.eE".indexOf(s.charAt(i)) >= 0) {
                i++;
            }
            if (st == i) {
                throw new IllegalArgumentException("unexpected character at " + i);
            }
            return Double.parseDouble(s.substring(st, i));
        }

        void expect(char c) {
            if (i >= s.length() || s.charAt(i) != c) {
                throw new IllegalArgumentException("expected '" + c + "' at " + i);
            }
            i++;
        }
    }
}
