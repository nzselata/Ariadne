package forge.azbridge;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Minimal hand-rolled JSON read/write for the bridge's fixed request/response shapes, avoiding a
 * JSON library dependency in the plain-javac build (see build.cmd). Regex extraction is
 * deliberately not a general parser -- it only pulls a handful of known top-level keys out of
 * small, controlled request bodies.
 */
final class JsonUtil {
    private JsonUtil() {}

    /**
     * JSON string literal, escaping EVERY control character -- not just newline.
     *
     * Escaping only backslash, quote and \n is not enough. Forge's card text and ability
     * descriptions carry Windows line endings, so a raw \r reaches the wire inside a string and
     * Python's json.loads rejects the whole response with "Invalid control character". The client
     * retries three times, gets the same malformed payload, and the collector abandons the POD --
     * a whole pod of games per occurrence, and a large share of a corpus.
     *
     * JSON (RFC 8259) forbids every unescaped code point below 0x20, so the general case is
     * handled with \\u#### rather than adding \r and hoping that is the last one.
     */
    static String quote(String value) {
        if (value == null) return "null";
        StringBuilder sb = new StringBuilder(value.length() + 16).append('"');
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '\\': sb.append("\\\\"); break;
                case '"':  sb.append("\\\""); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                case '\b': sb.append("\\b"); break;
                case '\f': sb.append("\\f"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.append('"').toString();
    }

}
