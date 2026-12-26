package forge.azbridge;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * A standalone tool's own parameters, given as program arguments {@code --name=value} after the main class.
 *
 * <p>They are not {@code -Daz.*} properties on purpose: a property is run-wide, so the registry ({@link AzKnown}) would
 * have to admit it on every JVM, and a self-play run could set a loop finder's depth without anything refusing it.
 * A tool declares its names up front; an undeclared {@code --name} is refused (a misspelt parameter must not run the
 * tool on its default), and {@link #describe} prints every value the tool resolved, defaults included. Arguments that
 * do not start with {@code --} stay positional ({@link #positional}).
 */
final class ToolArgs {
    private final String tool;
    private final Set<String> declared;
    private final Map<String, String> given = new LinkedHashMap<>();
    private final Map<String, String> resolved = new TreeMap<>();
    private final List<String> positional = new ArrayList<>();

    private ToolArgs(String tool, String[] args, Set<String> declared) {
        this.tool = tool;
        this.declared = declared;
        for (String a : args) {
            if (!a.startsWith("--")) {
                positional.add(a);
                continue;
            }
            final int eq = a.indexOf('=');
            final String name = eq < 0 ? a.substring(2) : a.substring(2, eq);
            if (!declared.contains(name)) {
                throw new IllegalArgumentException(tool + ": unknown argument --" + name + " (it takes --"
                        + String.join(", --", new java.util.TreeSet<>(declared)) + ")");
            }
            if (given.put(name, eq < 0 ? "true" : a.substring(eq + 1)) != null) {
                throw new IllegalArgumentException(tool + ": --" + name + " given twice");
            }
        }
    }

    static ToolArgs parse(String tool, String[] args, String... names) {
        return new ToolArgs(tool, args, Set.of(names));
    }

    private String raw(String name, String def) {
        if (!declared.contains(name)) {
            throw new IllegalStateException(tool + " reads --" + name + " without declaring it");
        }
        final String v = given.getOrDefault(name, def);
        resolved.put(name, v == null ? "(unset)" : v);
        return v;
    }

    String str(String name, String def) {
        return raw(name, def);
    }

    /** A parameter the tool cannot run without. */
    String need(String name) {
        final String v = raw(name, null);
        if (v == null || v.isEmpty()) {
            throw new IllegalArgumentException(tool + " needs --" + name + "=...");
        }
        return v;
    }

    int i(String name, int def) {
        return Integer.parseInt(raw(name, Integer.toString(def)).trim());
    }

    long l(String name, long def) {
        return Long.parseLong(raw(name, Long.toString(def)).trim());
    }

    List<String> positional() {
        return positional;
    }

    /** Every parameter read so far with the value it resolved to (a default as much as a given value). */
    String describe() {
        final StringBuilder sb = new StringBuilder(tool.toUpperCase(java.util.Locale.ROOT)).append(" ARGS:");
        resolved.forEach((k, v) -> sb.append(" --").append(k).append('=').append(v));
        return sb.toString();
    }
}
