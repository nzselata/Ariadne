/*
 * Forge: Play Magic: the Gathering.
 * Copyright (C) 2011  Forge Team
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 * 
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package forge.util;

/*
 * AZ BRIDGE PATCH FILE.
 *
 * Upstream Forge's own FileSection (forge-core), copied VERBATIM from the source checkout at
 * C:\Users\Nadav\Documents\forge-src (tree fdc720c6ff, 2026-07-28) and carrying exactly one
 * addition, marked by an "AZ BRIDGE PATCH" banner: parseToMapCache is made thread-safe. This is a
 * BUG FIX, not a speed change -- the upstream cache is written on the read path from multiple
 * threads. Unlike the other patch files here it is not behind a flag, because a data race has no
 * "off" that is worth preserving.
 *
 * TO RE-SYNC after a Forge upgrade: copy the upstream file over this one and re-apply the block.
 */
import org.apache.commons.lang3.StringUtils;

import java.text.NumberFormat;
import java.text.ParseException;
import java.util.*;
import java.util.regex.Pattern;

/**
 * Parse text file to extract [sections] and key/value data.
 * Store the result in a HashMap
 */
public class FileSection {

    /** The lines. */
    protected final Map<String, String> lines;

    /**
     * Instantiates a new file section.
     */
    protected FileSection() {
        lines = new TreeMap<>(String.CASE_INSENSITIVE_ORDER);
    }

    public static final Pattern DOLLAR_SIGN_KV_SEPARATOR = Pattern.compile(Pattern.quote("$"));
    public static final Pattern ARROW_KV_SEPARATOR = Pattern.compile(Pattern.quote("->"));
    public static final Pattern EQUALS_KV_SEPARATOR = Pattern.compile(Pattern.quote("="));
    public static final Pattern COLON_KV_SEPARATOR = Pattern.compile(Pattern.quote(":"));
    private static final String BAR_PAIR_SPLITTER = Pattern.quote("|");

    // ---- AZ BRIDGE PATCH: this cache was a data race --------------------------------------------
    // Upstream: `HashBasedTable.create()`, unsynchronized, and WRITTEN ON THE READ PATH (see
    // parseToMap below). Forge's own simulation AI runs on its own thread
    // (AiController: `new Thread(future, "Game AI Eval")`), and our bridge parallelises search
    // across several worker threads that all construct Cards -- a JFR of one searched decision
    // shows az-sandbox-step and pool-3-thread-1/2 inside forge card-construction frames at the same
    // time. Concurrent put into an unsynchronised hash structure can lose entries, publish a
    // half-built map, or spin forever in a resize.
    //
    // Nothing here needs the two-dimensional Table: the Pattern axis has four possible values and
    // card scripts only ever use DOLLAR_SIGN_KV_SEPARATOR. A ConcurrentHashMap keyed on
    // (pattern-identity, line) is both correct and cheaper. computeIfAbsent gives us
    // at-most-once-visible publication; the value is already Collections.unmodifiableMap, so
    // sharing it across threads is safe once published.
    private static final java.util.concurrent.ConcurrentHashMap<String, Map<String, String>>
            parseToMapCache = new java.util.concurrent.ConcurrentHashMap<>();
    // ---- END AZ BRIDGE PATCH ----

    /**
     * Parses the key=value text line and return a HashMap
     *
     * @param line the text line to parse
     * @param kvSeparator the key/value separator
     * @return a HashMap
     */
    public static Map<String, String> parseToMap(final String line, final Pattern kvSeparator) {
        // AZ BRIDGE PATCH: was get()/put() on an unsynchronised HashBasedTable. Same memoisation,
        // same values, now publishing safely. Key folds the separator in by its pattern text so the
        // four separators cannot collide on an identical line.
        final String key = kvSeparator.pattern() + '\0' + (line == null ? "" : line);
        return parseToMapCache.computeIfAbsent(key, k -> {
            Map<String, String> result = new TreeMap<>(String.CASE_INSENSITIVE_ORDER);
            if (!StringUtils.isEmpty(line)) {
                for (final String dd : line.split(BAR_PAIR_SPLITTER)) {
                    final String[] v = kvSeparator.split(dd, 2);
                    result.put(v[0].trim(), v.length > 1 ? v[1].trim() : "");
                }
            }
            return Collections.unmodifiableMap(result);
        });
    }

    /**
     * Parses the key=value text lines and return a HashMap
     *
     * @param lines the text lines to parse
     * @param kvSeparator the key/value separator
     * @return a FileSection Object containing the HashMap
     */
    public static FileSection parse(final Iterable<String> lines, final Pattern kvSeparator) {
        final FileSection result = new FileSection();
        for (final String dd : lines) {
            final String[] v = kvSeparator.split(dd, 2);
            result.lines.put(v[0].trim(), v.length > 1 ? v[1].trim() : "");
        }

        return result;
    }

    /**
     * Parses the sections ([sectionName]) from a list of text line
     *
     * @param lines
     *            the text lines to parse
     * @return a LinkedHashMap containing the sections and text line associated. The order of the sections is preserved
     */
    public static Map<String, List<String>> parseSections(final List<String> lines) {
        final Map<String, List<String>> result = new LinkedHashMap<>();
        String section = null;

        if(null != lines && !lines.isEmpty()){
            for(String l : lines) {
                String line = l.trim();
                if (line.startsWith("#")) continue;
                if (line.startsWith("[") && line.endsWith("]")) {
                    section = line.substring(1, line.length() - 1);
                    if (!result.containsKey(section)) {
                        result.put(section, new ArrayList<>());
                    }
                } else if (null != section && !line.isEmpty()) {
                    result.get(section).add(line);
                }
            }
        }

        return result;
    }

    public String get(final String fieldName) {
        return this.lines.get(fieldName);
    }

    public String get(final String fieldName, final String defaultValue) {
        return lines.containsKey(fieldName) ? this.lines.get(fieldName) : defaultValue;
    }

    public boolean contains(String fieldName) {
        return lines.containsKey(fieldName);
    }

    public double getDouble(final String fieldName, final double defaultValue) {
        final String field = this.get(fieldName);
        if (null == field)  return defaultValue;
        try {
            NumberFormat format = NumberFormat.getInstance(Locale.US);
            Number number = format.parse(field);
            return number.doubleValue();
        } catch (final NumberFormatException | ParseException ex) {
            return defaultValue;
        }
    }

    public int getInt(final String fieldName) {
        return this.getInt(fieldName, 0);
    }
    public int getInt(final String fieldName, final int defaultValue) {
        try {
            return Integer.parseInt(this.get(fieldName));
        } catch (final NumberFormatException ex) {
            return defaultValue;
        }
    }

    public boolean getBoolean(final String fieldName) {
        return this.getBoolean(fieldName, false);
    }
    public boolean getBoolean(final String fieldName, final boolean defaultValue) {
        final String field = this.get(fieldName);
        if (field == null) return defaultValue;
        return "true".equalsIgnoreCase(field);
    }
}
