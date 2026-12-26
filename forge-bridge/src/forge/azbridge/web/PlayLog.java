package forge.azbridge.web;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;

/**
 * One tester session's record: a JSON object per line, appended and FLUSHED per line, header first.
 *
 * <p>*** THIS FILE IS THE SESSION. *** A server that is killed restarts every session from it (picks are replayed,
 * the deck and the finished matches are read back), and every measurement of the agent against people is read from
 * it. So nothing is buffered: a line not on disk is a pick, a game or a flagged move the analysis never sees.
 */
final class PlayLog {

    private final Path file;
    private final BufferedWriter out;

    PlayLog(Path file) throws IOException {
        this.file = file;
        Files.createDirectories(file.getParent());
        this.out = Files.newBufferedWriter(file, StandardCharsets.UTF_8, StandardOpenOption.CREATE,
                StandardOpenOption.APPEND);
    }

    Path file() {
        return file;
    }

    /** Appends {"t": epoch ms, "type": type, ...fields} and flushes. */
    synchronized void event(String type, Consumer<Json.W> fields) {
        if (closed) {
            return;                 // an unloaded event writes nothing: its log must read as it stopped
        }
        final Json.W w = new Json.W().obj().kv("t", System.currentTimeMillis()).kv("type", type);
        if (fields != null) {
            fields.accept(w);
        }
        w.endObj();
        try {
            out.write(w.toString());
            out.write('\n');
            out.flush();
        } catch (IOException e) {
            System.out.println("[playlog] WRITE FAILED " + file + ": " + e);
        }
    }

    private boolean closed;

    synchronized void close() {
        closed = true;
        try {
            out.close();
        } catch (IOException ignored) {
            // closing a log that already failed to write changes nothing
        }
    }

    /** Every complete line of a session's log, in order; a torn last line (a kill mid-write) is skipped. */
    static List<java.util.Map<String, Object>> read(Path file) throws IOException {
        final List<java.util.Map<String, Object>> out = new ArrayList<>();
        if (!Files.exists(file)) {
            return out;
        }
        for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
            if (line.isBlank()) {
                continue;
            }
            try {
                out.add(Json.obj(line));
            } catch (IllegalArgumentException e) {
                System.out.println("[playlog] skipped an unreadable line in " + file);
            }
        }
        return out;
    }
}
