package forge.azbridge;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;

/**
 * *** ONE OWNER FOR THE APPEND-ONLY TEXT LOGS: HEADER FIRST, FLUSHED PER LINE, RESUME-AWARE. ***
 *
 * <p>Every per-game and per-match log of a run (draw logs, match and pair logs, matches_done.tsv, the rollout side
 * files, games.tsv, the draft step's resume log and TSVs, pod_results.tsv) is a file that a killed run must leave
 * readable: its header first, then one complete record per line, each flushed as it is written, so a reader of a
 * truncated file sees fewer rows and nothing torn but the last. They used to be about a dozen hand-written copies of
 * open-with-header, write, flush; this is the one copy.
 *
 * <p>Opening decides two things, and each log states both: whether the run CONTINUES an earlier file ({@code resume}:
 * appended to, its header already there) or STARTS one ({@code !resume}: truncated, header written), and, for a
 * continued file, whether an existing EMPTY file still gets the header ({@link Spec#headerIntoEmpty}). A fresh batch
 * into a reused directory must start its logs empty, or a later resume reads the earlier batch's rows as its own.
 *
 * <p>What a failed write does is the log's own policy ({@link OnFail}): a log whose rows a resume or a trainer reads
 * throws, a statistic counts the failure (Failures) and the game goes on. A LAZY log opens at its first write (a log
 * that may receive nothing creates no file), and a lazy log closed mid-run (DrawLog.retain rewrites it) reopens,
 * continuing, at its next write.
 *
 * <p>Thread safety: every method is synchronized on the log, so lines from many game threads never interleave, and
 * {@link #lines} writes several lines with no other writer's line between them.
 */
final class AppendLog implements java.io.Closeable {

    /** A write or a lazy open failed: throw (a log something reads back) or count it (a statistic). */
    interface OnFail {
        void fail(IOException e);
    }

    /** The common loud policy: an IllegalStateException naming the log ({@code what}: its name or path). */
    static OnFail loud(Object what) {
        return e -> {
            throw new IllegalStateException(what + ": write failed", e);
        };
    }

    /** How one log opens; {@link #at} starts one. */
    static final class Spec {
        private final Path path;
        private String header;
        private boolean resume = true;
        private boolean headerIntoEmpty = true;
        private String eol = "\n";
        private boolean createParent;
        private OnFail onFail;

        private Spec(Path path) {
            this.path = path;
        }

        /** The exact text written first into a fresh file, its line end included; null writes none. */
        Spec header(String h) {
            header = h;
            return this;
        }

        /** True (the default): an existing file is continued. False: the file is truncated and started again. */
        Spec resume(boolean r) {
            resume = r;
            return this;
        }

        /**
         * Whether a continued file that exists but is EMPTY gets the header (default true). False keeps the rule of a
         * log that tests only for the file's existence: an empty file is continued as it is.
         */
        Spec headerIntoEmpty(boolean b) {
            headerIntoEmpty = b;
            return this;
        }

        /** What {@link AppendLog#line} ends a line with (default "\n"). */
        Spec eol(String e) {
            eol = e;
            return this;
        }

        /** Create the parent directories before opening. */
        Spec createParent() {
            createParent = true;
            return this;
        }

        Spec onFail(OnFail f) {
            onFail = f;
            return this;
        }

        /** Open now; the header (when the file is fresh) is written and flushed before this returns. */
        AppendLog open() throws IOException {
            final AppendLog log = new AppendLog(this, false);
            log.openNow();
            return log;
        }

        /** Open at the first write: a log that never receives a line creates no file. Always continues a file. */
        AppendLog lazy() {
            if (!resume) {
                throw new IllegalArgumentException(path + ": a lazy log reopens at its next write, so it must continue");
            }
            return new AppendLog(this, true);
        }
    }

    /** A log at {@code path}: configure, then {@link Spec#open} or {@link Spec#lazy}. */
    static Spec at(Path path) {
        return new Spec(path);
    }

    private final Path path;
    private final String header;
    private final boolean resume;
    private final boolean headerIntoEmpty;
    private final String eol;
    private final boolean createParent;
    private final OnFail onFail;
    private final boolean lazy;
    private BufferedWriter w;
    private boolean closed;

    private AppendLog(Spec s, boolean lazy) {
        this.path = s.path;
        this.header = s.header;
        this.resume = s.resume;
        this.headerIntoEmpty = s.headerIntoEmpty;
        this.eol = s.eol;
        this.createParent = s.createParent;
        this.onFail = s.onFail != null ? s.onFail : loud(String.valueOf(s.path.getFileName()));
        this.lazy = lazy;
    }

    Path path() {
        return path;
    }

    private void openNow() throws IOException {
        if (createParent && path.getParent() != null) {
            Files.createDirectories(path.getParent());
        }
        final boolean fresh = !resume || !Files.exists(path) || headerIntoEmpty && Files.size(path) == 0;
        w = Files.newBufferedWriter(path, StandardCharsets.UTF_8, StandardOpenOption.CREATE,
                fresh ? StandardOpenOption.TRUNCATE_EXISTING : StandardOpenOption.APPEND);
        if (fresh && header != null) {
            w.write(header);
            w.flush();
        }
    }

    /** The writer to use, opening a lazy log (or a lazy log closed by its owner) first; null after a failed open. */
    private BufferedWriter writer() throws IOException {
        if (w == null) {
            if (!lazy && closed) {
                throw new IllegalStateException(path + ": written after it was closed");
            }
            if (lazy) {
                openNow();
            }
        }
        return w;
    }

    /** One record and the log's line end, flushed. False when the write failed and the log's OnFail let it pass. */
    synchronized boolean line(String s) {
        try {
            final BufferedWriter x = writer();
            x.write(s);
            x.write(eol);
            x.flush();
            return true;
        } catch (IOException e) {
            onFail.fail(e);
            return false;
        }
    }

    /** Text that carries its own line ends, flushed. False as {@link #line}. */
    synchronized boolean raw(String s) {
        try {
            final BufferedWriter x = writer();
            x.write(s);
            x.flush();
            return true;
        } catch (IOException e) {
            onFail.fail(e);
            return false;
        }
    }

    /** Several texts that carry their own line ends, flushed once: a reader never sees part of the group. */
    synchronized boolean rawAll(List<String> texts) {
        try {
            final BufferedWriter x = writer();
            for (String s : texts) {
                x.write(s);
            }
            x.flush();
            return true;
        } catch (IOException e) {
            onFail.fail(e);
            return false;
        }
    }

    /** Close the file; every line was flushed as it was written. A lazy log reopens, continuing, at its next write. */
    @Override
    public synchronized void close() throws IOException {
        closed = true;
        if (w != null) {
            final BufferedWriter x = w;
            w = null;
            x.close();
        }
    }
}
