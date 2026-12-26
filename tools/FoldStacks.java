import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordedFrame;
import jdk.jfr.consumer.RecordedStackTrace;
import jdk.jfr.consumer.RecordingFile;

/**
 * What did a JFR recording's threads spend their CPU on? Reads the binary recording once with the JDK's own reader and
 * writes folded stacks: one line per distinct (thread group, stack), root first, "group;Class.method;...;Class.method
 * count". A recording of millions of frames folds to a few MB that tools/profile_tree.py then reads in seconds, where
 * jfr print --json expands every frame to text first.
 *
 *   java tools/FoldStacks.java logs/run.jfr logs/run.folded
 *
 * Thread groups: a thread's name up to its first digit run (forge-game-selfplay-12 -> forge-game-selfplay), so the
 * twelve game threads fold together. Native samples (jdk.NativeMethodSample) fold under "native:" + the group.
 *
 *   java tools/FoldStacks.java logs/run.jfr logs/run_lines.folded lines
 *
 * With "lines", each of our own frames (forge.azbridge) carries the line it was executing ("CombatSolver.foo:6897"),
 * so two call sites in one method fold apart: the line-level attribution a speed change starts from.
 */
public final class FoldStacks {
    public static void main(String[] args) throws IOException {
        final Path in = Path.of(args[0]);
        final Path out = Path.of(args[1]);
        final boolean lines = args.length > 2 && args[2].equals("lines");
        final Map<String, long[]> counts = new HashMap<>();
        long n = 0;
        try (RecordingFile rf = new RecordingFile(in)) {
            while (rf.hasMoreEvents()) {
                final RecordedEvent e = rf.readEvent();
                final String type = e.getEventType().getName();
                final boolean exec = type.equals("jdk.ExecutionSample");
                if (!exec && !type.equals("jdk.NativeMethodSample")) {
                    continue;
                }
                final RecordedStackTrace st = e.getStackTrace();
                if (st == null) {
                    continue;
                }
                String thread = e.getThread("sampledThread") != null ? e.getThread("sampledThread").getJavaName() : "?";
                if (thread == null) {
                    thread = "?";
                }
                final String group = (exec ? "" : "native:") + thread.replaceAll("[-_ ]?\\d+.*$", "");
                final List<RecordedFrame> frames = st.getFrames();
                final StringBuilder sb = new StringBuilder(group);
                for (int i = frames.size() - 1; i >= 0; i--) {
                    final RecordedFrame f = frames.get(i);
                    final String cls = f.getMethod().getType().getName();
                    sb.append(';').append(cls.substring(cls.lastIndexOf('.') + 1)).append('.').append(f.getMethod().getName());
                    if (lines && cls.startsWith("forge.azbridge.") && f.getLineNumber() > 0) {
                        sb.append(':').append(f.getLineNumber());
                    }
                }
                counts.computeIfAbsent(sb.toString(), k -> new long[1])[0]++;
                n++;
            }
        }
        try (BufferedWriter w = Files.newBufferedWriter(out)) {
            for (Map.Entry<String, long[]> en : counts.entrySet()) {
                w.write(en.getKey());
                w.write(' ');
                w.write(Long.toString(en.getValue()[0]));
                w.newLine();
            }
        }
        System.out.println(n + " samples, " + counts.size() + " distinct stacks -> " + out);
    }
}
