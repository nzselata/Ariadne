package forge.azbridge;

import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;

/**
 * The JVM options every run relies on, checked at the entry point.
 *
 * <p>They are defaults of the project runtime (a jlink image built by {@code tools/jvm.py}), not
 * flags each launcher has to remember. A JVM from any other JDK starts without them and runs
 * correctly but slower -- a difference nothing downstream would notice. So an entry point calls
 * {@link #require()} first and refuses to run instead. A deliberate comparison arm is let through, recognised from the
 * launch itself ({@link #deliberate}); the resolved values are printed either way.
 */
final class JvmCheck {

    private JvmCheck() {
    }

    /** The resolved settings as one log line: what this JVM actually runs with, not what was intended. */
    static String describe() {
        return "JVM: java " + Runtime.version() + " home=" + System.getProperty("java.home") + " gc=" + collector()
                + " compactHeaders=" + vmOption("UseCompactObjectHeaders")
                + " nativeAccess=" + JvmCheck.class.getModule().isNativeAccessEnabled()
                + " vector=" + ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()
                + " check=" + (deliberate() ? "OFF (a deliberate comparison)" : "on");
    }

    /** Prints {@link #describe()}; throws when a required option is missing and the check is on. */
    static void require() {
        System.out.println(describe());
        System.out.flush();
        if (deliberate()) {
            return;
        }
        final StringBuilder bad = new StringBuilder();
        if (!"ParallelGC".equals(collector())) {
            bad.append(" collector is ").append(collector()).append(", not ParallelGC;");
        }
        if (!"true".equals(vmOption("UseCompactObjectHeaders"))) {
            bad.append(" compact object headers are off;");
        }
        if (!JvmCheck.class.getModule().isNativeAccessEnabled()) {
            bad.append(" native access is not enabled (GpuNetJ needs it);");
        }
        if (ModuleLayer.boot().findModule("jdk.incubator.vector").isEmpty()) {
            bad.append(" jdk.incubator.vector is not loaded;");
        }
        if (bad.length() > 0) {
            throw new IllegalStateException("this JVM is not the project runtime:" + bad
                    + " launch with the java from tools/jvm.py RUNTIME (python -m tools.jvm build makes it),"
                    + " (a deliberate comparison switches a baked option off on its command line, or runs from $AZ_JDK)");
        }
    }

    /**
     * A comparison arm, by what the launch did rather than by a flag: it runs from the other JDK tools/jvm.py names in
     * $AZ_JDK, or its command line switches off an option the runtime bakes in (the runtime's own options come first
     * among the JVM's input arguments, so one that turns them off comes from the launch).
     */
    static boolean deliberate() {
        final String other = System.getenv("AZ_JDK");
        if (other != null && !other.isEmpty()
                && java.nio.file.Path.of(other).toAbsolutePath().normalize()
                .equals(java.nio.file.Path.of(System.getProperty("java.home"), "bin").toAbsolutePath().normalize())) {
            return true;
        }
        final java.util.List<String> in = ManagementFactory.getRuntimeMXBean().getInputArguments();
        return in.contains("-XX:-UseParallelGC") || in.contains("-XX:-UseCompactObjectHeaders");
    }

    private static String collector() {
        for (GarbageCollectorMXBean b : ManagementFactory.getGarbageCollectorMXBeans()) {
            final String n = b.getName();
            if (n.startsWith("PS ")) {
                return "ParallelGC";
            }
            if (n.startsWith("G1 ")) {
                return "G1";
            }
            if (n.startsWith("ZGC")) {
                return "ZGC";
            }
        }
        return "other";
    }

    private static String vmOption(String name) {
        try {
            return ManagementFactory.getPlatformMXBean(com.sun.management.HotSpotDiagnosticMXBean.class)
                    .getVMOption(name).getValue();
        } catch (IllegalArgumentException e) {
            Failures.fail("JvmCheck.vmOption", e);
            return "absent";
        }
    }
}
