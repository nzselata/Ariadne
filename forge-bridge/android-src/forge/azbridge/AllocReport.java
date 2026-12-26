package forge.azbridge;

/**
 * ANDROID STAND-IN for src/forge/azbridge/AllocReport.java, which samples com.sun.management's per-thread allocation
 * counters -- HotSpot-only, absent on Android. Allocation reporting is a desktop measurement; here it does nothing.
 */
final class AllocReport {

    private AllocReport() {
    }

    public static synchronized void start() {
    }
}
