package forge.azbridge;

/**
 * Every 10 s, the JVM's total heap allocation so far, as "[alloc] t=<s> total=<GB>".
 * Allocation rate is what the game threads run into on this machine, so a throughput number without it cannot say
 * whether a change moved the wall or only the work in front of it. The rate over a window is the difference of two
 * lines divided by their time difference.
 */
public final class AllocReport {

    private static volatile boolean started;

    private AllocReport() {
    }

    public static synchronized void start() {
        if (started) {
            return;
        }
        started = true;
        final com.sun.management.ThreadMXBean tmx =
                (com.sun.management.ThreadMXBean) java.lang.management.ManagementFactory.getThreadMXBean();
        final long t0 = System.nanoTime();
        final Thread t = new Thread(() -> {
            while (true) {
                try {
                    Thread.sleep(10_000);
                } catch (InterruptedException e) {
                    return;
                }
                System.out.printf("[alloc] t=%.0f total=%.3f%n", (System.nanoTime() - t0) / 1e9,
                        tmx.getTotalThreadAllocatedBytes() / 1e9);
                System.out.flush();
            }
        }, "alloc-report");
        t.setDaemon(true);
        t.start();
    }
}
