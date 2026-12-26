package forge.azbridge;

/**
 * ANDROID STAND-IN for src/forge/azbridge/JvmCheck.java. The real check refuses any JVM but the project runtime (its
 * collector, compact headers, native access); on Android the runtime is ART and none of those exist, so there is
 * nothing to check and the entry points must not refuse.
 */
final class JvmCheck {

    private JvmCheck() {
    }

    static String describe() {
        return "ART (Android): no JVM options to check";
    }

    static void require() {
    }
}
