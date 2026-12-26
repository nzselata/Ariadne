package forge.azbridge;

import java.util.EnumSet;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** ONE PART OF THE PILOT TAKEN AWAY FROM ONE SEAT, A MEASUREMENT ARM. *** The pilot plays itself, one seat without the
 * part, so the pair score prices the part against a player that has it. A serve batch names the parts (cmd "ablate") and the
 * seat (cmd "ablateseat"); with neither, every path is the one the code takes without this class.
 *
 * <p>Each search asks {@link #off} at the point where it does the thing, for the seat it decides for: a combat search that
 * models the other player's blocks is still the deciding seat's search.
 */
final class Ablation {
    enum Part {
        /** No attack is vetoed for leaving us dead to the counter-attack, and no crack-back plan is kept. */
        CRACKBACK,
        /** Block plans that throw a creature away for nothing are not pruned. */
        THROWPRUNE,
        /** No cast is vetoed one step ahead: the pick stands. */
        FIZZLE,
        /** The judge's searches at priority and of targets and choices are not run: the policy's own pick stands. What
         *  carries out a plan the combat search made (holds, the crack-back plan, combat tricks) stays on. */
        SEARCHES,
        /** The seat's own value head is the judge of every search; the searches themselves stay on. */
        OWNVALUE
    }

    private static volatile Set<Part> parts = EnumSet.noneOf(Part.class);
    /** The seat without the parts; 2 both, -1 none. */
    private static volatile int seat = -1;

    /** A judge's values asked for one seat while the other seat's judge was in place: any count is a bug. */
    static final AtomicLong WRONG_JUDGE = new AtomicLong();
    private static final AtomicLong[] ASKED = new AtomicLong[Part.values().length];

    static {
        for (int i = 0; i < ASKED.length; i++) {
            ASKED[i] = new AtomicLong();
        }
    }

    private Ablation() {
    }

    static void install(String spec, int ablatedSeat) {
        final EnumSet<Part> p = EnumSet.noneOf(Part.class);
        for (final String s : spec.split(",")) {
            if (!s.trim().isEmpty()) {
                p.add(Part.valueOf(s.trim().toUpperCase(Locale.ROOT)));   // an unknown name fails the batch
            }
        }
        if (p.isEmpty() != (ablatedSeat < 0) || ablatedSeat > 2) {
            throw new IllegalStateException("ablate=" + spec + " needs ablateseat 0, 1 or 2, and got " + ablatedSeat);
        }
        parts = p;
        seat = ablatedSeat;
        WRONG_JUDGE.set(0);
        for (final AtomicLong a : ASKED) {
            a.set(0);
        }
        if (!p.isEmpty()) {
            System.out.println("ABLATION: seat " + (seat == 2 ? "0 AND 1" : String.valueOf(seat)) + " plays without " + p);
        }
    }

    static boolean off(Part part, int decidingSeat) {
        if (!parts.contains(part) || (seat != 2 && seat != decidingSeat)) {
            return false;
        }
        ASKED[part.ordinal()].incrementAndGet();
        return true;
    }

    private static final Set<String> WRONG_FROM = java.util.concurrent.ConcurrentHashMap.newKeySet();

    /** Counts it, and prints the first valuation from each distinct path. */
    static void wrongJudge(int asked, int inPlace) {
        WRONG_JUDGE.incrementAndGet();
        final StringBuilder b = new StringBuilder();
        StackWalker.getInstance().forEach(f -> {
            if (b.length() < 900 && !f.getMethodName().startsWith("lambda") && f.getClassName().startsWith("forge.")) {
                b.append(' ').append(f.getClassName().substring(f.getClassName().lastIndexOf('.') + 1)).append('.')
                        .append(f.getMethodName()).append(':').append(f.getLineNumber());
            }
        });
        if (WRONG_FROM.size() < 12 && WRONG_FROM.add(b.toString())) {
            System.out.println("ABLATION WRONG JUDGE: asked for seat " + asked + ", in place seat " + inPlace + " |" + b);
        }
    }

    static boolean ownValue() {
        return parts.contains(Part.OWNVALUE);
    }

    /** How often each part was found off where it would have acted: a zero means the arm changed nothing. */
    static void report() {
        if (parts.isEmpty()) {
            return;
        }
        final StringBuilder b = new StringBuilder("ABLATION READOUT:");
        for (final Part p : parts) {
            b.append(' ').append(p).append(" off at ").append(ASKED[p.ordinal()].get()).append(" points;");
        }
        System.out.println(b.append(" wrong judge ").append(WRONG_JUDGE.get()));
    }
}
