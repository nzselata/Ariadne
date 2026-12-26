package forge.azbridge;

import forge.game.card.Card;

/**
 * Copy ordinary paper cards structurally instead of rebuilding them from script.
 *
 * <h2>Why</h2>
 * {@code CardCopyService.copyCard} sends every non-token card through
 * {@code CardFactory.getCard(paperCard, ...)}, which re-runs the whole script pipeline per card per
 * copy — {@code readCardFace} parsing replacements/triggers/statics, {@code setupKeywordedAbilities}
 * synthesising script strings with StringBuilder and re-parsing them, {@code new Cost(String)},
 * {@code new TargetRestrictions} building human-readable descriptions, and an eager
 * {@code SpellAbilityView} whose constructor renders a description string. JFR puts it at a real
 * share of game CPU under search. Upstream says the same thing at {@code GameCopier.java:315-318} and asks for exactly
 * this change.
 *
 * <p>{@code copyStats} already does it for tokens: {@code CardState.copyFrom} structurally clones
 * already-built traits and never touches a script.
 *
 * <h2>The audit</h2>
 * {@code -Daz.cheapcopyaudit} builds the card BOTH ways and compares a fingerprint of the result,
 * logging any divergence. This is the only honest way to retire the residual risk, which is not a
 * reasoned-about mechanism but an unknown: whether some card shape produces a different object
 * graph through the structural path than through the paper rebuild. Reasoning cannot enumerate
 * "exotic cards"; running the whole pool through both paths can.
 *
 * <p>Audit mode uses the PAPER-BUILT card as the live result, so a divergence is reported without
 * ever being played on.
 */
public final class CheapCopy {

    public static final boolean AUDIT = AzFlags.on("cheapcopyaudit");

    private static final java.util.concurrent.atomic.AtomicLong CHEAP =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong PAPER =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong MISMATCH =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.Set<String> SEEN =
            java.util.concurrent.ConcurrentHashMap.newKeySet();

    private CheapCopy() {
    }

    public static void countCheap() {
        final long n = CHEAP.incrementAndGet();
        if (n % 200000 == 0) {
            rollup("rollup");
        }
    }

    public static void countPaper() {
        // Rolled up here too, NOT only from countCheap(): in audit mode countCheap() is never
        // called, so the rollup never fired and "0 mismatches" had no positive control behind it.
        // A bridge JVM is force-killed, so the shutdown hook cannot be the only reporter either.
        final long n = PAPER.incrementAndGet();
        if (n % 50000 == 0) {
            rollup("audit-rollup");
        }
    }

    /**
     * A structural fingerprint of a freshly built card: the things a re-parse would have produced.
     * Deliberately shallow and cheap — counts and names, not deep equality — because the failure we
     * are hunting is "the structural path built a DIFFERENT card", which shows up as a missing
     * trait or a different ability set, not as a subtly different field deep in one object.
     */
    public static String fingerprint(Card c) {
        if (c == null) {
            return "null";
        }
        final StringBuilder sb = new StringBuilder(128);
        sb.append(c.getName()).append('|');
        try {
            sb.append("sa=").append(c.getCurrentState().getNonManaAbilities().size())
              .append(",mana=").append(c.getCurrentState().getManaAbilities().size())
              .append(",trig=").append(c.getCurrentState().getTriggers().size())
              .append(",re=").append(c.getCurrentState().getReplacementEffects().size())
              .append(",st=").append(c.getCurrentState().getStaticAbilities().size())
              .append(",kw=").append(c.getCurrentState().getIntrinsicKeywords().size())
              .append(",type=").append(c.getCurrentState().getType())
              .append(",pt=").append(c.getCurrentState().getBasePower())
              .append('/').append(c.getCurrentState().getBaseToughness());
        } catch (Throwable t) {
            Failures.fail("CheapCopy.fingerprint", t);
            sb.append("ERR:").append(t.getClass().getSimpleName());
        }
        return sb.toString();
    }

    /** Report a structural-vs-paper divergence. Deduped by card name so one card cannot bury others. */
    public static void compare(String cardName, String cheapFp, String paperFp) {
        if (cheapFp.equals(paperFp)) {
            return;
        }
        final long n = MISMATCH.incrementAndGet();
        if (SEEN.add(cardName)) {
            System.out.println("[cheapcopy] *** MISMATCH *** card=" + cardName
                    + "\n    structural: " + cheapFp
                    + "\n    paper     : " + paperFp
                    + "  (distinct=" + SEEN.size() + ", total=" + n + ")");
            System.out.flush();
        }
    }

    public static void rollup(String why) {
        System.out.println("[cheapcopy/" + why + "] structural=" + CHEAP.get()
                + " paper=" + PAPER.get()
                + " MISMATCHES=" + MISMATCH.get() + " distinct=" + SEEN.size());
        System.out.flush();
    }

    static {
        Runtime.getRuntime().addShutdownHook(new Thread(() -> rollup("shutdown")));
    }
}
