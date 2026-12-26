package forge.azbridge;

import java.util.List;

/**
 * Indirection over {@code ExternalController.waitForChoice} so ExternalCombatHelper and
 * ExternalScryHelper can drive a sequence of choices without depending on ExternalController
 * directly -- keeps the combat/scry decision loops reusable and independently readable.
 */
@FunctionalInterface
interface ExternalChoiceWaiter {
    int wait(String type, String prompt, List<ExternalDecisionOption> options);
}
