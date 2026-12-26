package forge.azbridge;

import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Where a platform with no JVM command line -- Forge's Android app -- gets its run file: the {@code azagent.properties}
 * in Forge's user folder, read into {@link Job} when no {@code -Daz.run} is named. A desktop launch names the bundle's
 * azagent.properties as its run file directly ({@code -Daz.run}); either way {@code ${bundle}} in a value stands for the
 * file's own folder, so an agent bundle (tools/agent_bundle.py) can be copied anywhere as one directory.
 *
 * <p>*** NEVER TOUCHES FORGE BEFORE FORGE'S GUI EXISTS. *** Finding the user folder means reading ForgeConstants, whose
 * static initialiser needs the GUI interface; AzFlags can load before it is set (JvmCheck is the first thing an entry
 * point runs), and a ForgeConstants that failed to initialise stays broken for the life of the JVM. So the lookup waits
 * until GuiBase has an interface, and an early call simply tries again at the next.
 */
public final class AgentConfig {

    private static volatile boolean done;

    private AgentConfig() {
    }

    static synchronized void load() {
        if (done) {
            return;
        }
        if (!System.getProperty("az.run", "").isEmpty()) {
            done = true;               // the run file is Job's, read when Job loads
            return;
        }
        if (forge.gui.GuiBase.getInterface() == null) {
            return;   // too early to ask Forge where its user folder is; the next call retries
        }
        final String userDir = forge.localinstance.properties.ForgeConstants.USER_DIR;
        done = true;
        if (userDir == null) {
            return;
        }
        final Path file = Path.of(userDir, "azagent.properties");
        if (Files.isRegularFile(file)) {
            Job.load(file, false);
            System.out.println("[agent] run settings from " + file);
        }
    }
}
