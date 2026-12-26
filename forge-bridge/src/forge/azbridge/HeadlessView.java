package forge.azbridge;

/**
 * What a process with no GUI does with Forge's view state. {@code CardView$CardStateView.updateAbilityText} renders a
 * card's full rules text into a display string every time the view state is refreshed, and search copies the whole game
 * constantly. Skipping it is NOT safe: the engine reads view text (SpellAbility.setStackDescription via
 * CardView.getText, and GameSnapshot matches stack abilities by the resulting description), and a skipped value reads
 * as the literal "null". What is done instead is LAZY rendering inside an LKI snapshot ({@link #LKI_DEPTH}), which is
 * exact because a snapshot does not change between refresh and read.
 */
public final class HeadlessView {



    /**
     * Above 0 while an LKI snapshot is being built (CardCopyService.azGetLKICopy), where most refreshes happen: there the
     * view text is always rendered lazily. Lazy rendering is exact only if the card does not change
     * between refresh and read, which a snapshot does not.
     */
    public static final ThreadLocal<int[]> LKI_DEPTH = ThreadLocal.withInitial(() -> new int[1]);

    /**
     * Headless (AzFlags.headless): skip the DISPLAY half of CardView.updateKeywords, keeping
     * {@code c.updateKeywordsCache(state)} which is engine state. A measurable share of game CPU, most of it
     * {@code updateManaColorBG} rebuilding an FCollection to choose a card's art background colour.
     */
    public static final boolean SUPPRESS_KEYWORDS = AzFlags.headless();


    /**
     * Headless: PlayerZone.onChanged ends in Player.updateZoneForView, which rebuilds the player's view of the
     * zone (and the flashback list from every zone) on every card that enters or leaves it. Only the UI reads PlayerView,
     * so a headless run skips it.
     */
    public static final boolean NO_ZONE_VIEW = AzFlags.headless();

    /**
     * Player.updateFlashbackForView for every player: headless, the view's flashback list (a scan of every
     * external zone per player) is skipped, but the zone event it fires still fires, in the same order -- the bridge's
     * own listeners (IncStatics) read it.
     */
    public static void updateFlashbackForView(final forge.game.Game game) {
        if (!NO_ZONE_VIEW) {
            game.getPlayers().forEach(forge.game.player.Player::updateFlashbackForView);
            return;
        }
        for (final forge.game.player.Player p : game.getPlayers()) {
            game.fireEvent(new forge.game.event.GameEventZone(forge.game.zone.ZoneType.Flashback, p,
                    forge.game.event.EventValueChangeType.Added, null));
        }
    }

    /** -Daz.noviewaudit: shout if anything READS what we stopped writing. */
    public static final boolean AUDIT = AzFlags.on("noviewaudit");

    private static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> KW_READS =
            new java.util.concurrent.ConcurrentHashMap<>();
    private static final java.util.Set<String> KW_STACKED =
            java.util.concurrent.ConcurrentHashMap.newKeySet();

    /**
     * Called from every getter whose writer a headless run suppresses.
     *
     * <p>This exists because the analogous claim for AbilityText -- "the bridge never reads
     * CardView" -- was true and still wrong: the ENGINE read it, from
     * {@code SpellAbility.setStackDescription} inside {@code Spell.<init>}, and grep over our own
     * source could never have seen that. So the probe ships WITH the suppression, not after it.
     */
    public static void noteKwRead(String what) {
        if (!SUPPRESS_KEYWORDS) {
            return;
        }
        KW_READS.computeIfAbsent(what, k -> new java.util.concurrent.atomic.AtomicLong())
                .incrementAndGet();
        if (AUDIT && KW_STACKED.add(what)) {
            System.out.println("[noviewkw] *** SOMETHING READ " + what + " *** stack follows:");
            new Throwable(what + " read while suppressed").printStackTrace(System.out);
            System.out.flush();
        }
    }

    public static String kwReadSummary() {
        if (KW_READS.isEmpty()) {
            return "none";
        }
        final StringBuilder sb = new StringBuilder();
        KW_READS.forEach((k, v) -> sb.append(k).append('=').append(v.get()).append(' '));
        return sb.toString().trim();
    }




    static {
        if (SUPPRESS_KEYWORDS) {
            Runtime.getRuntime().addShutdownHook(new Thread(() ->
                    System.out.println("[headlessview/shutdown] suppressed-keyword reads: " + kwReadSummary())));
        }
    }

    private HeadlessView() {
    }
}
