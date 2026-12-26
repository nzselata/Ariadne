package forge.azbridge;

/**
 * Resolution for the {@code -Daz.*} switches: one place that says what every switch defaults to.
 *
 * <h2>What a switch is for</h2>
 * A switch exists only while both of its arms are live: a launcher, a recorded pilot config or a documented
 * procedure runs each one. A change that ships is the code, not a default-on flag; when an arm is no longer run,
 * the arm and the switch are deleted, so an old launch line naming it fails instead of silently doing nothing.
 * The defaults are what the production pilot plays with, so a bare launch plays like production.
 *
 * <h2>Spelling</h2>
 * Off: {@code -Daz.x=0} (also {@code false}, {@code off}, {@code no}). On: {@code -Daz.x} or any other value,
 * INCLUDING an empty one.
 *
 * <p>*** NOT {@code Boolean.parseBoolean}. *** {@code parseBoolean("1")} is FALSE, so the obvious spelling silently
 * disables a switch the caller just asked for. Hence {@link #describe()}, which every entry point prints at startup:
 * the RESOLVED value of every switch, not the intended one.
 *
 * <p>EVERY boolean {@code -Daz.*} switch is read through {@link #on}, the audits, probes and traces included
 * (DIAGNOSTIC): one spelling for all of them. tests/test_one_boolean_parser.py refuses a raw boolean read elsewhere.
 *
 * <h2>Not listed here</h2>
 * Valued properties (paths, sizes, gaps, modes), read where they act.
 */
public final class AzFlags {


    /**
     * Audits, probes, traces, logs and stats: each does extra work and reports it, and none is a policy or speed
     * switch. All default off. describe() names them only when one is on, so a launch that sets none prints the
     * same line as before they were declared here.
     *
     * <p>*** TWO LIST FLAGS, NOT ONE PROPERTY EACH. *** A diagnostic is turned on by naming it in
     * {@code -Daz.audit=a,b} (a name ending in "audit" or "check") or {@code -Daz.trace=c,d} (every other one), never by
     * {@code -Daz.<name>}: a launch that spells it the old way, names one that is not here, or puts one in the wrong
     * list is refused at startup. They are not in AzKnown, so the registry holds the switches that change a run.
     */
    private static final String[] DIAGNOSTIC = {
        // the fight-table audit at every hit instead of every 20th (CombatSolver.XAUDIT)
        "solvermemoaudit",
        // traces with a fixed count or threshold (the first 50 lines; slowms 5 s; stuckframes 40 frames)
        "solverlog", "solverdecl", "mulllog", "fizzletrace", "slowms", "stuckframes", "sampler", "idhashprobe", "divlog",
        "gpuinvcheck", "lurememoaudit",
        // traces of one turn, named with it (cracktrace@7)
        "cracktrace", "solveroptturn",
        // traces of the turns named with them (spellprobe@6+8)
        "spellprobe",
        // traces of what matches the text named with them (tracenet:attack)
        "tracenet", "fidcause", "mstaticsdebug",
        // traces that write a file, <-Daz.tracedir>/<name>.tsv (tracePath)
        "aimlog", "deathprobeout", "decisiondigest", "dumpattacks", "gapcalib", "judgeeot", "jtcount", "precombatverify",
        "probeall", "solverdecllog", "solverdeclog", "solverdiag", "solverstats", "tapprobe", "trickreaddiag", "trickspots", "blufflog", "readprof", "readwhy",
        "trickreadlog", "attackreadlog", "attackreadcells", "unmappedlog", "untapprobe", "conftrace", "looptree", "creatureprobe", "precombatlog",
        "oppnetlog",
        // a trace that writes a directory, <-Daz.tracedir>/<name>/ (traceDirOf)
        "dumpgamelog",
        "gamelog", "tracedecisions", "tracecast", "diagattack", "decisionlog",
        "combatrollctl",       // rolls plain outcomes too and compares, never uses their values
        "combatrollaudit",     // every pruned attack pick re-checked against rolling every gated outcome
        "worldaudit",          // every read world cell also played from scratch with the trick in their catalogue
        "gpucheck",            // with gpu on, the CPU forward run on every board and the difference recorded
        "smokehints",          // ForgeHostSmoke: the human seat's hints computed every decision
        "smokehisto",          // ForgeHostSmoke: a heap histogram after each game and match
        "webdev",              // the play server writes each live game in Forge's game-state format (PlaySession)
        "dealrngtrace",        // every draw on a recorded game's generator before its opening hands, with its caller (Deal)
        "abilitycacheaudit",   // every cached ability list re-checked against a fresh one
        "aicacheaudit",        // every AiCache hit recomputed
        "altcostgateaudit",    // the alt-cost gate checked against the full walk
        "attackscansaudit",    // the can't-attack static scan run stock beside the maintained answer
        "attacktrace",         // each attack declaration's rules, picks and payoffs printed
        "autoforced",          // single-option windows logged (ExternalController.AUTO_FORCED)
        "banddupcount",        // block plans repeating an earlier plan's bands counted
        "beyondaudit",         // the turn-keyword (foretell, plot, mayhem) set checked against a walk
        "blocklegalaudit",     // every reused block-legality answer recomputed, draws compared
        "blockscansaudit",     // the can't-block static scan run stock beside the maintained answer
        "boardmemoaudit",      // every board-memo hit recomputed
        "branchlog",           // one line per branch rollout (Branch)
        "cardstateaudit",      // getCardState / findByView run the stock visit beside the id table
        "cardstatsaudit",      // every reused CardStats value recomputed
        "castindexaudit",      // the cast index checked against a walk of the zone
        "cheapcopyaudit",      // every cheap copy compared with a full copy
        "cleanupaudit",        // every built card checked after cleanup
        "combatindexaudit",    // the combat index checked against the scan
        "combatrollcauses",    // what sends a combat outcome to a rollout, tallied by cause
        "combatrolldiag",      // each rolled combatant recorded (CombatSolver.notePart)
        "combatrollnoise",     // every gated outcome rolled a second time under another seed, the difference recorded
        "copyaudit",           // a game copy compared with its source
        "dboardaudit",         // every maintained board answer compared with the walk (LoopBreak)
        "deathprobe",          // each creature's removal valued by the nets at each attack declaration
        "deltaswho",           // which delta kinds, and which setters, emit
        "dhostsaudit",         // the maintained ability hosts compared with the walk
        "digtrace",            // each dig the solver decides printed
        "catalogueaudit",      // every after-blocks option printed with the catalogue kinds of its ability (NetAgent)
        "failkinds",           // each failure site's count split by what failed (Failures)
        "dlegalaudit",         // every live legal-set answer compared with Forge's
        "domsigaudit",         // the dominance signature compared with the full test on every pair
        "dpayaudit",           // the payability chain run beside every maintained read
        "dtargetsaudit",       // every held target set compared with a fresh one
        "dzdiag",              // each game keeps every delta kind emitted and dropped, per card
        "encodeaudit",         // every kept encoder row compared with the full computation
        "encodesplit",         // each encode's parts timed (zones, scalars, library grid, edges and draws), live vs overlay (MEASUREMENT)
        "enumscopeaudit",      // the enumeration scope's shared values recomputed
        "epochaudit",          // the mutation epoch checked against a fingerprint run alongside
        "findbyidaudit",       // every indexed findById compared with the stock walk
        "fplog",               // every fingerprinted zone change logged as text
        "gpuprof",             // per-stage times of a GPU pass (runs without the captured graph)
        "holdtrace",           // one line per hold-plan event
        "incsbaaudit",         // an incremental state-based check that found nothing compared with the full check
        "incsourcesaudit",     // the maintained mana sources compared with a walk (ManaTable)
        "jointtrace",          // each spell swap the joint search makes logged, its gain split into card, cast and pair parts
        "judgeeotupkeep",      // with -Daz.trace=judgeeot: each candidate valued at our next upkeep
        "kwmemoaudit",         // every keyword-memo hit recomputed
        "landsinaudit",        // every lands-entered-this-turn answer compared with the walk
        "lazylibaudit",        // unbuilt library cards a sweep passed over that carry a live-able effect counted
        "leakprobe",           // bisects the static caches for retained games
        "legalaudit",          // every enumerated legal set compared with Forge's
        "liveguard",           // the stack that moves a card out of a guarded game printed
        "livememoaudit",       // every lasting-property memo hit recomputed, draws compared
        "lkiaudit",            // who writes and who reads last-known information, tallied (LkiAudit)
        "lkicacheaudit",       // every cached LKI copy fingerprinted and re-checked on each hit
        "lkilogaudit",         // Forge's battlefield list built beside every snapshot, answers compared (BfLog)
        "lkilogwho",           // which reader built each battlefield snapshot list
        "lkimissprobe",        // where the LKI cache's key loses hits
        "lkiprobe",            // what each LKI cache key would have bought; copies anyway
        "lkitally",            // every outermost LKI copy counts its caller
        "lkiviewaudit",        // the last-state view's snapshot taken too, differences counted
        "lkiwho",              // which Forge sites make per-card LKI copies, sampled
        "logdecisions",        // every decision window logged
        "loopsample",          // the loop finder's search thread sampled every millisecond
        "loopsnapcheck",       // every loop-finder snapshot copied again and its stamp checked
        "looptiming",          // per-window time breakdowns (PhaseHandler, LoopFinder)
        "looptrace",           // the loop finder's search traced
        "manacacheaudit",      // every mana-cache hit recomputed
        "manahallaudit",       // the maintained mana answers compared with a walk (ManaHall)
        "manastateaudit",      // the shared mana state compared with a fresh one
        "memowhere",           // where the combat memos' bypassed calls come from, sampled
        "milltrace",           // each library-to-graveyard move traced (GameAction)
        "modeprecheckaudit",   // the static-mode precheck checked against the full scan
        "movedcarriersaudit",  // the Moved sweep's carriers compared with the stock list
        "movedprobe",          // what the Moved sweep substitutes, counted
        "movedselfaudit",      // the Moved sweep's self-replacements compared with the stock list
        "mstaticsaudit",       // after every maintained drain, Forge's sweep runs and characteristics are compared
        "mtriggersaudit",      // the stock trigger walk run beside every reset, lists compared in order
        "mullvcheck",          // the mulligan head's input built both ways, the largest difference printed
        "noviewaudit",         // anything reading the view work we skip is reported
        "oppkeyaudit",         // every sparse opponent-estimate key hit recomputed
        "oppprecombattrace",   // the opponent's pre-combat search traced
        "pairmemoaudit",       // every block-pair memo hit recomputed
        "pairmemoprobe",       // which key component costs the block-pair memo its hits
        "planwalkaudit",       // every board the full mana-plan walk enumerates walked both ways
        "precombatrootaudit",  // the pre-combat search's root checked against the live declaration
        "precombattrace",      // every pre-combat search's values printed
        "presenceaudit",       // the maintained battlefield counts compared with a walk
        "probefizzle",         // a state probe reads out the fizzle check on every cast offered
        "propchainprobe",      // which property strings still walk the chain, counted
        "propfastaudit",       // the fast property table and the chain both run, disagreements counted
        "propstats",           // property-check counts
        "removalconstaudit",   // the stock removal choice computed too, disagreements counted
        "repcacheaudit",       // every replacement-list cache hit rebuilt and compared
        "repindexaudit",       // the replacement index compared with the full list
        "reptypeaudit",        // the full replacement scan run on every skip
        "respondtrace",        // the response search traced
        "sacacheaudit",        // every spell-ability list cache hit rebuilt and compared
        "savesaudit",          // the saves index compared with a walk
        "sbaorderaudit",       // the state-based check's battlefield order compared with stock
        "sbatokenaudit",       // the state-based check's token carriers compared with a stock walk
        "scanstats",           // ReplacementHandler's whole-game card sweeps counted, dumped periodically
        "selfharmlog",         // each target the self-harm filter drops logged with its rule
        "snapfixaudit",        // every skipped snapshot rebuild compared with a rebuild
        "solvercheck",         // every batched valuation checked against a plain forward
        "solveroptresp",       // with the OPT line: each response's value and source printed
        "staticcacheaudit",    // every static-ability list cache hit rebuilt and compared
        "staticdepsaudit",     // every sweep StaticDeps would skip run, the state it moved counted
        "staticgateaudit",     // the static gate taken and the real work done too, disagreements reported
        "staticsourcesaudit",  // the static-source carriers compared with the stock walk
        "statmodesaudit",      // the per-mode static lists compared with the full list filtered by mode
        "sweepcandaudit",      // the sweep's candidates compared with the stock walk
        "sweepcarriersaudit",  // the static sweep's carriers compared with the stock walk
        "sweepstats",          // what the Continuous sweep walks, and what a gate could skip
        "switchmemoaudit",     // every switch-memo hit recomputed
        "targetsearchtrace",   // every target option's value printed, per decision
        "threataudit",         // the maintained threat answers compared with a walk
        "treeaudit",           // a pre-combat root's filtered responses checked against each branch's own walk
        "touchcount",          // each game keeps the distinct card ids its deltas named
        "keptplantrace",       // every live payment question the judge answers (ExternalController.rankFor): its board,
                               // free set and where the plan came from
        "tricktrace",         // every trick set played on a copy traced, with its sources' tapped state, and every
                               // variable trick amount the combat model reads (CombatTricks.num)
        "trigcacheaudit",      // every trigger-list cache hit rebuilt and compared
        // trigclassaudit: modelled outcomes still rolled, rolled minus overlay recorded per class. *** IT STEERS. *** The
        // roll happens inside the search, its value is used and it spends the roll cap: games differ with it on.
        "trigclassaudit",
        "trigreqprobe",        // trigger requirement checks counted by card and mode
        "unseenmemoaudit",     // every unseen-pool memo hit recomputed
        "untaptrace",          // one line per untap-ramp plan event
        "visibleaudit",        // the maintained visible counts compared with a walk
        "walkcensus",          // each walk's visits counted by the scope that charged them
        "windowstats",         // decision-window counts and times
        "xexpandtrace",        // every X line priced printed with its value
        "zonecarraudit",       // a sampled zone read re-tests every member against its carrier lists
        "zonegateaudit",       // both hidden-zone sweeps run, differences reported
        "zoneindexaudit",      // the zone index compared with the zone
        "zoneposdebug",        // each card placed at a zone position printed
        "zoneviewsaudit",      // the zone views compared with a fresh stock build
    };

    /*
     * *** A LAUNCH THAT NAMES A PROPERTY NOTHING READS IS REFUSED. *** A removed switch, a typo or a property of
     * another build would otherwise run as if honoured: the run looks configured and is not. Every name the code reads
     * is in AzKnown (generated from the sources by tools/gen_az_registry.py; a test fails when it is stale). This runs
     * when AzFlags is first touched (after the tables above are built), which every entry point does first (it prints describe()).
     * An agent bundle's azagent.properties (AgentConfig) is loaded into the System properties first, so its names
     * are checked like the launch line's.
     */
    static {
        AgentConfig.load();
        final java.util.List<String> unknown = new java.util.ArrayList<>();
        for (final String k : System.getProperties().stringPropertyNames()) {
            if (k.startsWith("az.") && !AzKnown.NAMES.contains(k.substring(3))
                    && !java.util.Arrays.asList(DIAGNOSTIC).contains(k.substring(3))) {
                unknown.add("-D" + k + (Job.known(k) ? " (a job setting: it belongs in the -Daz.run file)" : ""));
            }
        }
        final java.util.List<String> old = new java.util.ArrayList<>();
        for (final String n : DIAGNOSTIC) {
            if (System.getProperty("az." + n) != null) {
                old.add("-Daz." + n + " (now -Daz." + diagList(n) + "=" + n + ")");
            }
        }
        if (!old.isEmpty()) {
            throw new IllegalArgumentException("diagnostics are named in -Daz.audit / -Daz.trace lists, not one property "
                    + "each: " + old);
        }
        for (final String list : new String[]{"audit", "trace"}) {
            for (final String n : diagSet(list)) {
                if (!java.util.Arrays.asList(DIAGNOSTIC).contains(n)) {
                    throw new IllegalArgumentException("-Daz." + list + " names " + n + ", which is no diagnostic");
                }
                if (!diagList(n).equals(list)) {
                    throw new IllegalArgumentException("-Daz." + list + " names " + n + ": it belongs in -Daz." + diagList(n));
                }
            }
        }
        if (!unknown.isEmpty()) {
            java.util.Collections.sort(unknown);
            throw new IllegalArgumentException("launch names -Daz properties no code reads: " + unknown
                    + " -- a removed switch or a typo. Delete them from the launch line; a property this build should"
                    + " read must be read in the code (then rerun tools/gen_az_registry.py).");
        }
    }

    private AzFlags() {
    }

    /**
     * Whether diagnostic {@code name} is named in its list (-Daz.audit or -Daz.trace). Every other setting is the run
     * file's (Job); a name declared nowhere throws rather than quietly answering false.
     */
    public static boolean on(String name) {
        if (!java.util.Arrays.asList(DIAGNOSTIC).contains(name)) {
            throw new IllegalArgumentException("az." + name + " is no diagnostic: a run setting is read through Job, and "
                    + "a diagnostic is declared in AzFlags.DIAGNOSTIC");
        }
        return diagSet(diagList(name)).contains(name);
    }

    /**
     * *** A DIAGNOSTIC THAT WRITES A FILE IS NAMED, NOT GIVEN A PATH. *** Its file is {@code <-Daz.tracedir>/<name>.tsv}
     * when {@code name} is in -Daz.trace, else "" (off): one directory for every trace a run writes, and no property per
     * output. -Daz.tracedir must be an absolute directory (the JVM runs in the Forge home) and is required once a trace
     * that writes is named.
     */
    public static String tracePath(String name) {
        return on(name) ? traceDir().resolve(name + ".tsv").toString() : "";
    }

    /** {@link #tracePath}, or null when the diagnostic is off (for readers that test for null). */
    public static String tracePathOrNull(String name) {
        final String p = tracePath(name);
        return p.isEmpty() ? null : p;
    }

    /** The turn a turn trace prints, named with it: {@code -Daz.trace=cracktrace@7}. */
    public static int traceTurn(String name) {
        return Integer.parseInt(traceArg(name, '@', "cracktrace@7").trim());
    }

    /**
     * *** NO SCREEN SHOWS THIS JVM'S GAMES *** unless our agent runs inside Forge's own app (-Daz.agent). Headless, the
     * UI's views are never built: the combat view (Game.AZ_NO_COMBAT_VIEW; no rules or AI class reads CombatView, and
     * each hypothetical combat rebuilt it over every attacker), the keyword display (HeadlessView.SUPPRESS_KEYWORDS),
     * each player's zone lists (HeadlessView.NO_ZONE_VIEW) and the trackers' object lookups (Tracker). A screen draws
     * from all four, and none is read by a rule or by the agent.
     */
    public static boolean headless() {
        return !Job.flag("agent");
    }

    /** The turns a many-turn trace prints, named with it and joined by '+': {@code -Daz.trace=spellprobe@6+8}. */
    public static java.util.Set<Integer> traceTurns(String name) {
        final java.util.Set<Integer> out = new java.util.TreeSet<>();
        for (String t : traceArg(name, '@', "spellprobe@6+8").split("\\+")) {
            out.add(Integer.parseInt(t.trim()));
        }
        return out;
    }

    /**
     * The text a text-filtered trace matches, named with it: {@code -Daz.trace=tracenet:attack}. '_' stands for a space
     * (a launch line splits on whitespace), and the list's ',' cannot appear in it.
     */
    public static String traceText(String name) {
        return traceArg(name, ':', "tracenet:attack").replace('_', ' ');
    }

    /** The argument after {@code sep} of trace {@code name} in -Daz.trace; refused when the trace is named without one. */
    private static String traceArg(String name, char sep, String example) {
        final String a = TRACE_ARGS.get(name);
        if (a == null || a.isEmpty() || a.charAt(0) != sep || a.length() == 1) {
            throw new IllegalArgumentException("-Daz.trace names " + name + " without its argument: write it as " + example);
        }
        return a.substring(1);
    }

    /** A diagnostic that writes many files: its directory {@code <-Daz.tracedir>/<name>/}, created, or "" when off. */
    public static String traceDirOf(String name) {
        if (!on(name)) {
            return "";
        }
        final java.nio.file.Path d = traceDir().resolve(name);
        try {
            java.nio.file.Files.createDirectories(d);
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        return d.toString();
    }

    private static java.nio.file.Path traceDir() {
        final String dir = System.getProperty("az.tracedir", "");
        if (dir.isEmpty() || !java.nio.file.Paths.get(dir).isAbsolute()) {
            throw new IllegalArgumentException("a trace that writes a file is named in -Daz.trace: name its directory with "
                    + "an absolute -Daz.tracedir");
        }
        final java.nio.file.Path d = java.nio.file.Paths.get(dir);
        try {
            java.nio.file.Files.createDirectories(d);
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        return d;
    }

    /** Which list flag a diagnostic is named in: "audit" for an audit or check, "trace" for any other. */
    static String diagList(String name) {
        return name.endsWith("audit") || name.endsWith("check") ? "audit" : "trace";
    }

    /**
     * The names a list flag holds (-Daz.audit or -Daz.trace: comma-separated, blanks ignored). A trace entry may carry
     * its argument after ':' (a text) or '@' (turns); the name is what is before it.
     */
    private static java.util.Set<String> diagSet(String list) {
        final java.util.Set<String> out = new java.util.LinkedHashSet<>();
        final String v = "audit".equals(list) ? System.getProperty("az.audit", "") : System.getProperty("az.trace", "");
        for (final String s : v.split(",")) {
            if (!s.isBlank()) {
                out.add(entryName(s.trim()));
            }
        }
        return out;
    }

    private static String entryName(String entry) {
        int k = entry.length();
        for (char c : new char[]{':', '@'}) {
            final int i = entry.indexOf(c);
            if (i >= 0) {
                k = Math.min(k, i);
            }
        }
        return entry.substring(0, k);
    }

    /** Each -Daz.trace entry's argument (":text" or "@turns", with its separator), by name; "" for a bare name. */
    private static final java.util.Map<String, String> TRACE_ARGS = traceArgs();

    private static java.util.Map<String, String> traceArgs() {
        final java.util.Map<String, String> out = new java.util.HashMap<>();
        for (final String s : System.getProperty("az.trace", "").split(",")) {
            if (!s.isBlank()) {
                final String e = s.trim();
                final String n = entryName(e);
                out.put(n, e.substring(n.length()));
            }
        }
        return out;
    }

    /** The run file's settings and the diagnostics that are on: what this JVM resolved, printed at startup. */
    public static String describe() {
        final StringBuilder sb = new StringBuilder(Job.describe());
        final StringBuilder diag = new StringBuilder();
        for (final String s : DIAGNOSTIC) {
            if (on(s)) {
                diag.append(' ').append(s);
            }
        }
        if (diag.length() > 0) {
            sb.append(" | diagnostics on:").append(diag);
        }
        return sb.toString();
    }
}
