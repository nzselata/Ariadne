package forge.azbridge.web;

import forge.azbridge.Job;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Do people beat our agent? A web server where invited testers draft against our drafters and play our pilot from a
 * browser, so no weights or code ever leave this machine.
 *
 * <p>The agent is an AGENT BUNDLE (tools/agent_bundle.py), loaded exactly as the packaged desktop app loads it
 * ({@code -Daz.propsfile}); the event is Forge's own draft and match flow ({@link PlaySession}). The server listens on
 * the loopback interface only; a tunnel (ngrok, Cloudflare) is what exposes it.
 *
 * <pre>
 *   -Daz.port=8765          the port, on 127.0.0.1
 *   -Daz.webroot=DIR        the page (index.html, app.js, style.css)
 *   -Daz.playdir=DIR        one folder per session, each holding its log.jsonl
 *   -Daz.invites=FILE       one invite code per line; "alias SHA256 CODE" lets a retired code (by its sha256) log in
 *                           as CODE. No names: the server never holds who a tester is, only random codes.
 *   -Daz.maxsessions=N      sessions with a running event at once
 * </pre>
 *
 * <p>SELF-SERVE CODES: {@code /api/code} gives a new random code to anyone who reports an Arena rank, until the
 * server has given {@code maxselfcodes} of them ({@code <playdir>/server.properties}; absent or 0 = closed). The code
 * goes into the invite file and, with the ranks, into {@code <playdir>/codes.jsonl}; codes given by hand are not
 * counted. Two limits bound a script that bypasses the page: one code per network per UTC day (an address is held
 * only in memory, salted and hashed, never written) and {@code selfcodesperhour} codes per hour in all.
 *
 * <p>CONSENT GATE: a code plays nothing until its tester has agreed to the statement in {@code webui/consent.html}.
 * A login of a code with no agreement on record gets a token that can only agree ({@code /api/consent}); the
 * agreement goes into {@code <playdir>/consent.jsonl} (the code, the sha256 of the statement it saw, whether earlier
 * games are left out), flushed, before any event of the code is opened or shown.
 *
 * Launch it through tools/play_vs_agent.ps1 -Web, never by hand.
 */
public final class PlayServer {

    private static final int PORT = Job.i("port", 8765);
    /** The launch default for sessions with a running event at once; server.properties overrides it (maxSessions). */
    private static final int MAX_SESSIONS_DEFAULT = Job.i("maxsessions", 4);

    /**
     * Sessions with a running event at once: {@code maxsessions} in {@code <playdir>/server.properties} when present,
     * else the launch default. Read at every login, like the invite list, so the limit changes without a restart
     * (the JVM's memory cap cannot: it is fixed when the JVM starts).
     */
    private static int maxSessions() {
        return serverInt("maxsessions", MAX_SESSIONS_DEFAULT);
    }

    /** An integer from {@code <playdir>/server.properties}, else {@code dflt}: read at every call, so no restart. */
    private static int serverInt(String key, int dflt) {
        final Path f = playdir.resolve("server.properties");
        if (Files.isRegularFile(f)) {
            final java.util.Properties p = new java.util.Properties();
            try (java.io.Reader r = Files.newBufferedReader(f, StandardCharsets.UTF_8)) {
                p.load(r);
                final String v = p.getProperty(key, "").strip();
                if (!v.isEmpty()) {
                    return Integer.parseInt(v);
                }
            } catch (IOException | NumberFormatException e) {
                System.out.println("[playtest] unreadable " + f + " (" + e + "): using " + key + "=" + dflt);
            }
        }
        return dflt;
    }

    /**
     * The Arena ranks a code request may report; "None" is a tester who does not play that ladder, "Declined" one who
     * would rather not say. Declining must stay possible: a code may not be conditional on answering a question.
     */
    static final List<String> RANKS = List.of("Bronze", "Silver", "Gold", "Platinum", "Diamond", "Mythic", "None",
            "Declined");
    /** Self-serve codes given so far: the "code" rows of codes.jsonl at start, plus every one given since. */
    private static int selfCodes;
    private static PlayLog codeLog;
    /** When each code of the last hour was given (epoch ms), for selfcodesperhour. */
    private static final java.util.ArrayDeque<Long> RECENT_CODES = new java.util.ArrayDeque<>();
    /**
     * The UTC day each network last got a code, keyed by a salted hash of its address. Memory only: the consent
     * statement promises the site stores no IP address, and the salt dies with the process.
     */
    private static final Map<String, Long> CODE_DAY = new ConcurrentHashMap<>();
    private static final java.security.SecureRandom CODE_RNG = new java.security.SecureRandom();
    private static final byte[] ADDRESS_SALT = randomBytes(16);

    private static byte[] randomBytes(int n) {
        final byte[] b = new byte[n];
        CODE_RNG.nextBytes(b);
        return b;
    }
    private static final Object CODE_LOCK = new Object();
    private static final long POLL_MS = 25_000;

    private static Path webroot;
    private static Path playdir;
    private static Path invites;
    /**
     * Every event of a code in event order, by the code's folder name (folderFor); the code's browser token (one
     * browser per tester); and the event each token is showing. A tester may run several events at once -- each is
     * its own PlaySession and thread -- and the token only chooses which of them the browser shows, so switching
     * never stops one.
     */
    private static final Map<String, List<PlaySession>> BY_CODE = new ConcurrentHashMap<>();
    private static final Map<String, String> TOKEN_OF = new ConcurrentHashMap<>();
    private static final Map<String, PlaySession> BY_TOKEN = new ConcurrentHashMap<>();
    private static String settings = "";
    /** Codes whose tester agreed to the consent statement, read from consent.jsonl at start and added to on agreement. */
    private static final java.util.Set<String> CONSENTED = ConcurrentHashMap.newKeySet();
    /** A pending login's token and its code and browser: the token can only agree to the statement, it shows no event. */
    private static final Map<String, String[]> PENDING = new ConcurrentHashMap<>();
    private static PlayLog consentLog;
    /** What code and which nets this server runs ({@link #buildRecord}), written into every event it opens or resumes. */
    private static String build = "{}";

    private PlayServer() {
    }

    public static void main(String[] args) throws Exception {
        webroot = Path.of(required("webroot", forge.azbridge.Job.str("webroot", ""))).toAbsolutePath();
        playdir = Path.of(required("playdir", forge.azbridge.Job.str("playdir", ""))).toAbsolutePath();
        invites = Path.of(required("invites", forge.azbridge.Job.str("invites", ""))).toAbsolutePath();
        Files.createDirectories(playdir);
        // ForgeHost's class initialisation loads the bundle's settings (AgentConfig); it must precede Forge itself
        Class.forName("forge.azbridge.ForgeHost");
        if (!forge.azbridge.ForgeHost.ON) {
            throw new IllegalStateException("-Daz.agent=1 is not set: the bot seats would be Forge's AI, not ours");
        }
        forge.azbridge.ForgeRuntime.bootstrap();
        silence();
        settings = resolvedSettings();
        build = buildRecord();
        System.out.println("PLAY SERVER build: " + build);
        images = new ImageCache(playdir.resolve("img_cache"), FORGE_PICS);
        // every card of the drafted sets into the image cache, in the background
        images.warm(java.util.Arrays.stream(Job.str("cardsets", "").split(","))
                .map(String::trim).filter(x -> !x.isEmpty()).toList());
        System.out.println("PLAY SERVER settings: " + settings);
        final Path consentFile = playdir.resolve("consent.jsonl");
        for (Map<String, Object> e : PlayLog.read(consentFile)) {
            if ("consent".equals(Json.str(e, "type", "")) && "true".equals(Json.str(e, "agree", ""))) {
                CONSENTED.add(Json.str(e, "code", ""));
            }
        }
        consentLog = new PlayLog(consentFile);
        final Path codeFile = playdir.resolve("codes.jsonl");
        for (Map<String, Object> e : PlayLog.read(codeFile)) {
            if ("code".equals(Json.str(e, "type", ""))) {
                selfCodes++;
            }
        }
        codeLog = new PlayLog(codeFile);
        System.out.println("PLAY SERVER self-serve codes: " + selfCodes + " given, maxselfcodes "
                + serverInt("maxselfcodes", 0) + ", selfcodesperhour " + serverInt("selfcodesperhour", 30));
        System.out.println("PLAY SERVER consent: " + CONSENTED.size() + " code(s) agreed; statement sha256 "
                + consentVersion());
        resumeSessions();
        final java.util.concurrent.ScheduledExecutorService sweeper =
                java.util.concurrent.Executors.newSingleThreadScheduledExecutor(r -> {
                    final Thread t = new Thread(r, "playtest-idle-sweep");
                    t.setDaemon(true);
                    return t;
                });
        sweeper.scheduleWithFixedDelay(() -> {
            try {
                sweepIdle();
            } catch (RuntimeException e) {
                System.out.println("[playtest] idle sweep failed: " + e);
            }
        }, 1, 1, java.util.concurrent.TimeUnit.MINUTES);

        final HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", PORT), 64);
        server.setExecutor(java.util.concurrent.Executors.newCachedThreadPool(r -> {
            final Thread t = new Thread(r, "playtest-http");
            t.setDaemon(true);
            return t;
        }));
        server.createContext("/api/login", ex -> handle(ex, PlayServer::login));
        server.createContext("/api/consent", ex -> handle(ex, PlayServer::consent));
        server.createContext("/api/code", ex -> handle(ex, PlayServer::code));
        server.createContext("/api/state", ex -> handle(ex, PlayServer::state));
        server.createContext("/api/act", ex -> handle(ex, PlayServer::act));
        server.createContext("/img", PlayServer::image);
        server.createContext("/", PlayServer::staticFile);
        server.start();
        System.out.println("PLAY SERVER listening on http://127.0.0.1:" + PORT + "/ (webroot " + webroot + ", sessions "
                + playdir + ")");
        Thread.currentThread().join();
    }

    /**
     * Forge's match code starts its match music and plays card sounds through the desktop GUI layer whether or not a
     * window exists, so a headless server would play them on this machine's speakers. Switched off in memory only
     * (never saved), so no preferences file changes. A player name is set for the same reason: with none saved,
     * Forge's first match opens a "what is your name" dialog, which a headless server cannot show. And "select from
     * card displays" is off: with it on, Forge's desktop asks scry and similar arrangements by showing the whole
     * library with a few cards movable; off, it asks as its other front ends do (which go to the bottom, then the
     * order on top), with only the cards in question.
     */
    static void silence() {
        final forge.localinstance.properties.ForgePreferences prefs = forge.model.FModel.getPreferences();
        prefs.setPref(forge.localinstance.properties.ForgePreferences.FPref.UI_ENABLE_MUSIC, false);
        prefs.setPref(forge.localinstance.properties.ForgePreferences.FPref.UI_ENABLE_SOUNDS, false);
        prefs.setPref(forge.localinstance.properties.ForgePreferences.FPref.UI_SELECT_FROM_CARD_DISPLAYS, false);
        if (prefs.getPref(forge.localinstance.properties.ForgePreferences.FPref.PLAYER_NAME).isBlank()) {
            prefs.setPref(forge.localinstance.properties.ForgePreferences.FPref.PLAYER_NAME, "Player");
        }
    }

    private static String required(String key, String v) {
        if (v.isBlank()) {
            throw new IllegalStateException("the run file's " + key + " is required");
        }
        return v;
    }

    /** Every az.* setting this JVM resolved (the bundle's file and the command line), for each session's header. */
    /**
     * Which code and which nets played: the package's git commit and uncommitted paths (from its manifest,
     * -Daz.buildmanifest), the sha256 of the jar this class was loaded from, and the sha256 of every file an az.*
     * setting names (the nets, the bundle's properties, the encoder layout...). Hashed, not named, because every
     * deploy installs its nets at the same paths: a log that held only the paths could not tell two pilots apart.
     * The invite file is left out; it changes whenever a code is added and plays no part in a game.
     */
    private static String buildRecord() throws IOException {
        final Json.W w = new Json.W().obj();
        final String mf = Job.str("buildmanifest", "");
        if (!mf.isEmpty() && Files.isRegularFile(Path.of(mf))) {
            final Map<String, Object> m = Json.obj(Files.readString(Path.of(mf), StandardCharsets.UTF_8));
            w.kv("git_head", Json.str(m, "git_head", "")).kv("packed", Json.str(m, "packed", ""));
            w.key("uncommitted").arr();
            final List<Object> dirty = Json.list(m, "uncommitted");
            if (dirty != null) {
                for (Object x : dirty) {
                    w.str(String.valueOf(x));
                }
            }
            w.endArr();
        } else {
            w.kv("git_head", "").kv("manifest", "none (not a packaged server)");
        }
        try {
            final Path jar = Path.of(PlayServer.class.getProtectionDomain().getCodeSource().getLocation().toURI());
            w.kv("app", jar.toString()).kv("app_sha256", Files.isRegularFile(jar) ? sha256(jar) : "");
        } catch (java.net.URISyntaxException | SecurityException | NullPointerException e) {
            w.kv("app", "unknown: " + e);
        }
        w.key("files").obj();
        // every setting of the run (its file's and the command line's): a file by its digest, a pilot or stack directory
        // by its manifest's (pilot.json, stack.json: each lists every file it holds by digest)
        final java.util.TreeMap<String, String> settings = new java.util.TreeMap<>();
        for (var en : System.getProperties().entrySet()) {
            if (en.getKey().toString().startsWith("az.")) {
                settings.put(en.getKey().toString(), en.getValue().toString());
            }
        }
        for (String e : forge.azbridge.Job.entries()) {
            settings.put(e.substring(0, e.indexOf('=')), e.substring(e.indexOf('=') + 1));
        }
        settings.remove(String.format("az.%s", "invites"));
        for (var en : settings.entrySet()) {
            try {
                final Path p = Path.of(en.getValue());
                if (p.isAbsolute() && Files.isRegularFile(p)) {
                    w.kv(en.getKey(), sha256(p));
                }
                for (String man : new String[]{"pilot.json", "stack.json"}) {
                    if (p.isAbsolute() && Files.isRegularFile(p.resolve(man))) {
                        w.kv(en.getKey() + "/" + man, sha256(p.resolve(man)));
                    }
                }
            } catch (java.nio.file.InvalidPathException ignored) {
                // a setting that is not a path names no file
            }
        }
        return w.endObj().endObj().toString();
    }

    private static String sha256(byte[] b) {
        try {
            return java.util.HexFormat.of().formatHex(java.security.MessageDigest.getInstance("SHA-256").digest(b));
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static String sha256(Path p) throws IOException {
        try {
            final java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            try (var in = Files.newInputStream(p)) {
                final byte[] buf = new byte[1 << 16];
                for (int n; (n = in.read(buf)) > 0; ) {
                    md.update(buf, 0, n);
                }
            }
            return java.util.HexFormat.of().formatHex(md.digest());
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /**
     * The server's build into an event's log. Written when the event is created and again each time a restarted
     * server resumes it, so every game in the log was played by the build of the last "build" line above it.
     */
    private static void logBuild(PlaySession s) {
        s.log.event("build", w -> w.key("build").raw(build));
    }

    private static String resolvedSettings() {
        final Json.W w = new Json.W().obj();
        new java.util.TreeMap<>(System.getProperties()).forEach((k, v) -> {
            if (k.toString().startsWith("az.")) {
                w.kv(k.toString(), v.toString());
            }
        });
        return w.endObj().toString();
    }

    // ------------------------------------------------------------------ sessions

    /**
     * The code a typed code logs in as, or null when it is not valid. Read at every login, so codes can be added while
     * the server runs. A line is a code (anything after it is ignored: the file holds no names), or
     * {@code alias SHA256 CODE}: a retired code, stored only as its sha256 because it may spell a name, logs in as CODE.
     */
    private static String resolveInvite(String typed) throws IOException {
        if (typed.isEmpty() || !Files.exists(invites)) {
            return null;
        }
        final java.util.Set<String> codes = new java.util.HashSet<>();
        final Map<String, String> aliases = new java.util.HashMap<>();
        for (String line : Files.readAllLines(invites, StandardCharsets.UTF_8)) {
            final String s = line.strip();
            if (s.isEmpty() || s.startsWith("#")) {
                continue;
            }
            final String[] f = s.split("\\s+");
            if (f[0].equals("alias") && f.length >= 3) {
                aliases.put(f[1].toLowerCase(java.util.Locale.ROOT), f[2]);
            } else {
                codes.add(f[0]);
            }
        }
        if (codes.contains(typed)) {
            return typed;
        }
        final String to = aliases.get(sha256(typed.getBytes(StandardCharsets.UTF_8)));
        return to != null && codes.contains(to) ? to : null;
    }

    private static String folderFor(String code) {
        return code.replaceAll("[^A-Za-z0-9_-]", "_");
    }

    /**
     * The folder of a code's n-th event (from 1): the code's own folder for the first, "<code>.e<n>" after it. A code
     * plays as many events as its tester likes, each in its own folder and log, because a log is replayed as ONE event
     * on a restart. '.' never appears in folderFor's output, so no code's first folder is another code's later one.
     */
    static String eventFolder(String id, int n) {
        return n <= 1 ? id : id + ".e" + n;
    }

    /** How many events a code has begun: its event folders are numbered without gaps. */
    private static int eventsOnDisk(String id) {
        int n = 0;
        while (Files.isDirectory(playdir.resolve(eventFolder(id, n + 1)))) {
            n++;
        }
        return n;
    }

    /** A code's event number from its folder name: the code's own folder is its first event. */
    private static int eventNumberOf(String folder) {
        final int dot = folder.lastIndexOf(".e");
        if (dot < 0) {
            return 1;
        }
        try {
            return Integer.parseInt(folder.substring(dot + 2));
        } catch (NumberFormatException e) {
            return 1;
        }
    }

    private static PlaySession open(String code, long seed, String folder) throws IOException {
        final List<PlaySession> events = BY_CODE.computeIfAbsent(folderFor(code),
                k -> new java.util.concurrent.CopyOnWriteArrayList<>());
        final PlaySession s = new PlaySession(folder, code, playdir.resolve(folder), seed);
        s.eventNo = eventNumberOf(folder);
        s.siblings = events;
        events.add(s);
        return s;
    }

    private static long running() {
        return BY_CODE.values().stream().flatMap(List::stream)
                .filter(x -> x.phase != PlaySession.Phase.DONE && !x.failed && !x.dormant).count();
    }

    /** Minutes without any request from its tester after which a live event is unloaded: {@code idleminutes} in
     *  server.properties, read at every sweep like maxsessions; 0 never unloads. */
    private static long idleMinutes() {
        final Path f = playdir.resolve("server.properties");
        if (Files.isRegularFile(f)) {
            final java.util.Properties p = new java.util.Properties();
            try (java.io.Reader r = Files.newBufferedReader(f, StandardCharsets.UTF_8)) {
                p.load(r);
                final String v = p.getProperty("idleminutes", "").strip();
                if (!v.isEmpty()) {
                    return Long.parseLong(v);
                }
            } catch (IOException | NumberFormatException e) {
                System.out.println("[playtest] unreadable " + f + " (" + e + "): using idleminutes=" + IDLE_MINUTES_DEFAULT);
            }
        }
        return IDLE_MINUTES_DEFAULT;
    }

    private static final long IDLE_MINUTES_DEFAULT = 120;

    /**
     * *** AN IDLE EVENT IS UNLOADED, NOT KEPT RUNNING. *** A tester who leaves mid-event (a closed tab, a sleeping
     * computer: no request at all, where an open page polls) would otherwise hold a draft or game in memory and a place
     * under the session cap until the server restarted. Unloaded, it is resumed from its log when its tester returns
     * ({@link #wake}), as a restart resumes it.
     */
    private static void sweepIdle() {
        final long idle = idleMinutes();
        if (idle <= 0) {
            return;
        }
        final long cutoff = System.currentTimeMillis() - idle * 60_000L;
        for (List<PlaySession> evs : BY_CODE.values()) {
            for (PlaySession s : evs) {
                if (!s.dormant && !s.failed && s.phase != PlaySession.Phase.DONE && s.lastSeen < cutoff) {
                    s.unload();
                    System.out.println("PLAY SERVER unloaded idle event " + s.id);
                }
            }
        }
    }

    /**
     * A dormant event resumed from its log, as a restarted server resumes one, in the same place in its code's list,
     * and every browser showing it moved to the resumed one. Counts against the session cap like a new event.
     */
    private static synchronized PlaySession wake(PlaySession old) throws IOException {
        if (!old.dormant) {
            return old;
        }
        for (PlaySession e : old.siblings) {
            if (e != old && e.id.equals(old.id) && !e.dormant) {
                return e;                   // already woken by another request
            }
        }
        if (running() >= maxSessions()) {
            throw new IllegalArgumentException("the server is full right now; please try again later");
        }
        final var events = PlayLog.read(playdir.resolve(old.id).resolve("log.jsonl"));
        final PlaySession s = new PlaySession(old.id, old.code, playdir.resolve(old.id), old.seed);
        s.eventNo = old.eventNo;
        s.siblings = old.siblings;
        final int at = old.siblings.indexOf(old);
        if (at >= 0) {
            old.siblings.set(at, s);
        } else {
            old.siblings.add(s);
        }
        for (Map.Entry<String, PlaySession> e : BY_TOKEN.entrySet()) {
            if (e.getValue() == old) {
                e.setValue(s);
            }
        }
        logBuild(s);
        s.restore(events);
        System.out.println("PLAY SERVER woke event " + s.id + " (" + events.size() + " log lines)");
        return s;
    }

    /**
     * A new event for {@code code} in its next event folder, if the server has room; the code's event still choosing
     * its set, if it has one, rather than a second. Synchronized so that two requests cannot both pass the cap or both
     * take the same folder.
     */
    private static synchronized PlaySession newEvent(String code) throws IOException {
        final String id = folderFor(code);
        for (PlaySession e : BY_CODE.getOrDefault(id, List.of())) {
            if (e.phase == PlaySession.Phase.LOBBY) {
                return e.dormant ? wake(e) : e;
            }
        }
        if (running() >= maxSessions()) {
            throw new IllegalArgumentException("the server is full right now; please try again later");
        }
        final int n = eventsOnDisk(id) + 1;
        final long seed = new java.security.SecureRandom().nextLong() & 0xffffffffffffL;
        final PlaySession s = open(code, seed, eventFolder(id, n));
        s.log.event("header", w -> w.kv("code", code).kv("event", n).kv("seed", seed)
                .key("settings").raw(settings));
        logBuild(s);
        return s;
    }

    /**
     * A failed event started again from its log, as a restarted server would resume it, in the same place in its
     * code's list. The failed session's log is closed first: two writers appending to one log would interleave.
     */
    private static synchronized PlaySession reopen(PlaySession old) throws IOException {
        old.stop();
        final var events = PlayLog.read(playdir.resolve(old.id).resolve("log.jsonl"));
        final PlaySession s = new PlaySession(old.id, old.code, playdir.resolve(old.id), old.seed);
        s.eventNo = old.eventNo;
        s.siblings = old.siblings;
        final int at = old.siblings.indexOf(old);
        if (at >= 0) {
            old.siblings.set(at, s);
        } else {
            old.siblings.add(s);
        }
        logBuild(s);
        s.restore(events);
        System.out.println("PLAY SERVER reopened failed event " + s.id + " (" + events.size() + " log lines)");
        return s;
    }

    /**
     * Shows {@code target} in the browser holding {@code token}. The browser's pending long poll waits on the event it
     * showed: that one is woken, and the target's versions are numbered past it, so the poll that follows answers with
     * the target at once.
     */
    private static synchronized void view(String token, PlaySession target) {
        final PlaySession cur = BY_TOKEN.get(token);
        if (cur == target) {
            return;
        }
        target.continueVersionsAfter((cur == null ? 0 : cur.version()) + 1);
        BY_TOKEN.put(token, target);
        if (cur != null) {
            cur.changed();
        }
        onlyLive(target);
    }

    /**
     * *** A TESTER HAS ONE LIVE EVENT: THE ONE THEIR BROWSER SHOWS. *** Moving to an event (login, a new draft, a
     * switch, a resumed failure) unloads the code's other live events at once rather than after the idle sweep: a
     * browser shows one event, so another kept running would only hold a draft or game in memory and a place under
     * the session cap. Switching back wakes it from its log (a game it was in is played again from its start).
     */
    private static void onlyLive(PlaySession shown) {
        for (PlaySession e : shown.siblings) {
            if (e != shown && !e.dormant && !e.failed && e.phase != PlaySession.Phase.DONE) {
                e.unload();
                System.out.println("PLAY SERVER unloaded event " + e.id + " (its tester moved to " + shown.id + ")");
            }
        }
    }

    /**
     * Every event on disk is read back: an unfinished one continues where its log stops, a finished one is listed
     * with its results (it runs nothing). A tester's events are kept in event order for the browser's list.
     */
    private static void resumeSessions() throws IOException {
        try (var dirs = Files.list(playdir)) {
            for (Path d : dirs.sorted().toList()) {
                final Path f = d.resolve("log.jsonl");
                if (!Files.isRegularFile(f)) {
                    continue;
                }
                final var events = PlayLog.read(f);
                if (events.isEmpty()) {
                    continue;
                }
                final Map<String, Object> head = events.get(0);
                final long seed = (long) Double.parseDouble(Json.str(head, "seed", "0"));
                final String code = Json.str(head, "code", d.getFileName().toString());
                final PlaySession s = open(code, seed, d.getFileName().toString());
                if (events.stream().anyMatch(e -> "done".equals(Json.str(e, "type", "")))) {
                    s.restoreFinished(events);
                } else {
                    // dormant until its tester comes back (wake): a restart loads no event nobody is playing
                    s.restoreDormant(events);
                    System.out.println("PLAY SERVER dormant event " + s.id + " (" + events.size() + " log lines)");
                }
            }
        }
        for (List<PlaySession> evs : BY_CODE.values()) {
            final List<PlaySession> sorted = new ArrayList<>(evs);
            sorted.sort(java.util.Comparator.comparingInt(x -> x.eventNo));
            evs.clear();
            evs.addAll(sorted);
        }
    }

    // ------------------------------------------------------------------ http

    private interface Handler {
        String handle(HttpExchange ex, Map<String, Object> body) throws Exception;
    }

    private static void handle(HttpExchange ex, Handler h) throws IOException {
        int code = 200;
        String out;
        try {
            final String body = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            out = h.handle(ex, "POST".equals(ex.getRequestMethod()) ? Json.obj(body) : Map.of());
        } catch (IllegalArgumentException e) {
            code = 400;
            out = new Json.W().obj().kv("error", e.getMessage()).endObj().toString();
        } catch (Exception e) {
            code = 500;
            out = new Json.W().obj().kv("error", String.valueOf(e)).endObj().toString();
            e.printStackTrace(System.out);
        }
        send(ex, code, "application/json", out.getBytes(StandardCharsets.UTF_8));
    }

    private static void send(HttpExchange ex, int code, String type, byte[] bytes) throws IOException {
        ex.getResponseHeaders().set("Content-Type", type + "; charset=utf-8");
        if (!ex.getResponseHeaders().containsKey("Cache-Control")) {
            ex.getResponseHeaders().set("Cache-Control", "no-store");
        }
        ex.sendResponseHeaders(code, bytes.length);
        try (OutputStream o = ex.getResponseBody()) {
            o.write(bytes);
        }
    }

    private static String login(HttpExchange ex, Map<String, Object> body) throws IOException {
        final String code = resolveInvite(Json.str(body, "code", "").strip());
        if (code == null) {
            throw new IllegalArgumentException("that invite code is not valid");
        }
        final String browser = browserFamily(ex.getRequestHeaders().getFirst("User-Agent"));
        if (!CONSENTED.contains(code)) {
            // no event is opened or shown before the tester agrees: this token can only agree
            final String token = java.util.UUID.randomUUID().toString();
            PENDING.put(token, new String[] {code, browser});
            return new Json.W().obj().kv("token", token).key("consent").obj().kv("needed", true)
                    .kv("prior_events", eventsOnDisk(folderFor(code))).endObj().endObj().toString();
        }
        return attach(code, java.util.UUID.randomUUID().toString(), browser);
    }

    /**
     * POST /api/consent {token, agree: true, leave_out_prior}: the tester of a pending login agreed to the consent
     * statement. The agreement is on disk before the code's events open: an event played without it would be a game
     * the analysis may not use.
     */
    private static String consent(HttpExchange ex, Map<String, Object> body) throws IOException {
        final String token = Json.str(body, "token", "");
        if (!"true".equals(Json.str(body, "agree", ""))) {
            throw new IllegalArgumentException("nothing is played until you agree");
        }
        final String[] pending = PENDING.remove(token);
        if (pending == null) {
            throw new IllegalArgumentException("not logged in (or logged in from another browser)");
        }
        final String code = pending[0];
        final int prior = eventsOnDisk(folderFor(code));
        final boolean leaveOut = prior > 0 && "true".equals(Json.str(body, "leave_out_prior", ""));
        final String version = consentVersion();
        consentLog.event("consent", w -> w.kv("code", code).kv("agree", true).kv("statement_sha256", version)
                .kv("prior_events", prior).kv("leave_out_prior", leaveOut));
        CONSENTED.add(code);
        System.out.println("PLAY SERVER consent recorded (prior events " + prior + ", leave out " + leaveOut + ")");
        return attach(code, token, pending[1]);
    }

    /**
     * GET /api/code: whether codes are being given ({open}). POST /api/code {limited, constructed}: a new code for a
     * tester who reports their Arena Limited rank (required) and Constructed rank (optional, ""). The rank row is on
     * disk before the code is in the invite file, so no code logs in without its ranks.
     */
    private static String code(HttpExchange ex, Map<String, Object> body) throws IOException {
        final int max = serverInt("maxselfcodes", 0);
        if (!"POST".equals(ex.getRequestMethod())) {
            synchronized (CODE_LOCK) {
                return new Json.W().obj().kv("open", selfCodes < max).endObj().toString();
            }
        }
        final String limited = Json.str(body, "limited", "");
        final String constructed = Json.str(body, "constructed", "");
        if (!RANKS.contains(limited)) {
            throw new IllegalArgumentException("choose your Arena Limited rank");
        }
        if (!constructed.isEmpty() && !RANKS.contains(constructed)) {
            throw new IllegalArgumentException("not an Arena rank: " + constructed);
        }
        final long now = System.currentTimeMillis();
        final long day = now / 86_400_000L;
        final String net = sha256((new String(ADDRESS_SALT, StandardCharsets.ISO_8859_1) + clientAddress(ex))
                .getBytes(StandardCharsets.ISO_8859_1));
        synchronized (CODE_LOCK) {
            if (selfCodes >= max) {
                throw new IllegalArgumentException("codes are not being given here right now: please ask by email");
            }
            while (!RECENT_CODES.isEmpty() && RECENT_CODES.peekFirst() < now - 3_600_000L) {
                RECENT_CODES.pollFirst();
            }
            if (RECENT_CODES.size() >= serverInt("selfcodesperhour", 30)) {
                throw new IllegalArgumentException("many codes were given in the last hour: please try again later");
            }
            final Long last = CODE_DAY.get(net);
            if (last != null && last == day) {
                throw new IllegalArgumentException(
                        "a code was already given to your network today: use that one, or ask by email");
            }
            String code;
            do {
                code = java.util.HexFormat.of().formatHex(randomBytes(6));
            } while (resolveInvite(code) != null);
            final String c = code;
            codeLog.event("code", w -> w.kv("code", c).kv("limited", limited).kv("constructed", constructed));
            final byte[] old = Files.readAllBytes(invites);
            final String line = (old.length > 0 && old[old.length - 1] != '\n' ? "\n" : "") + c + "\n";
            Files.writeString(invites, line, StandardCharsets.UTF_8, java.nio.file.StandardOpenOption.APPEND);
            selfCodes++;
            RECENT_CODES.addLast(now);
            CODE_DAY.put(net, day);
            System.out.println("PLAY SERVER self-serve code " + selfCodes + " of " + max + " given");
            return new Json.W().obj().kv("code", c).endObj().toString();
        }
    }

    /**
     * The tester's address: Cloudflare's CF-Connecting-IP (the site is reached through Cloudflare, so the socket's
     * peer is the local proxy and the proxy's peer is a Cloudflare edge), else the proxy's X-Forwarded-For, else the
     * socket's peer.
     */
    private static String clientAddress(HttpExchange ex) {
        final String cf = ex.getRequestHeaders().getFirst("CF-Connecting-IP");
        if (cf != null && !cf.isBlank()) {
            return cf.strip();
        }
        final String xff = ex.getRequestHeaders().getFirst("X-Forwarded-For");
        if (xff != null && !xff.isBlank()) {
            final String[] f = xff.split(",");
            return f[f.length - 1].strip();
        }
        return String.valueOf(ex.getRemoteAddress().getAddress());
    }

    /** The sha256 of the consent statement as served now: what a tester who agrees has read. */
    private static String consentVersion() throws IOException {
        final Path f = webroot.resolve("consent.html");
        return Files.isRegularFile(f) ? sha256(f) : "missing";
    }

    /**
     * The browser's family and whether it is a phone, from its User-Agent: enough to chase a display bug, while the
     * full string (versions, OS build) helps single a tester out. Order matters: Edge and Opera also say Chrome, and
     * Chrome also says Safari.
     */
    static String browserFamily(String ua) {
        if (ua == null || ua.isBlank()) {
            return "unknown";
        }
        final String fam = ua.contains("Edg/") ? "Edge" : ua.contains("OPR/") ? "Opera"
                : ua.contains("Firefox/") ? "Firefox" : ua.contains("Chrome/") || ua.contains("CriOS/") ? "Chrome"
                : ua.contains("Safari/") ? "Safari" : "other";
        return ua.contains("Mobile") ? fam + " (mobile)" : fam;
    }

    /** A consented code's login: its newest unfinished event (or a new one), shown in the browser holding token. */
    private static String attach(String code, String token, String browser) throws IOException {
        // the code's newest unfinished event; with none (a new code, or every event of it finished), a new event in
        // the code's next folder -- never a second event appended to a finished log
        final String id = folderFor(code);
        PlaySession s = null;
        for (PlaySession e : BY_CODE.getOrDefault(id, List.of())) {
            if (e.phase != PlaySession.Phase.DONE) {
                s = e;
            }
        }
        if (s == null) {
            s = newEvent(code);
        } else if (s.dormant) {
            s = wake(s);
        }
        s.lastSeen = System.currentTimeMillis();
        // one browser per tester: a new login moves the tester's events to it
        synchronized (PlayServer.class) {
            final String old = TOKEN_OF.put(id, token);
            if (old != null) {
                final PlaySession was = BY_TOKEN.remove(old);
                if (was != null) {
                    was.changed();
                }
            }
            BY_TOKEN.put(token, s);
            onlyLive(s);
        }
        s.log.event("login", w -> w.kv("browser", browser));
        return new Json.W().obj().kv("token", token).endObj().toString();
    }

    private static String token(HttpExchange ex, Map<String, Object> body) {
        final String token = Json.str(body, "token", "");
        return token.isEmpty() ? query(ex, "token") : token;
    }

    private static PlaySession session(HttpExchange ex, Map<String, Object> body) {
        PlaySession s = BY_TOKEN.get(token(ex, body));
        if (s == null) {
            throw new IllegalArgumentException("not logged in (or logged in from another browser)");
        }
        if (s.dormant) {
            try {
                s = wake(s);
            } catch (IOException e) {
                throw new IllegalStateException("could not resume this event: " + e, e);
            }
        }
        s.lastSeen = System.currentTimeMillis();
        return s;
    }

    private static String query(HttpExchange ex, String key) {
        final String q = ex.getRequestURI().getRawQuery();
        if (q == null) {
            return "";
        }
        for (String kv : q.split("&")) {
            final int eq = kv.indexOf('=');
            if (eq > 0 && kv.substring(0, eq).equals(key)) {
                return java.net.URLDecoder.decode(kv.substring(eq + 1), StandardCharsets.UTF_8);
            }
        }
        return "";
    }

    /** Long poll: returns as soon as the session moves past version {@code v}, or after a timeout with no change. */
    private static String state(HttpExchange ex, Map<String, Object> body) throws InterruptedException {
        final PlaySession s = session(ex, body);
        long since = -1;
        try {
            since = Long.parseLong(query(ex, "v"));
        } catch (NumberFormatException ignored) {
            // no version: answer at once
        }
        s.awaitChange(since, POLL_MS);
        return s.state();
    }

    private static String act(HttpExchange ex, Map<String, Object> body) throws IOException {
        final PlaySession s = session(ex, body);
        final String kind = Json.str(body, "action", "");
        // the tester's events: a new one (from any screen; the others keep running), or another one shown
        if ("newevent".equals(kind)) {
            logLeave(s, body);
            view(token(ex, body), newEvent(s.code));
            return "{\"ok\":true}";
        }
        if ("resume".equals(kind)) {
            final String to = Json.str(body, "event", s.id);
            for (PlaySession e : s.siblings) {
                if (e.id.equals(to) && e.failed) {
                    view(token(ex, body), reopen(e));
                    return "{\"ok\":true}";
                }
            }
            throw new IllegalArgumentException("that event is not stopped");
        }
        if ("switch".equals(kind)) {
            final String to = Json.str(body, "event", "");
            for (PlaySession e : s.siblings) {
                if (e.id.equals(to)) {
                    view(token(ex, body), e.dormant ? wake(e) : e);
                    return "{\"ok\":true}";
                }
            }
            return new Json.W().obj().kv("ok", false).kv("error", "no such event").endObj().toString();
        }
        final String err = s.act(body);
        return err == null ? "{\"ok\":true}" : new Json.W().obj().kv("ok", false).kv("error", err).endObj().toString();
    }

    /** Why a tester gives up on an event (PlaySession.leaveReason): what the analysis needs to tell a deck the tester
     *  judged bad from a tester who ran out of time, since the events left behind are not a random sample. */
    static final java.util.Set<String> LEAVE_REASONS = java.util.Set.of("kept", "bad_deck", "no_time", "other");

    /**
     * A new draft started while the shown event is still running: the tester's answer to "what about this one?" goes
     * into THAT event's log ("leave"), whether they are leaving it or keeping it open. An event already over, still
     * choosing its set, or stopped by a server error has nothing to explain.
     */
    private static void logLeave(PlaySession s, Map<String, Object> body) {
        if (s.phase == PlaySession.Phase.DONE || s.phase == PlaySession.Phase.LOBBY || s.failed) {
            return;
        }
        final String reason = Json.str(body, "reason", "");
        final String note = PlaySession.leaveNote(body);
        s.log.event("leave", w -> w.kv("reason", LEAVE_REASONS.contains(reason) ? reason : "unanswered")
                .kv("note", note).kv("phase", s.phase.name()).kv("round", s.round).kv("results", s.results.size()));
    }

    // ------------------------------------------------------------------ card images

    /** Forge's own image cache (pics/cards/SET/Name.fullborder.jpg), read before ours. */
    private static final Path FORGE_PICS = Path.of(System.getenv().getOrDefault("LOCALAPPDATA",
            System.getProperty("user.home")), "Forge", "Cache", "pics", "cards");
    private static ImageCache images;

    /**
     * GET /img?name=N&set=S: a card's image from the server's cache (ImageCache). The browser never asks Scryfall
     * itself, so a page of forty cards is not forty requests to Scryfall, and a card is fetched once for every tester.
     */
    private static void image(HttpExchange ex) throws IOException {
        final String name = query(ex, "name");
        final String set = query(ex, "set").replaceAll("[^A-Za-z0-9]", "");
        final byte[] img = name.isBlank() || name.length() > 200 ? null : images.get(name, set);
        if (img == null) {
            send(ex, 404, "text/plain", new byte[0]);
            return;
        }
        ex.getResponseHeaders().set("Cache-Control", "public, max-age=604800");
        send(ex, 200, "image/jpeg", img);
    }

    private static final Map<String, String> TYPES = Map.of("html", "text/html", "js", "text/javascript",
            "css", "text/css", "svg", "image/svg+xml", "png", "image/png", "ico", "image/x-icon");

    private static void staticFile(HttpExchange ex) throws IOException {
        String p = ex.getRequestURI().getPath();
        if (p.equals("/")) {
            p = "/index.html";
        }
        final Path f = webroot.resolve(p.substring(1)).normalize();
        if (!f.startsWith(webroot) || !Files.isRegularFile(f)) {
            send(ex, 404, "text/plain", "not found".getBytes(StandardCharsets.UTF_8));
            return;
        }
        final String name = f.getFileName().toString();
        final String ext = name.substring(name.lastIndexOf('.') + 1);
        send(ex, 200, TYPES.getOrDefault(ext, "application/octet-stream"), Files.readAllBytes(f));
    }
}
