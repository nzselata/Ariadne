package forge.azbridge.web;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/**
 * Card images for the page, from a disk cache filled from Scryfall once per card.
 *
 * <p>*** BY SET, NOT BY CARD. *** Scryfall's search and by-name lookups are limited to two requests a second, a
 * request over a limit locks the client out for half a minute, and the image files (on *.scryfall.io) are not limited
 * at all (Scryfall's rate-limit documentation). So a set's whole card list, with each card's image address, is fetched
 * once with a search (a page per 175 cards) and kept on disk ({@code <SET>/index.json}); every image of the set is then
 * one download from the file host. A by-name lookup is only the fallback for a card the set's list does not hold (a
 * token, a card from outside the drafted sets).
 *
 * <p>Every request to the API passes {@link #apiGate}: requests to the limited endpoints are spaced
 * {@link #LIMITED_SPACING_MS} apart across the whole server, and after a 429 nothing is sent for {@link #COOLDOWN_MS}.
 * One card or one set is never fetched twice at once. At startup the server fetches the drafted sets' lists and images
 * in the background ({@link #warm}), so testers' packs show at once.
 */
final class ImageCache {

    /** Search and by-name lookups: two a second at most, with margin. */
    static final long LIMITED_SPACING_MS = 550;
    /** After a 429: Scryfall limits the client for 30 s; wait longer than that before the next request. */
    static final long COOLDOWN_MS = 35_000;

    private final Path dir;
    private final Path forgePics;
    private final HttpClient api = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NEVER)
            .connectTimeout(Duration.ofSeconds(10)).build();
    private final HttpClient files = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL)
            .connectTimeout(Duration.ofSeconds(10)).build();
    private final ConcurrentHashMap<String, CompletableFuture<byte[]>> inflight = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, CompletableFuture<Map<String, String>>> sets = new ConcurrentHashMap<>();
    private final ExecutorService pool = Executors.newFixedThreadPool(6, r -> {
        final Thread t = new Thread(r, "playtest-img");
        t.setDaemon(true);
        return t;
    });
    private final Object apiLock = new Object();
    private long lastLimited;
    private volatile long cooldownUntil;

    ImageCache(Path dir, Path forgePics) {
        this.dir = dir;
        this.forgePics = forgePics;
    }

    private static String fileName(String name) {
        return name.replaceAll("[\\\\/:*?\"<>|]", "_") + ".fullborder.jpg";
    }

    private Path setDir(String set) {
        return dir.resolve(set.isEmpty() ? "_" : set.toUpperCase());
    }

    /** The cached image, ours or Forge's own cache's; null if neither holds it. */
    byte[] cached(String name, String set) throws IOException {
        for (Path p : new Path[]{setDir(set).resolve(fileName(name)),
                forgePics.resolve(set.toUpperCase()).resolve(fileName(name))}) {
            if (!set.isEmpty() && Files.isRegularFile(p) && Files.size(p) > 0) {
                return Files.readAllBytes(p);
            }
        }
        return null;
    }

    /**
     * The image, fetched if not cached; null when Scryfall has none or the fetch failed (the page then shows text).
     * *** THE FIRST CALLER FETCHES, ON ITS OWN THREAD. *** A second caller for the same card waits for that fetch.
     * Fetching on a shared pool instead deadlocked: the warm-up's jobs filled the pool, each waiting on a fetch that
     * needed a pool thread to run.
     */
    byte[] get(String name, String set) throws IOException {
        final byte[] c = cached(name, set);
        if (c != null) {
            return c;
        }
        final String key = set.toUpperCase() + "|" + name;
        final CompletableFuture<byte[]> mine = new CompletableFuture<>();
        final CompletableFuture<byte[]> theirs = inflight.putIfAbsent(key, mine);
        if (theirs != null) {
            try {
                return theirs.get(90, TimeUnit.SECONDS);
            } catch (Exception e) {
                return null;
            }
        }
        try {
            final byte[] img = fetch(name, set);
            mine.complete(img);
            return img;
        } catch (RuntimeException e) {
            mine.complete(null);
            throw e;
        } finally {
            inflight.remove(key, mine);
        }
    }

    /** One API request through the gate: limited endpoints spaced, nothing during a 429 cooldown. */
    private HttpResponse<byte[]> apiGate(URI uri, boolean limited) throws IOException, InterruptedException {
        synchronized (apiLock) {
            long wait = cooldownUntil - System.currentTimeMillis();
            if (limited) {
                wait = Math.max(wait, lastLimited + LIMITED_SPACING_MS - System.currentTimeMillis());
            }
            if (wait > 0) {
                Thread.sleep(wait);
            }
            if (limited) {
                lastLimited = System.currentTimeMillis();
            }
            final HttpResponse<byte[]> r = api.send(HttpRequest.newBuilder(uri).header("User-Agent", "Ariadne/1.0")
                    .header("Accept", "application/json;q=0.9,*/*;q=0.8").timeout(Duration.ofSeconds(30)).build(),
                    HttpResponse.BodyHandlers.ofByteArray());
            if (r.statusCode() == 429) {
                cooldownUntil = System.currentTimeMillis() + COOLDOWN_MS;
                System.out.println("[img] Scryfall answered 429: no API request for " + COOLDOWN_MS / 1000 + " s");
            }
            return r;
        }
    }

    /** A set's card names and their image addresses: from disk, else one search (paged) through the gate. The first
     *  caller loads it on its own thread; a list that failed to load is not kept, so the next caller tries again. */
    private Map<String, String> setIndex(String set) {
        if (set.isEmpty()) {
            return Map.of();
        }
        final String key = set.toUpperCase();
        final CompletableFuture<Map<String, String>> mine = new CompletableFuture<>();
        final CompletableFuture<Map<String, String>> theirs = sets.putIfAbsent(key, mine);
        if (theirs != null) {
            return theirs.join();
        }
        Map<String, String> m = Map.of();
        try {
            m = loadIndex(key);
        } finally {
            mine.complete(m);
            if (m.isEmpty()) {
                sets.remove(key, mine);
            }
        }
        return m;
    }

    @SuppressWarnings("unchecked")
    private Map<String, String> loadIndex(String set) {
        final Path file = setDir(set).resolve("index.json");
        try {
            if (Files.isRegularFile(file)) {
                final Map<String, String> m = new LinkedHashMap<>();
                Json.obj(Files.readString(file)).forEach((k, v) -> m.put(k, String.valueOf(v)));
                return m;
            }
            final Map<String, String> m = new LinkedHashMap<>();
            String next = "https://api.scryfall.com/cards/search?unique=prints&order=set&q="
                    + URLEncoder.encode("e:" + set.toLowerCase(), StandardCharsets.UTF_8);
            while (next != null) {
                final HttpResponse<byte[]> r = apiGate(URI.create(next), true);
                if (r.statusCode() == 429) {
                    continue;                                   // the gate waits out the cooldown, then asks again
                }
                if (r.statusCode() != 200) {
                    System.out.println("[img] no card list for " + set + ": HTTP " + r.statusCode());
                    return Map.of();                            // not cached: a later request asks again
                }
                final Map<String, Object> page = Json.obj(new String(r.body(), StandardCharsets.UTF_8));
                for (Object o : Json.list(page, "data")) {
                    final Map<String, Object> card = (Map<String, Object>) o;
                    final String url = normalImage(card);
                    if (url != null) {
                        m.putIfAbsent(Json.str(card, "name", ""), url);
                    }
                    for (Object f : Json.list(card, "card_faces")) {   // a two-faced card by each face's name too
                        final Map<String, Object> face = (Map<String, Object>) f;
                        final String fu = normalImage(face);
                        m.putIfAbsent(Json.str(face, "name", ""), fu != null ? fu : url);
                    }
                }
                next = Boolean.TRUE.equals(page.get("has_more")) ? Json.str(page, "next_page", null) : null;
            }
            Files.createDirectories(file.getParent());
            final Json.W w = new Json.W().obj();
            m.forEach((k, v) -> {
                if (v != null) {
                    w.kv(k, v);
                }
            });
            Files.writeString(file, w.endObj().toString());
            System.out.println("[img] card list for " + set + ": " + m.size() + " names");
            return m;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return Map.of();
        } catch (IOException | RuntimeException e) {
            System.out.println("[img] card list for " + set + " failed: " + e);
            return Map.of();
        }
    }

    @SuppressWarnings("unchecked")
    private static String normalImage(Map<String, Object> card) {
        final Object iu = card.get("image_uris");
        return iu instanceof Map<?, ?> m && m.get("normal") != null ? String.valueOf(m.get("normal")) : null;
    }

    private byte[] fetch(String name, String set) {
        try {
            String url = setIndex(set).get(name);
            if (url == null) {
                // not in the set's list: one by-name lookup through the gate, answered with a redirect to the file
                final URI lookup = URI.create("https://api.scryfall.com/cards/named?exact="
                        + URLEncoder.encode(name, StandardCharsets.UTF_8)
                        + (set.isEmpty() ? "" : "&set=" + set.toLowerCase()) + "&format=image&version=normal");
                HttpResponse<byte[]> r = apiGate(lookup, true);
                if (r.statusCode() == 429) {
                    r = apiGate(lookup, true);
                }
                if (r.statusCode() / 100 != 3) {
                    System.out.println("[img] no image for " + name + " (" + set + "): HTTP " + r.statusCode());
                    return null;
                }
                url = r.headers().firstValue("location").orElse(null);
                if (url == null) {
                    return null;
                }
            }
            final HttpResponse<byte[]> d = files.send(HttpRequest.newBuilder(URI.create(url))
                    .header("User-Agent", "Ariadne/1.0").timeout(Duration.ofSeconds(30)).build(),
                    HttpResponse.BodyHandlers.ofByteArray());
            if (d.statusCode() != 200 || d.body().length == 0) {
                System.out.println("[img] image file for " + name + " (" + set + "): HTTP " + d.statusCode());
                return null;
            }
            final Path p = setDir(set).resolve(fileName(name));
            Files.createDirectories(p.getParent());
            final Path tmp = p.resolveSibling(p.getFileName() + ".part");
            Files.write(tmp, d.body());
            Files.move(tmp, p, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            return d.body();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return null;
        } catch (IOException | RuntimeException e) {
            System.out.println("[img] fetch failed for " + name + " (" + set + "): " + e);
            return null;
        }
    }

    /**
     * Every card of these sets into the cache, in the background: each set's list (one search), then its images from
     * the file host, a few at a time. Progress is printed as it goes; a warm-up killed half-way keeps what it cached.
     */
    void warm(List<String> setCodes) {
        final Thread t = new Thread(() -> {
            for (String set : setCodes) {
                final long t0 = System.currentTimeMillis();
                final Map<String, String> index = setIndex(set);
                final List<CompletableFuture<Boolean>> jobs = new java.util.ArrayList<>();
                for (String name : index.keySet()) {
                    jobs.add(CompletableFuture.supplyAsync(() -> {
                        try {
                            return cached(name, set) != null || get(name, set) != null;
                        } catch (IOException e) {
                            return false;
                        }
                    }, pool));
                }
                int ok = 0;
                for (CompletableFuture<Boolean> j : jobs) {
                    if (Boolean.TRUE.equals(j.join())) {
                        ok++;
                    }
                }
                System.out.println("[img] warm " + set + ": " + ok + "/" + index.size() + " images cached, "
                        + (System.currentTimeMillis() - t0) / 1000 + " s");
            }
        }, "playtest-img-warm");
        t.setDaemon(true);
        t.setPriority(Thread.MIN_PRIORITY);
        t.start();
    }
}
