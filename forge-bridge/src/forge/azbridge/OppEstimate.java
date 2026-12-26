package forge.azbridge;

import forge.deck.CardPool;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * *** THE OPPONENT'S UNSEEN CARDS, ESTIMATED -- NOT READ FROM THEIR DECKLIST. *** (-Daz.oppview=estimate)
 *
 * <p>The oracle view (the default) fills library zone 1 with the opponent's registered deck minus their public
 * zones: information no real opponent gives away. The estimate fills the same zone from what they have revealed and a
 * prior over the decks our own pods build (tools/export_opp_prior.py writes it; tools/opp_deck_estimate.py measures
 * it): a likelihood-weighted mixture of those decks, tempered, blended with the colour-pair consensus, as expected
 * unseen copies scaled to the public count of cards they have not revealed (library plus hand), encoded as one slot per
 * distinct card weighted by its expected copies (ZoneEncode.fillWeighted).
 *
 * <p>*** THE SET COMES FROM OUR OWN DECK. *** Choosing it from the opponent's list would leak the thing being
 * estimated; in a pod both decks come from one set.
 */
final class OppEstimate {
    private OppEstimate() {
    }

    /**
     * DEFAULT ON: our seat never reads the opponent's decklist. -Daz.oppview=oracle restores the decklist view, for
     * measuring what honesty costs.
     */
    static final boolean ON = "estimate".equals(Pilot.setting("oppview"));
    private static final String[] BASICS = {"plains", "island", "swamp", "mountain", "forest"};
    private static final String COLOURS = "WUBRG";

    static final class SetPrior {
        String name;
        String[] cards;
        final Map<String, Integer> col = new HashMap<>();
        int[] colourMask;
        int[][] idx;
        int[][] cnt;
        int[] top2;
        double[] tot;
        /** Per card, the decks holding it and their copies, decks ascending (the order every per-card sum runs in). */
        int[][] byCardDeck;
        int[][] byCardCnt;
    }

    private static volatile Map<String, SetPrior> SETS;
    private static double alpha = 0.5, temp = 0.5, mix = 0.5;
    /**
     * Per opponent in a game: the most copies of each card ever revealed -- evidence that outlives a card's return
     * to a hidden zone, and that a best-of-3 harness carries into the next game ({@link #carry}). Weak on the Game so
     * a finished game's evidence is dropped with it.
     *
     * <p>*** KEYED INSIDE BY PLAYER ID, NEVER BY PLAYER. *** A Player holds its Game, so a Player anywhere in a value
     * makes the weak key strongly reachable and the entry never clears. Every lookahead copy (each combat rollout) asks
     * for the estimate on its own Game, so that leak kept every copy alive until the heap filled.
     */
    private static final Map<Game, Map<Integer, Map<String, Integer>>> SEEN =
            java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());

    /** Seed an opponent's evidence from earlier games of the same match (the next game of a best-of-3). */
    static void carry(Game g, Player opp, Map<String, Integer> earlier) {
        final Map<String, Integer> s = seenOf(g, opp);
        earlier.forEach((n, v) -> s.merge(n, v, Math::max));
    }

    // ---- best-of-3: what each seat saw of its opponent carries into the match's next game ----

    /** Session id -> the match it belongs to, registered before the session's game exists. */
    private static final Map<String, String> MATCH_OF_SESSION = new ConcurrentHashMap<>();
    /** Per game: player id -> its carry key (match key + its deck), so its evidence can be seeded and stashed. */
    private static final Map<Game, Map<Integer, String>> BOUND =
            java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());
    static final java.util.concurrent.atomic.AtomicLong MATCH_STASHED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong MATCH_SEEDED = new java.util.concurrent.atomic.AtomicLong();
    /** Carry key -> the most copies of each card that player has revealed in the match so far (merged, for colours). */
    private static final Map<String, Map<String, Integer>> CARRY = new ConcurrentHashMap<>();
    /**
     * Carry key -> each finished game's OWN evidence, one map per game. *** EACH GAME IS A SEPARATE DRAW. *** One copy
     * seen in game 1 and one in game 2 proves only one copy (it may be the same card), but two independent games both
     * showing it is likelier from a deck running two or three: the likelihood sums over games, the max over games is
     * the floor that rules a deck out. Merging by max would throw the second sighting away.
     */
    private static final Map<String, List<Map<String, Integer>>> CARRY_GAMES = new ConcurrentHashMap<>();

    /** A session about to be created plays in {@code matchKey}: its game will start from the match's evidence. */
    static void expectMatch(String sessionId, String matchKey) {
        MATCH_OF_SESSION.put(sessionId, matchKey);
    }

    /**
     * Called by GameSession once its game exists: binds each player to its carry key (the match and its OWN deck, so
     * the key survives the seats swapping who is on the play). No-op for a session outside a match.
     */
    static void bindSession(String sessionId, Game g, forge.deck.Deck[] decks) {
        final String matchKey = MATCH_OF_SESSION.remove(sessionId);
        if (matchKey == null || g == null) {
            return;
        }
        final Map<Integer, String> m = new HashMap<>();
        final List<Player> ps = g.getPlayers();
        for (int i = 0; i < ps.size() && i < decks.length; i++) {
            m.put(ps.get(i).getId(), matchKey + "|" + deckKey(decks[i]));
        }
        BOUND.put(g, m);
    }

    /**
     * A deck's identity within a match: its NAME, which a re-boarded deck keeps (a seat's contents change between
     * games once it sideboards, so a content hash would lose the carried evidence), or its contents if it has none.
     */
    static String deckKey(forge.deck.Deck deck) {
        final String n = deck == null ? null : deck.getName();
        return n != null && !n.isBlank() ? n : deckSig(deck == null ? null : deck.getMain());
    }

    /** A finished game of a match: every player's revealed cards are added to what the match carries. */
    static void stashMatch(Game g) {
        final Map<Integer, String> m = g == null ? null : BOUND.get(g);
        final Map<Integer, Map<String, Integer>> seen = g == null ? null : SEEN.get(g);
        if (m == null || seen == null) {
            return;
        }
        m.forEach((pid, key) -> {
            final Map<String, Integer> ev = seen.get(pid);
            if (ev != null) {
                final Map<String, Integer> c = CARRY.computeIfAbsent(key, k -> new ConcurrentHashMap<>());
                ev.forEach((n, v) -> c.merge(n, v, Math::max));
                CARRY_GAMES.computeIfAbsent(key, k -> java.util.Collections.synchronizedList(new ArrayList<>()))
                        .add(new java.util.TreeMap<>(ev));
                MATCH_STASHED.incrementAndGet();
            }
        });
    }

    /**
     * A frozen copy of match {@code from}'s carried evidence under key {@code to}: a counterfactual game played beside
     * the match's own next game starts from what the match knew BEFORE that game, not from whatever the concurrent
     * game has stashed by the time the counterfactual first reads it.
     */
    static void copyMatch(String from, String to) {
        final String pre = from + "|";
        for (Map.Entry<String, Map<String, Integer>> e : new java.util.ArrayList<>(CARRY.entrySet())) {
            if (e.getKey().startsWith(pre)) {
                CARRY.put(to + "|" + e.getKey().substring(pre.length()), new ConcurrentHashMap<>(e.getValue()));
            }
        }
        for (Map.Entry<String, List<Map<String, Integer>>> e : new java.util.ArrayList<>(CARRY_GAMES.entrySet())) {
            if (e.getKey().startsWith(pre)) {
                final List<Map<String, Integer>> copy = java.util.Collections.synchronizedList(new ArrayList<>());
                synchronized (e.getValue()) {
                    for (Map<String, Integer> g : e.getValue()) {
                        copy.add(new java.util.TreeMap<>(g));
                    }
                }
                CARRY_GAMES.put(to + "|" + e.getKey().substring(pre.length()), copy);
            }
        }
    }

    /**
     * What the match has carried so far about the player of {@code deck} (copies, merged by max over its finished,
     * stashed games): exactly what the match's next game seeds that opponent's evidence with. Empty when nothing is
     * carried. A harness that boards between games reads this, not a finished game's own view.
     */
    static Map<String, Integer> carried(String matchKey, forge.deck.Deck deck) {
        final Map<String, Integer> c = CARRY.get(matchKey + "|" + deckKey(deck));
        return c == null ? Map.of() : new java.util.TreeMap<>(c);
    }

    /** The match is over: its carried evidence is dropped. */
    // Separators for evidenceOf: control characters no card name or deck name contains.
    private static final char EV_PLAYER = '\u001E';
    private static final char EV_CARD = '\u001F';
    private static final char EV_COUNT = '\u001D';

    /**
     * What stashMatch added for a finished match game, one entry per player (its deck key and every card it
     * revealed), as one string a resume record can carry; restoreMatch puts it back. Null outside a match.
     */
    static String evidenceOf(Game g) {
        final Map<Integer, String> m = g == null ? null : BOUND.get(g);
        final Map<Integer, Map<String, Integer>> seen = g == null ? null : SEEN.get(g);
        if (m == null || seen == null) {
            return null;
        }
        final StringBuilder sb = new StringBuilder();
        for (Map.Entry<Integer, String> e : new java.util.TreeMap<>(m).entrySet()) {
            final Map<String, Integer> ev = seen.get(e.getKey());
            if (ev == null) {
                continue;
            }
            if (sb.length() > 0) {
                sb.append(EV_PLAYER);
            }
            final String key = e.getValue();
            sb.append(key.substring(key.indexOf('|') + 1));
            for (Map.Entry<String, Integer> c : new java.util.TreeMap<>(ev).entrySet()) {
                sb.append(EV_CARD).append(c.getKey()).append(EV_COUNT).append(c.getValue());
            }
        }
        return sb.toString();
    }

    /** A recorded game's evidence (evidenceOf) added to {@code matchKey}'s carry, exactly as stashMatch adds it. */
    static void restoreMatch(String matchKey, String evidence) {
        if (evidence == null || evidence.isEmpty()) {
            return;
        }
        for (String player : evidence.split(String.valueOf(EV_PLAYER))) {
            final String[] parts = player.split(String.valueOf(EV_CARD));
            final String key = matchKey + "|" + parts[0];
            final Map<String, Integer> ev = new java.util.TreeMap<>();
            for (int i = 1; i < parts.length; i++) {
                final int at = parts[i].lastIndexOf(EV_COUNT);
                ev.put(parts[i].substring(0, at), Integer.parseInt(parts[i].substring(at + 1)));
            }
            final Map<String, Integer> c = CARRY.computeIfAbsent(key, k -> new ConcurrentHashMap<>());
            ev.forEach((n, v) -> c.merge(n, v, Math::max));
            CARRY_GAMES.computeIfAbsent(key, k -> java.util.Collections.synchronizedList(new ArrayList<>())).add(ev);
            MATCH_STASHED.incrementAndGet();
        }
    }

    static void endMatch(String matchKey) {
        CARRY.keySet().removeIf(k -> k.startsWith(matchKey + "|"));
        CARRY_GAMES.keySet().removeIf(k -> k.startsWith(matchKey + "|"));
    }

    private static String deckSig(CardPool pool) {
        final java.util.TreeMap<String, Integer> t = new java.util.TreeMap<>();
        if (pool != null) {
            for (Map.Entry<PaperCard, Integer> e : pool) {
                t.merge(e.getKey().getName().toLowerCase(Locale.ROOT), e.getValue(), Integer::sum);
            }
        }
        return Integer.toHexString(t.toString().hashCode());
    }

    /**
     * THIS game's own evidence about {@code opp}: the most copies of each card revealed in it. Created on first use. The
     * match's earlier games are NOT merged in -- they are separate draws, read by {@link #evidence}.
     */
    private static Map<String, Integer> seenOf(Game g, Player opp) {
        return SEEN.computeIfAbsent(g, k -> new ConcurrentHashMap<>()).computeIfAbsent(opp.getId(), k -> {
            final List<Map<String, Integer>> prior = priorGames(g, opp);
            if (prior != null && !prior.isEmpty()) {
                MATCH_SEEDED.incrementAndGet();
            }
            return new ConcurrentHashMap<>();
        });
    }

    /** The match's finished games' evidence about {@code opp} (null outside a match). */
    private static List<Map<String, Integer>> priorGames(Game g, Player opp) {
        final Map<Integer, String> m = BOUND.get(g);
        final String key = m == null ? null : m.get(opp.getId());
        return key == null ? null : CARRY_GAMES.get(key);
    }

    /**
     * Everything the estimate conditions on: one evidence map per earlier game of the match, then this game's (with what
     * is public now merged in). Sorted maps, so the list's text is a cache key.
     */
    private static List<Map<String, Integer>> evidence(Game g, Player opp, Map<String, Integer> rev) {
        final List<Map<String, Integer>> out = new ArrayList<>();
        final List<Map<String, Integer>> prior = priorGames(g, opp);
        if (prior != null) {
            synchronized (prior) {
                for (Map<String, Integer> x : prior) {
                    out.add(new java.util.TreeMap<>(x));
                }
            }
        }
        // what is public now joins the evidence for this query only: observe() is what records it
        final Map<String, Integer> seen = new java.util.TreeMap<>(seenOf(g, opp));
        rev.forEach((n, v) -> seen.merge(n, v, Math::max));
        out.add(seen);
        return out;
    }

    /**
     * *** THE EVIDENCE IS RECORDED AT DECISION POINTS, NEVER BY A QUERY. *** "Ever revealed in this game" is written
     * here, called at the start of every decision on the live game, from what {@code opp} has public at that moment.
     * It used to be written by every query, which made the evidence depend on which work ran: a rollout replay skips
     * the encoding of its prefix decisions and the combat solving of its prefix declarations, so it missed a card the
     * base game saw before it went back to a hidden zone and drifted from its base; and the solver queries under a
     * combat overlay, whose hypothetical deaths are counted in the graveyard, so a board that never happened could
     * raise a count. A query now reads the recorded evidence plus what is public at that moment, and records nothing.
     */
    static void observe(Game g, Player opp) {
        if (!ON || g == null || opp == null) {
            return;
        }
        final Map<String, Integer> seen = seenOf(g, opp);
        revealed(opp).forEach((n, v) -> seen.merge(n, v, Math::max));
    }

    /**
     * A lookahead COPY of {@code live}: its estimate starts from the live game's own evidence and reads the same match's
     * earlier games (the copy is a new Game, so without this it would know only what is public on the copied board).
     */
    static void inherit(Game live, Player liveOpp, Game copy, Player copyOpp) {
        final Map<Integer, String> m = BOUND.get(live);
        final String key = m == null ? null : m.get(liveOpp.getId());
        if (key != null) {
            BOUND.computeIfAbsent(copy, k -> new ConcurrentHashMap<>()).put(copyOpp.getId(), key);
        }
        carry(copy, copyOpp, seenSoFar(live, liveOpp));
    }

    /** What {@code opp} showed publicly in game {@code g}: the evidence the game gathered, plus what is on the
     *  battlefield, in the graveyard and face up in exile now. Never a card that only reached a hidden zone. */
    static Map<String, Integer> publicSoFar(Game g, Player opp) {
        final Map<String, Integer> m = new java.util.TreeMap<>(seenSoFar(g, opp));
        revealed(opp).forEach((n, v) -> m.merge(n, v, Math::max));
        return m;
    }

    /** Everything this opponent has revealed so far, for a harness to carry into the match's next game. */
    static Map<String, Integer> seenSoFar(Game g, Player opp) {
        final Map<Integer, Map<String, Integer>> m = SEEN.get(g);
        return m == null || m.get(opp.getId()) == null ? Map.of() : new java.util.TreeMap<>(m.get(opp.getId()));
    }

    private static volatile long priorMtime = Long.MIN_VALUE;
    private static volatile long nextCheck = 0L;

    /**
     * The prior, reloaded when its file changes. The loop rewrites the file every generation from its own recent pods,
     * and the pilot's self-play JVM lives across generations, so a prior loaded once would go stale. The file is
     * stat'ed at most every 20 s; a reload clears every cache derived from the old prior.
     */
    private static Map<String, SetPrior> sets() {
        final long now = System.currentTimeMillis();
        if (SETS == null || now >= nextCheck) {
            synchronized (OppEstimate.class) {
                if (SETS == null || now >= nextCheck) {
                    nextCheck = now + 20_000L;
                    long mt = 0L;
                    for (Path pp : priorPaths()) {
                        try {
                            mt = mt * 31L + Files.getLastModifiedTime(pp).toMillis();
                        } catch (IOException ignored) {
                            Failures.fail("OppEstimate.priorStamp", ignored);
                            // load() reports a missing prior
                        }
                    }
                    if (SETS == null || mt != priorMtime) {
                        SETS = load();
                        priorMtime = mt;
                        WEIGHTS.clear();
                        EXPECTED.clear();
                    }
                }
            }
        }
        return SETS;
    }

    /**
     * The prior files: the pilot's opp_prior.tsv, else EVERY prior the repo holds -- the Limited sets'
     * (data/az/opp_prior.tsv) and each constructed format's (data/constructed/<format>/opp_prior.tsv). setFor picks the
     * section that covers our deck, so a run never depends on a launch naming the right file: a constructed run that
     * loaded only the Limited prior once dealt its opponents Limited cards.
     */
    private static List<Path> priorPaths() {
        final String spec = Pilot.file(Pilot.OPP_PRIOR);
        final List<Path> out = new ArrayList<>();
        if (!spec.isEmpty()) {
            for (String s : spec.split(",")) {
                if (!s.isBlank()) {
                    out.add(Paths.get(s.trim()));
                }
            }
            return out;
        }
        final Path repo = Paths.get(Job.str("repo", "."));
        out.add(repo.resolve("data").resolve("az").resolve("opp_prior.tsv"));
        final Path cons = repo.resolve("data").resolve("constructed");
        if (Files.isDirectory(cons)) {
            try (java.util.stream.Stream<Path> ds = Files.list(cons)) {
                ds.sorted().map(d -> d.resolve("opp_prior.tsv")).filter(Files::isRegularFile).forEach(out::add);
            } catch (IOException e) {
                throw new IllegalStateException("cannot list " + cons + ": " + e.getMessage(), e);
            }
        }
        return out;
    }

    private static Map<String, SetPrior> load() {
        final Map<String, SetPrior> out = new LinkedHashMap<>();
        double[] params = null;
        for (Path p : priorPaths()) {
            final double[] got = loadFile(p, out);
            if (params == null) {
                params = got;
            } else if (got != null && !java.util.Arrays.equals(params, got)) {
                throw new IllegalStateException("opponent priors disagree on (alpha, temp, mix): "
                        + java.util.Arrays.toString(params) + " vs " + java.util.Arrays.toString(got) + " in " + p);
            }
        }
        System.out.println("OPP ESTIMATE ON: priors " + priorPaths() + " -- sections " + out.keySet() + ", alpha "
                + alpha + " temp " + temp + " mix " + mix);
        return out;
    }

    /** One prior file's sections into {@code out}; returns its (alpha, temp, mix), or null if it has none. */
    private static double[] loadFile(Path p, Map<String, SetPrior> out) {
        double[] params = null;
        try {
            SetPrior cur = null;
            List<String> cards = new ArrayList<>();
            List<int[]> idx = new ArrayList<>(), cnt = new ArrayList<>();
            List<Integer> top2 = new ArrayList<>(), masks = new ArrayList<>();
            for (String line : Files.readAllLines(p, StandardCharsets.UTF_8)) {
                if (line.startsWith("#") || line.isBlank()) {
                    continue;
                }
                final String[] f = line.split("\t", -1);
                switch (f[0]) {
                    case "params" -> {
                        alpha = Double.parseDouble(f[1]);
                        temp = Double.parseDouble(f[2]);
                        mix = Double.parseDouble(f[3]);
                        params = new double[]{alpha, temp, mix};
                    }
                    case "set" -> {
                        finish(cur, cards, masks, idx, cnt, top2, out);
                        cur = new SetPrior();
                        cur.name = f[1];
                        cards = new ArrayList<>();
                        masks = new ArrayList<>();
                        idx = new ArrayList<>();
                        cnt = new ArrayList<>();
                        top2 = new ArrayList<>();
                    }
                    case "card" -> {
                        cards.add(f[1]);
                        masks.add(mask(f[2]));
                    }
                    case "deck" -> {
                        top2.add(mask(f[1]));
                        final String[] kv = f[2].isBlank() ? new String[0] : f[2].trim().split(" ");
                        final int[] i = new int[kv.length], c = new int[kv.length];
                        for (int k = 0; k < kv.length; k++) {
                            final String[] ab = kv[k].split(":");
                            i[k] = Integer.parseInt(ab[0]);
                            c[k] = Integer.parseInt(ab[1]);
                        }
                        idx.add(i);
                        cnt.add(c);
                    }
                    default -> {
                    }
                }
            }
            finish(cur, cards, masks, idx, cnt, top2, out);
        } catch (IOException e) {
            throw new IllegalStateException("-Daz.oppview=estimate needs the opponent prior " + p
                    + " (tools/export_opp_prior.py): " + e.getMessage(), e);
        }
        return params;
    }

    private static void finish(SetPrior cur, List<String> cards, List<Integer> masks, List<int[]> idx,
                               List<int[]> cnt, List<Integer> top2, Map<String, SetPrior> out) {
        if (cur == null) {
            return;
        }
        cur.cards = cards.toArray(new String[0]);
        for (int i = 0; i < cur.cards.length; i++) {
            cur.col.put(cur.cards[i], i);
        }
        cur.colourMask = masks.stream().mapToInt(Integer::intValue).toArray();
        cur.idx = idx.toArray(new int[0][]);
        cur.cnt = cnt.toArray(new int[0][]);
        cur.top2 = top2.stream().mapToInt(Integer::intValue).toArray();
        cur.tot = new double[cur.idx.length];
        for (int d = 0; d < cur.idx.length; d++) {
            for (int c : cur.cnt[d]) {
                cur.tot[d] += c;
            }
        }
        final int nc = cur.cards.length;
        final int[] len = new int[nc];
        for (int[] row : cur.idx) {
            for (int j : row) {
                len[j]++;
            }
        }
        cur.byCardDeck = new int[nc][];
        cur.byCardCnt = new int[nc][];
        for (int j = 0; j < nc; j++) {
            cur.byCardDeck[j] = new int[len[j]];
            cur.byCardCnt[j] = new int[len[j]];
        }
        final int[] at = new int[nc];
        for (int d = 0; d < cur.idx.length; d++) {
            for (int k = 0; k < cur.idx[d].length; k++) {
                final int j = cur.idx[d][k];
                cur.byCardDeck[j][at[j]] = d;
                cur.byCardCnt[j][at[j]++] = cur.cnt[d][k];
            }
        }
        out.put(cur.name, cur);
    }

    private static int mask(String cols) {
        int m = 0;
        for (int i = 0; i < COLOURS.length(); i++) {
            if (cols.indexOf(COLOURS.charAt(i)) >= 0) {
                m |= 1 << i;
            }
        }
        return m;
    }

    private static boolean basic(String n) {
        for (String b : BASICS) {
            if (b.equals(n)) {
                return true;
            }
        }
        return false;
    }

    /** A revealed basic says which colour the deck plays as surely as a spell does. */
    private static int basicColour(String n) {
        for (int i = 0; i < BASICS.length; i++) {
            if (BASICS[i].equals(n)) {
                return 1 << i;             // BASICS is in WUBRG order
            }
        }
        return 0;
    }

    /** The set whose card list holds the most of our deck's non-basic cards. */
    static SetPrior setFor(CardPool myPool) {
        SetPrior best = null;
        int hit = 0;
        int nonBasic = 0;
        if (myPool != null) {
            for (Map.Entry<PaperCard, Integer> e : myPool) {
                if (!basic(e.getKey().getName().toLowerCase(Locale.ROOT))) {
                    nonBasic++;
                }
            }
        }
        for (SetPrior sp : sets().values()) {
            int h = 0;
            if (myPool != null) {
                for (Map.Entry<PaperCard, Integer> e : myPool) {
                    final String n = e.getKey().getName().toLowerCase(Locale.ROOT);
                    if (!basic(n) && sp.col.containsKey(n)) {
                        h++;
                    }
                }
            }
            if (h > hit) {
                best = sp;
                hit = h;
            }
        }
        // *** NO SECTION THAT DOES NOT COVER OUR DECK. *** The best of a wrong set of priors is still wrong: a section is
        // used only if it holds at least half our deck's distinct non-basic cards, else there is no estimate.
        if (best != null && 2 * hit < nonBasic) {
            if (UNCOVERED.incrementAndGet() <= 3) {
                System.out.println("OPP ESTIMATE: no prior section covers this deck (best " + best.name + ": " + hit
                        + " of " + nonBasic + " non-basic cards); no estimate");
            }
            return null;
        }
        return best;
    }

    static final java.util.concurrent.atomic.AtomicLong UNCOVERED = new java.util.concurrent.atomic.AtomicLong();

    /** The opponent's revealed cards: the zones the oracle view subtracts (battlefield, graveyard, face-up exile). */
    private static Map<String, Integer> revealed(Player opp) {
        if (opp != null) {
            // the maintained name counts (not a token; face-down exile left out), plus the overlay's extras
            final Map<String, Integer> r = new java.util.TreeMap<>(VisibleCounts.names(opp,
                    new ZoneType[]{ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile}, 0, VisibleCounts.TOKEN,
                    VisibleCounts.FACE_DOWN));
            for (final Card c : CombatOverlay.graveExtra(opp)) {
                if (c != null && c.getName() != null && !c.isToken()) {
                    r.merge(c.getName().toLowerCase(Locale.ROOT), 1, Integer::sum);
                }
            }
            if (VisibleCounts.AUDIT) {
                VisibleCounts.audit(r, revealedWalk(opp), "revealed");
            }
            return r;
        }
        return revealedWalk(opp);
    }

    private static Map<String, Integer> revealedWalk(Player opp) {
        final Map<String, Integer> r = new java.util.TreeMap<>();
        if (opp == null) {
            return r;
        }
        for (ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile}) {
            if (opp.getZone(z) == null) {
                continue;
            }
            final List<Card> cards = new ArrayList<>(opp.getZone(z).getCards());
            if (z == ZoneType.Graveyard) {
                cards.addAll(CombatOverlay.graveExtra(opp));
            }
            for (Card c : cards) {
                if (c == null || c.getName() == null || (z == ZoneType.Exile && c.isFaceDown()) || c.isToken()) {
                    continue;
                }
                r.merge(c.getName().toLowerCase(Locale.ROOT), 1, Integer::sum);
            }
        }
        return r;
    }

    /**
     * The mixture the estimate averages over, which depends on the EVIDENCE only (every copy ever revealed): per-deck
     * weights of the likelihood-tempered posterior, which decks the colour-pair consensus keeps, and each card's
     * weighted and consensus copy sums. Cached by (set, evidence), because evidence changes a few times a game while
     * the estimate is asked for on every encoded state -- the combat solver's hypothetical boards among them.
     */
    private record Weights(double[] w, boolean[] keep, int nk, double[] e0, double[] c0) {
    }

    /**
     * A bounded memo that EVERY GAME THREAD reads: a concurrent map, so reads take no lock and move nothing (an
     * access-ordered map behind one lock queued every game thread on it). It stays SHARED, not per thread: each game
     * runs on its own thread (GameSession), so a per-thread memo would be a per-game one -- losing the hits games share
     * (the same opponent list with nothing yet revealed) and leaving one map behind per finished game. Which keys
     * survive only changes what is still cached, never an answer: a memo returns what a recompute would.
     */
    static <K, V> Map<K, V> sharedMemo(int max) {
        return new ConcurrentBounded<>(max);
    }

    /** A concurrent map bounded by emptying when full; get, put, clear and size only. */
    private static final class ConcurrentBounded<K, V> extends java.util.AbstractMap<K, V> {
        private final int max;
        private final java.util.concurrent.ConcurrentHashMap<K, V> map = new java.util.concurrent.ConcurrentHashMap<>();

        ConcurrentBounded(int max) {
            this.max = max;
        }

        @Override
        public V get(Object key) {
            return map.get(key);
        }

        @Override
        public V put(K key, V value) {
            // bounded by emptying when full, with no eviction queue every thread would append each new key to. Which
            // keys survive only decides hits, never a value: the memos are pure.
            if (map.size() >= max && !map.containsKey(key)) {
                map.clear();
            }
            return map.put(key, value);
        }

        @Override
        public void clear() {
            map.clear();
        }

        @Override
        public int size() {
            return map.size();
        }

        @Override
        public java.util.Set<Map.Entry<K, V>> entrySet() {
            throw new UnsupportedOperationException("ConcurrentBounded: get, put, clear and size only");
        }
    }

    private static final Map<String, Weights> WEIGHTS = sharedMemo(5000);

    /**
     * {@link #unseenExpected}, memoised. The encoder asks for it on EVERY encoded state -- every policy decision and
     * every board the combat solver values -- and within a declaration the answer does not change, so without this it
     * was rebuilt for each of them. Keyed on everything the answer reads: the set's prior, the evidence (what was ever
     * revealed), the cards public now and the hidden count. Values are unmodifiable: every caller reads them.
     */
    private static final Map<String, Map<String, Double>> EXPECTED = sharedMemo(20000);
    static final java.util.concurrent.atomic.AtomicLong EXP_HITS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong EXP_MISSES = new java.util.concurrent.atomic.AtomicLong();

    /** unseenExpected0's memo split by encode kind, as {@link #W_HITS}. */
    static final java.util.concurrent.atomic.LongAdder[] E_HITS = {new java.util.concurrent.atomic.LongAdder(),
            new java.util.concurrent.atomic.LongAdder()}, E_MISSES = {new java.util.concurrent.atomic.LongAdder(),
            new java.util.concurrent.atomic.LongAdder()};

    /** The memos by encode kind: where the estimate is recomputed, and what the recomputing costs. */
    static String kindReadout() {
        final StringBuilder b = new StringBuilder("OPP ESTIMATE by encode kind:");
        for (int k = 0; k < 2; k++) {
            b.append(String.format(" %s: expected %,d hits / %,d misses, weights %,d hits / %,d misses taking %.2f s;",
                    k == 0 ? "live" : "overlay", E_HITS[k].sum(), E_MISSES[k].sum(), W_HITS[k].sum(), W_MISSES[k].sum(),
                    W_NS[k].sum() / 1e9));
        }
        return b.toString();
    }

    static String memoReadout() {
        final long h = EXP_HITS.get();
        final long m = EXP_MISSES.get();
        return String.format("OPP ESTIMATE memo: expected library %,d hits / %,d misses (%.1f%% hit), %,d weight sets "
                + "cached", h, m, 100.0 * h / Math.max(1, h + m), WEIGHTS.size());
    }

    private static int[] nowCounts(SetPrior sp, Map<String, Integer> rev) {
        final int[] now = new int[sp.cards.length];
        for (Map.Entry<String, Integer> e : rev.entrySet()) {
            final Integer j = sp.col.get(e.getKey());
            if (j != null) {
                now[j] = e.getValue();
            }
        }
        return now;
    }

    private static Weights weights(SetPrior sp, List<Map<String, Integer>> ev) {
        return weights(sp, ev, sp.name + "|" + ev);
    }

    private static Weights weights(SetPrior sp, List<Map<String, Integer>> ev, String wkey) {
        final Weights have = WEIGHTS.get(wkey);
        final int ov = CombatOverlay.active() ? 1 : 0;
        if (have != null) {
            W_HITS[ov].increment();
            return have;
        }
        final long azT = System.nanoTime();
        try {
            return weights0(sp, ev, wkey);
        } finally {
            W_MISSES[ov].increment();
            W_NS[ov].add(System.nanoTime() - azT);
        }
    }

    /** weights() split by encode kind, index 0 live and 1 under a combat overlay: memo hits, misses, and the misses' time. */
    static final java.util.concurrent.atomic.LongAdder[] W_HITS = {new java.util.concurrent.atomic.LongAdder(),
            new java.util.concurrent.atomic.LongAdder()}, W_MISSES = {new java.util.concurrent.atomic.LongAdder(),
            new java.util.concurrent.atomic.LongAdder()}, W_NS = {new java.util.concurrent.atomic.LongAdder(),
            new java.util.concurrent.atomic.LongAdder()};

    private static Weights weights0(SetPrior sp, List<Map<String, Integer>> ev, String wkey) {
        final int nc = sp.cards.length, nd = sp.idx.length;
        // Per card: the copies revealed summed over the match's games (each game a separate draw -- the likelihood), and
        // the most revealed in any one game (the floor: a deck holding fewer is ruled out). With one game both are the
        // same count.
        final int[] r = new int[nc];
        final int[] floor = new int[nc];
        int seenMask = 0;
        for (Map<String, Integer> game : ev) {
            for (Map.Entry<String, Integer> e : game.entrySet()) {
                final Integer j = sp.col.get(e.getKey());
                if (j != null) {
                    r[j] += e.getValue();
                    floor[j] = Math.max(floor[j], e.getValue());
                    seenMask |= basic(e.getKey()) ? basicColour(e.getKey()) : sp.colourMask[j];
                }
            }
        }
        // likelihood-weighted mixture
        final double[] logw = new double[nd];
        final double[] row = new double[nc];
        double mx = Double.NEGATIVE_INFINITY;
        for (int d = 0; d < nd; d++) {
            java.util.Arrays.fill(row, 0);
            for (int k = 0; k < sp.idx[d].length; k++) {
                row[sp.idx[d][k]] = sp.cnt[d][k];
            }
            double ll = 0;
            boolean impossible = false;
            for (int j = 0; j < nc; j++) {
                if (r[j] > 0) {
                    ll += r[j] * Math.log((row[j] + alpha) / (sp.tot[d] + alpha * nc));
                    impossible |= row[j] < floor[j];
                }
            }
            logw[d] = temp * ll - (impossible ? 50.0 : 0.0);
            mx = Math.max(mx, logw[d]);
        }
        double wsum = 0;
        for (int d = 0; d < nd; d++) {
            wsum += Math.exp(logw[d] - mx);
        }
        int kept = 0;
        for (int d = 0; d < nd; d++) {
            if ((sp.top2[d] & seenMask) == seenMask) {
                kept++;
            }
        }
        final boolean filter = seenMask != 0 && kept >= 5;
        final double[] w = new double[nd];
        final boolean[] keep = new boolean[nd];
        final double[] e0 = new double[nc], c0 = new double[nc];
        for (int d = 0; d < nd; d++) {
            w[d] = Math.exp(logw[d] - mx) / wsum;
            keep[d] = !filter || (sp.top2[d] & seenMask) == seenMask;
            for (int k = 0; k < sp.idx[d].length; k++) {
                final int j = sp.idx[d][k];
                final double rem = Math.max(0, sp.cnt[d][k]);
                e0[j] += w[d] * rem;
                if (keep[d]) {
                    c0[j] += rem;
                }
            }
        }
        final Weights out = new Weights(w, keep, filter ? kept : nd, e0, c0);
        WEIGHTS.put(wkey, out);
        return out;
    }

    /**
     * Name -> expected copies, scaled to the public unseen count and NOT rounded: the opponent library zone encodes
     * this mean, one weighted slot per distinct card (ZoneEncode.fillWeighted).
     */
    static Map<String, Double> unseenExpected(Game g, Player opp, CardPool myPool) {
        if (g == null || opp == null || CombatOverlay.active() || !MutationEpoch.isTracked(g)) {
            return unseenExpected0(g, opp, myPool);
        }
        final long[] key = unseenKey(g, opp);
        final Object[] m = (Object[]) g.azUnseenMemo;
        if (m != null && m[0] == opp && m[1] == myPool && java.util.Arrays.equals((long[]) m[2], key)) {
            UNSEEN_HITS.incrementAndGet();
            @SuppressWarnings("unchecked")
            final Map<String, Double> hit = (Map<String, Double>) m[3];
            if (UNSEEN_AUDIT) {
                UNSEEN_AUDITED.incrementAndGet();
                if (!unseenExpected0(g, opp, myPool).equals(hit) && UNSEEN_MISMATCH.incrementAndGet() <= 10) {
                    System.out.println("[unseenmemo] MISMATCH " + opp + " key " + java.util.Arrays.toString(key));
                    System.out.flush();
                }
            }
            return hit;
        }
        final Map<String, Double> r = unseenExpected0(g, opp, myPool);
        g.azUnseenMemo = new Object[]{opp, myPool, key, r};
        return r;
    }

    /**
     * Everything unseenExpected reads, as numbers that move whenever it could change -- the game's
     * mutation epoch (any event, so a card turned face up or renamed), the sizes of the opponent's library and hand,
     * the change counters of their battlefield, graveyard and exile, this game's seen record (it only grows: observe
     * merges by max, so its sum moves at every change) and the earlier games' evidence. A lookahead copy asks once per
     * copy about the same live game, which does not change between the copies of one decision. Bypassed under a combat
     * overlay (its graveyard joins the revealed cards). -Daz.unseenmemoaudit recomputes every hit.
     */
    private static long[] unseenKey(Game g, Player opp) {
        long seenSum = 0;
        final Map<String, Integer> seen = seenOf(g, opp);
        for (final Integer v : seen.values()) {
            seenSum += v;
        }
        final List<Map<String, Integer>> prior = priorGames(g, opp);
        return new long[]{MutationEpoch.current(g), opp.getZone(ZoneType.Library).size(), opp.getZone(ZoneType.Hand).size(),
                opp.getZone(ZoneType.Battlefield).azMod, opp.getZone(ZoneType.Graveyard).azMod, opp.getZone(ZoneType.Exile).azMod,
                seenSum, seen.size(), prior == null ? -1 : prior.size()};
    }

    private static final boolean UNSEEN_AUDIT = AzFlags.on("unseenmemoaudit");
    static final java.util.concurrent.atomic.AtomicLong UNSEEN_HITS = new java.util.concurrent.atomic.AtomicLong(),
            UNSEEN_AUDITED = new java.util.concurrent.atomic.AtomicLong(), UNSEEN_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    static String unseenReport() {
        return String.format("unseenmemo %,d hits%s", UNSEEN_HITS.get(), UNSEEN_AUDIT
                ? String.format(" | UNSEEN MEMO AUDIT: %,d compared, %,d mismatches", UNSEEN_AUDITED.get(), UNSEEN_MISMATCH.get()) : "");
    }

    private static Map<String, Double> unseenExpected0(Game g, Player opp, CardPool myPool) {
        final Map<String, Double> out = new LinkedHashMap<>();
        final SetPrior sp = setFor(myPool);
        if (sp == null || opp == null) {
            return out;
        }
        final int nUnseen = opp.getZone(ZoneType.Library).size() + opp.getCardsIn(ZoneType.Hand).size();
        final Map<String, Integer> rev = revealed(opp);
        final List<Map<String, Integer>> ev = evidence(g, opp, rev);
        final String wkey = sp.name + "|" + ev;
        final String key = wkey + "|" + rev + "|" + nUnseen;
        final Map<String, Double> memo = EXPECTED.get(key);
        final int ov = CombatOverlay.active() ? 1 : 0;
        if (memo != null) {
            EXP_HITS.incrementAndGet();
            E_HITS[ov].increment();
            return memo;
        }
        EXP_MISSES.incrementAndGet();
        E_MISSES[ov].increment();
        final Weights m = weights(sp, ev, wkey);
        final int[] now = nowCounts(sp, rev);
        final int nc = sp.cards.length;
        final double[] eEst = m.e0.clone(), eCon = m.c0.clone();
        for (int j = 0; j < nc; j++) {
            if (now[j] <= 0) {
                continue;
            }
            double a = 0, c = 0;
            for (int t = 0; t < sp.byCardDeck[j].length; t++) {
                final int d = sp.byCardDeck[j][t];
                final double rem = Math.max(0, sp.byCardCnt[j][t] - now[j]);
                a += m.w[d] * rem;
                if (m.keep[d]) {
                    c += rem;
                }
            }
            eEst[j] = a;
            eCon[j] = c;
        }
        double total = 0;
        final double[] e = new double[nc];
        for (int j = 0; j < nc; j++) {
            e[j] = (1 - mix) * eEst[j] + mix * eCon[j] / Math.max(1, m.nk);
            total += e[j];
        }
        if (total <= 0 || nUnseen <= 0) {
            return out;
        }
        for (int j = 0; j < nc; j++) {
            if (e[j] > 0) {
                out.put(sp.cards[j], e[j] * nUnseen / total);
            }
        }
        final Map<String, Double> frozen = java.util.Collections.unmodifiableMap(out);
        EXPECTED.put(key, frozen);
        return frozen;
    }

    /**
     * One concrete draw of the opponent's hidden cards (hand plus library, their public count), from the mixture the
     * encoder's expected multiset averages over: with probability 1 - mix a deck from the posterior, otherwise one of
     * the colour-consistent decks uniformly, minus the cards public now. A sampled deck is one a pod could have built;
     * rounding the expectation instead gives a blend no deck matches. Short of the hidden count, further draws top it up
     * (the count sets every draw and decking odds, so it must be exact). Null when there is no prior for our set.
     */
    static List<String> sampleHidden(Game g, Player opp, CardPool myPool, java.util.Random rng) {
        final SetPrior sp = setFor(myPool);
        if (sp == null || opp == null) {
            return null;
        }
        final int nUnseen = opp.getZone(ZoneType.Library).size() + opp.getCardsIn(ZoneType.Hand).size();
        final Map<String, Integer> rev = revealed(opp);
        final Weights m = weights(sp, evidence(g, opp, rev));
        final int[] now = nowCounts(sp, rev);
        final List<String> out = new ArrayList<>(nUnseen);
        for (int draw = 0; draw < 8 && out.size() < nUnseen; draw++) {
            final int d = pick(m, rng);
            final List<String> rem = new ArrayList<>();
            for (int k = 0; k < sp.idx[d].length; k++) {
                final int j = sp.idx[d][k];
                for (int c = Math.max(0, sp.cnt[d][k] - now[j]); c > 0; c--) {
                    rem.add(sp.cards[j]);
                }
            }
            java.util.Collections.shuffle(rem, rng);
            for (String n : rem) {
                if (out.size() == nUnseen) {
                    break;
                }
                out.add(n);
            }
        }
        return out.size() == nUnseen ? out : null;
    }

    private static int pick(Weights m, java.util.Random rng) {
        final int nd = m.w.length;
        if (rng.nextDouble() < mix && m.nk > 0) {
            int t = rng.nextInt(m.nk);
            for (int d = 0; d < nd; d++) {
                if (m.keep[d] && t-- == 0) {
                    return d;
                }
            }
        }
        double u = rng.nextDouble();
        for (int d = 0; d < nd; d++) {
            u -= m.w[d];
            if (u <= 0) {
                return d;
            }
        }
        return nd - 1;
    }

    /** The opponent's identity for keys that must not depend on their true list (the mulligan M-table). */
    static String keyFor(CardPool myPool) {
        final SetPrior sp = setFor(myPool);
        return "estimate:" + (sp == null ? "?" : sp.name);
    }
}
