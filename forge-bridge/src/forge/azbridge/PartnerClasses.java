package forge.azbridge;

import forge.StaticData;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardLists;
import forge.game.player.Player;
import forge.item.PaperCard;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Which cards of a universe each card's own effect filter selects, decided by Forge's own matcher
 * ({@link CardLists#getValidCards}), never by a reading of the filter's text.
 *
 * <p>The filters come from tools/partner_classes.py, which takes them from the card dump (cards as Forge builds them).
 * Each filter is evaluated with its card as the source and this host's player as the controller, against every other
 * universe card built the same way and held in no zone: a deck card before the game. A property that only a game can
 * answer (attacking, counters on it, a chosen type, an X) is answered by Forge for a card in no zone, which is often
 * "no": the audit shows such a class empty or narrow, and the error column carries any filter Forge refused. Nothing is
 * dropped silently, because a missing class reads downstream as "this card wants nothing".
 *
 * <p>Run inside LoopFinder's game host ({@code --partners=<filters.tsv> --partnersuniverse=<names.txt>
 * --partnersout=<out.tsv>}). One row per filter, flushed per line; a row already in the output is skipped, so a killed
 * run resumes.
 */
final class PartnerClasses {
    static final String HEADER = "card\tsource\tparam\tfilter\tself_match\tn\tmembers\terror";

    private PartnerClasses() {
    }

    static void classify(Game game, Player me, Path filters, Path universe, Path out) throws IOException {
        final Map<String, Card> built = new LinkedHashMap<>();
        for (String raw : Files.readAllLines(universe, StandardCharsets.UTF_8)) {
            final String n = raw.replace("﻿", "").trim();
            if (n.isEmpty() || n.startsWith("#") || built.containsKey(n)) {
                continue;
            }
            final PaperCard pc = StaticData.instance().getCommonCards().getCard(n);
            if (pc == null) {
                throw new IllegalArgumentException("universe card not in Forge: " + n);
            }
            built.put(n, forge.game.card.CardFactory.getCard(pc, me, game));
        }
        final Set<String> done = new HashSet<>();
        final boolean fresh = !Files.exists(out) || Files.size(out) == 0;
        if (!fresh) {
            for (String l : Files.readAllLines(out, StandardCharsets.UTF_8)) {
                final String[] f = l.split("\t", -1);
                if (f.length >= 4 && !l.startsWith("card\t")) {
                    done.add(f[0] + "\t" + f[1] + "\t" + f[2] + "\t" + f[3]);
                }
            }
        }
        final List<String[]> rows = new ArrayList<>();
        for (String l : Files.readAllLines(filters, StandardCharsets.UTF_8)) {
            final String[] f = l.replace("﻿", "").split("\t", -1);
            if (f.length < 4 || l.startsWith("card\t")) {
                continue;
            }
            rows.add(f);
        }
        System.out.printf("PARTNERS %d universe cards, %d filters, %d already in %s%n", built.size(), rows.size(),
                done.size(), out);
        int n = 0;
        int failed = 0;
        try (BufferedWriter w = Files.newBufferedWriter(out, StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND)) {
            if (fresh) {
                w.write(HEADER);
                w.newLine();
                w.flush();
            }
            for (String[] f : rows) {
                final String key = f[0] + "\t" + f[1] + "\t" + f[2] + "\t" + f[3];
                if (!done.add(key)) {
                    continue;
                }
                final Card host = built.get(f[0]);
                if (host == null) {
                    throw new IllegalArgumentException("filter row names a card outside the universe: " + f[0]);
                }
                final List<String> members = new ArrayList<>();
                boolean self = false;
                String err = "";
                try {
                    for (Card c : CardLists.getValidCards(built.values(), f[3], me, host, null)) {
                        if (c == host) {
                            self = true;
                        } else {
                            members.add(c.getName());
                        }
                    }
                } catch (RuntimeException ex) {
                    Failures.fail("PartnerClasses.classify", ex);
                    failed++;
                    members.clear();
                    err = ex.toString().replace('\t', ' ').replace('\n', ' ');
                }
                w.write(String.join("\t", f[0], f[1], f[2], f[3], self ? "1" : "0", Integer.toString(members.size()),
                        String.join(";", members), err));
                w.newLine();
                w.flush();
                n++;
            }
        }
        System.out.printf("PARTNERS done: %d rows written, %d refused by Forge -> %s%n", n, failed, out);
    }
}
