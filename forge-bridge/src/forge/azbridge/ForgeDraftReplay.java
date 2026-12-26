package forge.azbridge;

import forge.StaticData;
import forge.card.ColorSet;
import forge.card.MagicColor;
import forge.gamemodes.limited.CardRanker;
import forge.item.PaperCard;

import java.io.BufferedReader;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/**
 * What would Forge's draft bot pick, given a HUMAN's draft so far? Replays recorded drafts pick by pick through Forge's
 * own {@link CardRanker#rankCardsInPack} -- the rank file, the off-colour penalty and the DeckHints synergy scoring --
 * with the pool and colours the human's picks built, and writes the bot's top card for every pick.
 *
 * <p>Input (--in, a program argument): TSV {@code draft \t pick \t human_card \t pack card|card|...}, a draft's rows in pick order.
 * Output (--out): TSV {@code draft \t pick \t forge_card}, one flushed line per pick.
 *
 * <p>The colour bookkeeping is {@code LimitedPlayerAI}'s {@code DeckColors} (package-private there, so mirrored here):
 * each pick's colours are added until two are chosen, after which off-colour cards take Forge's penalty. Here the
 * HUMAN's pick updates it, because the pool is the human's; the bot is asked "what would you take from this pool".
 */
public final class ForgeDraftReplay {
    private ForgeDraftReplay() {
    }

    private static final int MAX_COLORS = 2;

    public static void main(String[] args) throws Exception {
        System.out.println(AzFlags.describe());   // what this run resolved every switch to
        JvmCheck.require();
        ForgeRuntime.ensureForge();
        final ToolArgs ta = ToolArgs.parse("forgedraftreplay", args, "in", "out", "set");
        final String set = ta.str("set", "FDN");
        final String in = ta.need("in");
        final String outFile = ta.need("out");
        System.out.println(ta.describe());
        final List<String> lines = Files.readAllLines(Paths.get(in), StandardCharsets.UTF_8);
        int missing = 0;
        long n = 0;
        try (PrintWriter out = new PrintWriter(Files.newBufferedWriter(Paths.get(outFile),
                StandardCharsets.UTF_8))) {
            String curDraft = null;
            List<PaperCard> pool = new ArrayList<>();
            int colorMask = 0;
            for (String line : lines) {
                final String[] f = line.split("\t", -1);
                if (f.length < 4) {
                    continue;
                }
                if (!f[0].equals(curDraft)) {
                    curDraft = f[0];
                    pool = new ArrayList<>();
                    colorMask = 0;
                }
                final List<PaperCard> pack = new ArrayList<>();
                for (String nm : f[3].split("\\|")) {
                    final PaperCard pc = card(nm, set);
                    if (pc != null) {
                        pack.add(pc);
                    } else {
                        missing++;
                    }
                }
                final ColorSet chosen = ColorSet.fromMask(colorMask);
                final boolean canAdd = chosen.countColors() < MAX_COLORS;
                String pick = "";
                if (!pack.isEmpty()) {
                    pick = CardRanker.rankCardsInPack(pack, pool, chosen, canAdd).get(0).getName();
                }
                out.println(f[0] + "\t" + f[1] + "\t" + pick);
                out.flush();
                final PaperCard human = card(f[2], set);
                if (human != null) {
                    pool.add(human);
                    if (canAdd) {
                        colorMask = addColorsOf(colorMask, human);
                    }
                }
                if (++n % 20000 == 0) {
                    System.out.println("replayed " + n + " picks");
                }
            }
        }
        System.out.println("ForgeDraftReplay: " + n + " picks, " + missing + " pack cards not found");
        System.exit(0);
    }

    /** DeckColors.addColorsOf: add the card's deckbuilding colours, in WUBRG order, until two are chosen. */
    private static int addColorsOf(int mask, PaperCard c) {
        final ColorSet chosen = ColorSet.fromMask(mask);
        final ColorSet toAdd = chosen.inverse().getSharedColors(c.getRules().getDeckbuildingColors());
        int cnt = chosen.countColors();
        if (cnt >= MAX_COLORS || toAdd.isColorless()) {
            return mask;
        }
        for (final byte color : MagicColor.WUBRG) {
            if (toAdd.hasAnyColor(color)) {
                mask |= color;
                cnt++;
            }
            if (cnt >= MAX_COLORS) {
                break;
            }
        }
        return mask;
    }

    /** The set's printing when there is one (the rank file is keyed by edition), else any printing. */
    private static PaperCard card(String name, String set) {
        PaperCard pc = StaticData.instance().getCommonCards().getCard(name, set);
        if (pc == null) {
            pc = StaticData.instance().getCommonCards().getCard(name);
        }
        return pc;
    }
}
