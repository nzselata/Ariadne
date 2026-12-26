package forge.azbridge;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Map;

import forge.deck.Deck;
import forge.item.PaperCard;

/**
 * Re-pick a constructed deck's LANDS for its spells ({@link NetBuilder#buildConstructedAround}): each listed deck keeps
 * its spells and its sideboard, and its lands are one of the mana teacher's options (ManaSim.TEACHERS) for exactly those
 * spells, picked by the option net, the land count fixed at the deck size less the spells. A deck whose spells changed
 * by hand gets the mana base the builder would give them, not the one left over from the spells it had.
 *
 * <p>What builds is one stack (-Daz.stack): the format's builders, card matrix and universe, the option net and the land
 * facts. Program arguments: {@code --manaonly=FILE} (one .dck path per line), {@code --set=CODE} (the universe's code),
 * {@code --temp=T} (the builder's temperature; 0 = greedy), {@code --seed=N}, {@code --out=DIR} (each deck is written
 * there under its own file name). ABSOLUTE paths: the JVM runs with the Forge install as its working directory.
 */
public final class ConstructedBuild {
    private ConstructedBuild() {
    }

    public static void main(String[] args) throws Exception {
        final ToolArgs a = ToolArgs.parse("constructedbuild", args, "manaonly", "set", "temp", "seed", "out");
        System.out.println(AzFlags.describe());   // what this run resolved every switch to
        JvmCheck.require();
        if (!new java.io.File("res").isDirectory()) {
            throw new IllegalStateException("ConstructedBuild must run with the working directory set to the Forge "
                    + "install (the one holding res/). Current dir: " + new java.io.File(".").getAbsolutePath());
        }
        ForgeRuntime.ensureForge();
        // one deck is built at a time here, so the mana teacher's trial bases take every core (ManaSim.setParallelism)
        ManaSim.setParallelism(Runtime.getRuntime().availableProcessors());
        final String code = a.need("set");
        final CardMatrix matrix = CardMatrix.load(Paths.get(Stack.need(Stack.DRAFT_MATRIX)));
        final Map<String, DraftUniverse> all = DraftUniverse.loadAll(Paths.get(Stack.need(Stack.DRAFT_UNIVERSE)), matrix);
        final DraftUniverse u = all.get(code);
        if (u == null) {
            throw new IllegalStateException("no universe " + code + " in " + Stack.need(Stack.DRAFT_UNIVERSE));
        }
        final String spellPath = Stack.need(Stack.BUILDER_SPELL);
        final String landPath = Stack.need(Stack.BUILDER_LAND);
        final BuilderNetLoader spellBlob = BuilderNetLoader.read(spellPath);
        final BuilderNet spell = spellBlob.build();
        final BuilderNetLoader ll = BuilderNetLoader.read(landPath);
        // the scalars are read before build(): build() refuses a blob with tensors nobody read
        final float landLogSigma = ll.landLogSigma();
        final float landOffset = ll.landOffset();
        final BuilderNet land = ll.build();
        System.out.printf("  builder parity at load: worst %.3e spell, %.3e land%n",
                BuilderNetParity.checkAtLoad(spellPath, spellBlob),
                BuilderNetParity.checkAtLoad(landPath, ll));
        // a constructed deck's lands are one of the mana teacher's options, picked by the option net
        final float temp = Float.parseFloat(a.str("temp", "1"));
        final long seed = a.l("seed", 1);
        final Path out = Paths.get(a.need("out"));
        Files.createDirectories(out);
        System.out.printf("ConstructedBuild: universe %s (%d cards + %d basics), temperature %.3f, seed %d%n",
                code, u.size(), u.nBasics, temp, seed);
        System.out.printf("  land net %s: %s; spell net %s%s; lands: %s%n", landPath,
                land.hasLandHead()
                        ? String.format("CATEGORICAL head, counts %d..%d", land.landHeadMin(),
                                land.landHeadMin() + land.landHeadCounts() - 1)
                        : String.format("Gaussian (sigma %.3f, offset %+.3f), lands in [%d, %d]", Math.exp(landLogSigma),
                                landOffset, NetBuilder.CONSTRUCTED_LAND_MIN, NetBuilder.CONSTRUCTED_LAND_MAX),
                spellPath, spell.hasLand() ? " (reads the land count)" : "",
                "the option net (" + NetBuilder.MANA_OPTION_NET + ") over the mana teacher's options");
        System.out.println("  mana teacher: " + (NetBuilder.LAND_FACTS.isEmpty() ? "off" : NetBuilder.LAND_FACTS + " ("
                + NetBuilder.MANA_SIM_SAMPLES + " sampled games, seed " + NetBuilder.MANA_SIM_SEED
                + ", options " + String.join(" ", ManaSim.TEACHERS) + ")"));
        final String manaOnly = a.need("manaonly");
        System.out.println(a.describe());
        final boolean[] isLand = NetBuilder.landSlots(u);
        final NetBuilder nb = new NetBuilder(spell, land, landLogSigma, landOffset, u, temp, seed, null, 0);
        int k = 0;
        for (String line : Files.readAllLines(Paths.get(manaOnly), StandardCharsets.UTF_8)) {
            if (line.isBlank() || line.startsWith("#")) {
                continue;
            }
            final Path in = Paths.get(line.trim());
            final Deck d = forge.deck.io.DeckSerializer.fromFile(in.toFile());
            if (d == null) {
                throw new IllegalStateException("could not load deck " + in);
            }
            final float[] placed = new float[u.builderSize()];
            int spells = 0;
            for (Map.Entry<PaperCard, Integer> e : d.getMain()) {
                final int j = u.builderIndexOf(e.getKey().getName());
                if (j < 0) {
                    throw new IllegalStateException(in + ": " + e.getKey().getName() + " is not in universe " + code);
                }
                if (!isLand[j]) {
                    placed[j] += e.getValue();
                    spells += e.getValue();
                }
            }
            final Deck built = nb.buildConstructedAround(k++, placed, NetBuilder.CONSTRUCTED_DECK_SIZE - spells);
            final StringBuilder sb = new StringBuilder("[metadata]\nName=" + in.getFileName() + " lands rebuilt\n[Main]\n");
            int lands = 0;
            int outSpells = 0;
            for (Map.Entry<PaperCard, Integer> e : built.getMain()) {
                sb.append(e.getValue()).append(' ').append(e.getKey().getName()).append('\n');
                final int j = u.builderIndexOf(e.getKey().getName());
                if (j >= 0 && isLand[j]) {
                    lands += e.getValue();
                } else {
                    outSpells += e.getValue();
                }
            }
            if (outSpells != spells) {
                throw new IllegalStateException(in + ": the rebuild changed the spells (" + spells + " -> " + outSpells + ")");
            }
            if (d.has(forge.deck.DeckSection.Sideboard)) {
                sb.append("[Sideboard]\n");
                for (Map.Entry<PaperCard, Integer> e : d.get(forge.deck.DeckSection.Sideboard)) {
                    sb.append(e.getValue()).append(' ').append(e.getKey().getName()).append('\n');
                }
            }
            Files.writeString(out.resolve(in.getFileName().toString()), sb.toString(), StandardCharsets.UTF_8);
            System.out.printf("  %s: %d spells kept, %d lands re-picked%n", in.getFileName(), spells, lands);
        }
        System.out.println("ConstructedBuild: done");
    }

}
