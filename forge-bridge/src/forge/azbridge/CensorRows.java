package forge.azbridge;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

/**
 * The judge's CENSORED card rows: a card read with the activated abilities a Pithing Needle or a Phyrexian Revoker stops
 * taken out (tools/censor_card_rows.py). The judge reads a card's abilities only from its matrix row, never from the
 * live card, so "this card's abilities can't be activated" reaches it only as such a row: the card's script re-parsed
 * without those abilities, its structured block and residual its own.
 *
 * <p>The rows extend the judge's own matrix past its last row (CardMatrix.withExtraRows). No name in the index resolves
 * to them; only an overlay's {@code censored} map does (CombatOverlay, ZoneEncode.rowOf), so every other valuation is the
 * matrix as it was. Variants: {@code nonmana} (every activated ability but mana abilities: Needle's ValidSA) and
 * {@code all} (Revoker).
 *
 * <p>*** THE FILE NAMES THE MATRIX IT EXTENDS, AND ANY OTHER IS REFUSED. *** A censored row is a row of one
 * representation; beside another matrix it would be a different card, embedded confidently. One judge per JVM: the
 * global rows are fixed when its matrix is loaded.
 */
final class CensorRows {
    private static final byte[] MAGIC = {'A', 'Z', 'X', '1'};

    /** The loaded judge's censored rows, or null (the pilot has no solver_censor.bin). */
    static volatile CensorRows ACTIVE;

    private final Path file;
    private final Map<String, Integer> rowOf;

    private CensorRows(Path file, Map<String, Integer> rowOf) {
        this.file = file;
        this.rowOf = rowOf;
    }

    /** {@code m} with the rows of {@code file} after its own; the rows' global numbers registered in {@link #ACTIVE}. */
    static synchronized CardMatrix attach(Path file, CardMatrix m) throws IOException {
        final CensorRows prior = ACTIVE;
        if (prior != null && !prior.file.equals(file.toAbsolutePath())) {
            throw new IllegalStateException("censored rows " + prior.file + " are loaded; a second judge's " + file
                    + " would renumber them");
        }
        final ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        for (byte x : MAGIC) {
            if (b.get() != x) {
                throw new IOException("not an AZX1 censored-row file: " + file);
            }
        }
        final String sig = str(b);
        if (!sig.equals(m.sig())) {
            throw new IllegalStateException(file + " extends card matrix " + sig + ", not this judge's " + m.sig());
        }
        final int count = b.getInt();
        final int dim = b.getInt();
        if (dim != m.dim()) {
            throw new IllegalStateException(file + " rows are " + dim + " wide, the matrix's " + m.dim());
        }
        final float[] data = new float[count * dim];
        final Map<String, Integer> rows = new HashMap<>();
        for (int k = 0; k < count; k++) {
            final String name = str(b);
            final String variant = str(b);
            b.asFloatBuffer().get(data, k * dim, dim);
            b.position(b.position() + dim * 4);
            rows.put(key(name, variant), m.rows() + k);
        }
        if (b.hasRemaining()) {
            throw new IOException(file + " has " + b.remaining() + " bytes past its " + count + " rows");
        }
        ACTIVE = new CensorRows(file.toAbsolutePath(), rows);
        System.out.println("CENSORED ROWS: " + count + " from " + file + " after the judge's " + m.rows() + " rows");
        return m.withExtraRows(data, count);
    }

    /** The global row of {@code name}'s censored {@code variant}, or null when the file has none. */
    Integer row(String name, String variant) {
        return rowOf.get(key(name, variant));
    }

    /**
     * The variant a CantBeActivated static stops: {@code all} without a ValidSA (Revoker), {@code nonmana} for
     * activated abilities but mana abilities (Needle), null for anything else (no row models it).
     */
    static String variantOf(forge.game.staticability.StaticAbility pin) {
        if (!pin.hasParam("ValidSA")) {
            return "all";
        }
        return "Activated.!ManaAbility".equals(pin.getParam("ValidSA").strip()) ? "nonmana" : null;
    }

    private static String key(String name, String variant) {
        return name.toLowerCase(java.util.Locale.ROOT) + "\u0000" + variant;
    }

    private static String str(ByteBuffer b) {
        final byte[] s = new byte[b.getInt()];
        b.get(s);
        return new String(s, StandardCharsets.UTF_8);
    }
}
