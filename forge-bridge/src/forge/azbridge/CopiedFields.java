package forge.azbridge;

import forge.game.card.Card;

import java.util.ArrayList;
import java.util.List;
import java.util.function.BiConsumer;
import java.util.function.Function;

/**
 * The per-card fields a game copy carries: ONE list, read by the copier (GameSnapshot.azCopyCardFields runs every row's
 * copy, in this order) and by the copy audit (CopyAudit compares every row's value on the copy with the original's).
 * So a field the copier carries is a field the audit checks; a new hand-copied field is a new row here, never a line
 * in the copier alone.
 *
 * <p>A row with no copy is carried elsewhere and checked here: built by Forge's copyCard from the card's states, carried
 * with the card's effect state (Card.azCopyStateFrom: layer tables, counters, damage, permissions), or a link to another
 * object translated through the copier's map (GameSnapshot.azCopyCardState: attachments, exile links, remembered and
 * imprinted cards).
 *
 * <p>The copy rows run in this order on purpose: setState must come after the clone states (a clone's current state is
 * one of them), and the setters before it write the card's own fields, never a characteristic.
 */
public final class CopiedFields {
    private CopiedFields() {
    }

    /** One field: its audit name, its value as the audit compares it, and how the copier carries it (null: elsewhere). */
    public static final class Row {
        public final String name;
        final Function<Card, Object> value;
        final BiConsumer<Card, Card> copy;

        Row(String name, Function<Card, Object> value, BiConsumer<Card, Card> copy) {
            this.name = name;
            this.value = value;
            this.copy = copy;
        }
    }

    private static final List<Row> ROWS = new ArrayList<>();

    private static void copied(String name, Function<Card, Object> value, BiConsumer<Card, Card> copy) {
        ROWS.add(new Row(name, value, copy));
    }

    private static void checked(String name, Function<Card, Object> value) {
        ROWS.add(new Row(name, value, null));
    }

    private static Object id(final forge.game.GameEntity e) {
        return e == null ? "-" : e.getId();
    }

    private static List<Integer> ids(final Iterable<? extends forge.game.GameEntity> es) {
        final List<Integer> l = new ArrayList<>();
        if (es != null) {
            for (final forge.game.GameEntity e : es) {
                l.add(e.getId());
            }
        }
        java.util.Collections.sort(l);
        return l;
    }

    static {
        // ---- carried by the copier (GameSnapshot.azCopyCardFields), in its order ----
        copied("gametimestamp", Card::getGameTimestamp, (f, n) -> n.setGameTimestamp(f.getGameTimestamp()));
        copied("layertimestamp", Card::getLayerTimestamp, (f, n) -> n.setLayerTimestamp(f.getLayerTimestamp()));
        copied("tapped", Card::isTapped, (f, n) -> n.setTapped(f.isTapped()));
        copied("facedown", Card::isFaceDown, (f, n) -> n.setFaceDown(f.isFaceDown()));
        copied("manifested", c -> c.getManifestedSA() == null ? "-" : c.getManifestedSA().getId(),
                (f, n) -> n.setManifested(f.getManifestedSA()));
        copied("sick", Card::hasSickness, (f, n) -> n.setSickness(f.hasSickness()));
        // the turn a card entered its zone is the card's own record ("lands that entered this turn", the land drop the
        // encoder reads); placing the copy in its zone stamps another turn
        copied("turninzone", Card::getTurnInZone, (f, n) -> n.setTurnInZone(f.getTurnInZone()));
        // a card's choices travel with it (a Siege's mode, a chosen type or colour, a named card): copyCard builds the card
        // from its stats and leaves them unset, so a copied Outpost Siege had no mode and never triggered
        copied("chosenmode", Card::getChosenMode, (f, n) -> n.setChosenMode(f.getChosenMode()));
        copied("chosentype", Card::getChosenType, (f, n) -> n.setChosenType(f.getChosenType()));
        copied("chosentype2", Card::getChosenType2, (f, n) -> n.setChosenType2(f.getChosenType2()));
        copied("chosencolors", c -> String.valueOf(c.getChosenColors()),
                (f, n) -> n.setChosenColors(com.google.common.collect.Lists.newArrayList(f.getChosenColors())));
        copied("namedcards", c -> String.valueOf(c.getNamedCards()),
                (f, n) -> n.setNamedCards(com.google.common.collect.Lists.newArrayList(f.getNamedCards())));
        copied("chosennumber", c -> c.hasChosenNumber() ? c.getChosenNumber() : "-", (f, n) -> {
            if (f.hasChosenNumber()) {
                n.setChosenNumber(f.getChosenNumber());
            }
        });
        copied("chosenevenodd", Card::getChosenEvenOdd, (f, n) -> n.setChosenEvenOdd(f.getChosenEvenOdd()));
        // monstrous and renowned are the card's own flags (what "if it's monstrous" statics read), not characteristics:
        // copyCard leaves them unset
        copied("monstrous", Card::isMonstrous, (f, n) -> n.setMonstrous(f.isMonstrous()));
        copied("renowned", Card::isRenowned, (f, n) -> n.setRenowned(f.isRenowned()));
        // a clone is its clone states (Phantasmal Image copying Lord of the Unreal IS a Lord); copyCard builds the card
        // from its own states only, so without these a copied clone was its uncloned self
        copied("clonestates", c -> String.valueOf(c.getCloneStates().keySet()), (f, n) -> {
            for (final java.util.Map.Entry<Long, forge.game.card.CardCloneStates> e : f.getCloneStates().entrySet()) {
                n.addCloneState(e.getValue().copy(n, true), e.getKey());
            }
        });
        copied("state", Card::getCurrentStateName, (f, n) -> n.setState(f.getCurrentStateName(), false));

        // ---- carried elsewhere (copyCard, Card.azCopyStateFrom, GameSnapshot.azCopyCardState), checked here ----
        checked("name", Card::getName);
        checked("type", c -> String.valueOf(c.getType()));
        checked("pt", c -> c.getNetPower() + "/" + c.getNetToughness());
        checked("color", c -> String.valueOf(c.getColor()));
        checked("counters", c -> {
            final java.util.TreeMap<String, Integer> counters = new java.util.TreeMap<>();
            for (final com.google.common.collect.Multiset.Entry<?> e : c.getCounters().entrySet()) {
                counters.put(String.valueOf(e.getElement()), e.getCount());
            }
            return counters;
        });
        checked("damage", Card::getDamage);
        checked("deathtouchdamage", Card::hasBeenDealtDeathtouchDamage);
        checked("keywords", c -> {
            final List<String> kw = new ArrayList<>();
            for (final forge.game.keyword.KeywordInterface k : c.getKeywords()) {
                kw.add(k.getOriginal());
            }
            java.util.Collections.sort(kw);
            return kw;
        });
        checked("hiddenkw", c -> com.google.common.collect.Lists.newArrayList(c.getHiddenExtrinsicKeywords()));
        checked("statics", c -> c.getStaticAbilities().size());
        checked("triggers", c -> c.getTriggers().size());
        checked("replacements", c -> c.getReplacementEffects().size());
        checked("abilities", c -> c.getSpellAbilities().size());
        checked("mayplay", c -> c.getMayPlay().size());
        checked("blocks", c -> c.canBlockAny() ? "any" : String.valueOf(c.canBlockAdditional()));
        checked("attachedto", c -> id(c.getEntityAttachedTo()));
        checked("cloneorigin", c -> id(c.getCloneOrigin()));
        checked("haunting", c -> id(c.getHaunting()));
        checked("effectsource", c -> id(c.getEffectSource()));
        checked("paired", c -> id(c.getPairedWith()));
        checked("copiedpermanent", c -> id(c.getCopiedPermanent()));
        checked("exiledwith", c -> id(c.getExiledWith()));
        checked("exiledby", c -> id(c.getExiledBy()));
        checked("remembered", c -> {
            final List<Object> r = new ArrayList<>();
            for (final Object o : c.getRemembered()) {
                r.add(o instanceof forge.game.GameEntity e ? e.getId() : o.getClass().getSimpleName());
            }
            r.sort(java.util.Comparator.comparing(String::valueOf));
            return r;
        });
        checked("imprinted", c -> ids(c.getImprintedCards()));
    }

    /** Every row, in order: the copier's rows first, then the rows checked only. */
    public static List<Row> rows() {
        return java.util.Collections.unmodifiableList(ROWS);
    }

    /** The copier: every row it carries, from {@code from} onto its copy {@code to}, in the list's order. */
    public static void copy(final Card from, final Card to) {
        for (final Row r : ROWS) {
            if (r.copy != null) {
                r.copy.accept(from, to);
            }
        }
    }

    /** The audit: every row's value on {@code c}, as "name=value" in the list's order. */
    public static List<String> values(final Card c) {
        final List<String> f = new ArrayList<>(ROWS.size());
        for (final Row r : ROWS) {
            f.add(r.name + "=" + r.value.apply(c));
        }
        return f;
    }
}
