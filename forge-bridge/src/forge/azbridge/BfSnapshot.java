package forge.azbridge;

import java.util.List;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.zone.ZoneType;

/**
 * a zone type's last state at one position of its game's BfLog. Creating one, or handing it on, costs
 * nothing; "was this card there" and "which object was it" are answered from the log; the list is built only when a
 * reader iterates it (or reads it by index, or changes it). Each holder gets its own instance (fresh()), so a reader
 * that changes its copy changes no one else's, as Forge's copies guaranteed.
 *
 * <p>*** EVERY METHOD OF FCollection IS OVERRIDDEN to build the list first. *** FCollection keeps its list private, so an
 * unbuilt instance is empty underneath; a method left out here would answer from that empty list. clone() is final and
 * cannot be overridden: nothing clones a last state.
 */
public final class BfSnapshot extends CardCollection {
    private static final long serialVersionUID = 1L;
    private final transient Game game;
    private final ZoneType zt;
    private final int pos;
    /** -Daz.lkilogaudit: Forge's list at the same moment. */
    private final transient List<Card> stock;
    private boolean built;

    public BfSnapshot(final Game game, final ZoneType zt, final List<Card> stockForAudit) {
        this(game, zt, BfLog.of(game).pos(), stockForAudit);
        BfLog.SNAPSHOTS.incrementAndGet();
    }

    private BfSnapshot(final Game game, final ZoneType zt, final int pos, final List<Card> stock) {
        super();
        this.game = game;
        this.zt = zt;
        this.pos = pos;
        this.stock = stock;
    }

    /** The same moment, for another holder (built or not, its own list). */
    public BfSnapshot fresh() {
        return new BfSnapshot(game, zt, pos, stock);
    }

    public int pos() {
        return pos;
    }

    /** -Daz.lkilogaudit: Forge's list at the same moment (null outside the audit). */
    public List<Card> stockList() {
        return stock;
    }

    public Game game() {
        return game;
    }

    private void built() {
        if (built) {
            return;
        }
        built = true;
        if (BfLog.WHO) {   // -Daz.lkilogwho: which reader built the list (the first frame outside the collections)
            for (final StackTraceElement f : new Throwable().getStackTrace()) {
                final String k = f.getClassName();
                if (!k.startsWith("forge.azbridge.BfSnapshot") && !k.startsWith("forge.util.collect") && !k.startsWith("java.")
                        && !k.startsWith("forge.game.card.CardCollection") && !k.startsWith("forge.game.card.CardLists")
                        && !k.startsWith("com.google")) {
                    BfLog.who(zt + " " + k.substring(k.lastIndexOf('.') + 1) + "." + f.getMethodName() + ":" + f.getLineNumber());
                    break;
                }
            }
        }
        final List<Card> l = BfLog.of(game).listAt(game, pos, zt);
        if (stock != null) {
            boolean same = l.size() == stock.size();
            for (int i = 0; same && i < l.size(); i++) {
                same = l.get(i) == stock.get(i);
            }
            BfLog.audit(same, zt + " list built at " + pos + ": " + l + " vs Forge " + stock);
        }
        for (final Card c : l) {
            super.add(c);
        }
    }

    /** The object with this card's id the zone held then, or null; from the log unless a rewrite came after. */
    public Card member(final Card c) {
        final BfLog log = BfLog.of(game);
        if (built || log.wholeAfter(pos, zt, false)) {
            BfLog.ASKED_BY_LIST.incrementAndGet();
            built();
            return super.get(c);
        }
        BfLog.ASKED.incrementAndGet();
        final Card m = log.memberAt(game, pos, zt, c.getId());
        if (stock != null) {
            Card s = null;
            for (final Card x : stock) {
                if (x.getId() == c.getId()) {
                    s = x;
                    break;
                }
            }
            BfLog.audit(s == m, zt + " member " + c + " at " + pos + ": log " + m + " vs Forge " + s);
        }
        return m;
    }

    /** The cards that left (or phased) since, in this last state's order; null: walk the built list instead. */
    public List<Card> departed() {
        return BfLog.of(game).departedSince(game, pos);
    }

    /** Of {@code carriers} (cards carrying what a reader looks for), the ones this last state held, with the cards that
     *  left since, in its order; null: iterate the built list instead. */
    public List<Card> heldThen(final Iterable<Card> carriers) {
        return BfLog.of(game).heldThen(game, pos, carriers);
    }

    /** The cards on the battlefield now that this last state lacks. */
    public List<Card> entered() {
        return BfLog.of(game).enteredSince(game, pos);
    }

    @Override
    public boolean contains(final Object o) {
        if (o instanceof Card c) {
            return member(c) != null;
        }
        built();
        return super.contains(o);
    }

    /** FCollection's get(T): the element equal to {@code c}, or {@code c} itself when there is none. */
    @Override
    public Card get(final Card c) {
        if (c == null) {
            return null;
        }
        final Card m = member(c);
        return m != null ? m : c;
    }

    @Override
    public boolean equals(Object o) {
        built();
        return super.equals(o);
    }

    @Override
    public int hashCode() {
        built();
        return super.hashCode();
    }

    @Override
    public String toString() {
        built();
        return super.toString();
    }

    @Override
    public Card getFirst() {
        built();
        return super.getFirst();
    }

    @Override
    public Card getLast() {
        built();
        return super.getLast();
    }

    @Override
    public int size() {
        built();
        return super.size();
    }

    @Override
    public boolean isEmpty() {
        built();
        return super.isEmpty();
    }

    @Override
    public java.util.Set<Card> asSet() {
        built();
        return super.asSet();
    }

    @Override
    public java.util.Iterator<Card> iterator() {
        built();
        return super.iterator();
    }

    @Override
    public Object[] toArray() {
        built();
        return super.toArray();
    }

    @Override
    public <X> X[] toArray(X[] a) {
        built();
        return super.toArray(a);
    }

    @Override
    public boolean add(Card e) {
        built();
        return super.add(e);
    }

    @Override
    public boolean remove(Object o) {
        built();
        return super.remove(o);
    }

    @Override
    public boolean removeIf(java.util.function.Predicate<? super Card> f) {
        built();
        return super.removeIf(f);
    }

    @Override
    public boolean containsAll(java.util.Collection<?> c) {
        built();
        return super.containsAll(c);
    }

    @Override
    public boolean addAll(java.util.Collection<? extends Card> c) {
        built();
        return super.addAll(c);
    }

    @Override
    public boolean addAll(Iterable<? extends Card> c) {
        built();
        return super.addAll(c);
    }

    @Override
    public boolean addAll(Card[] c) {
        built();
        return super.addAll(c);
    }

    @Override
    public boolean addAll(int i, java.util.Collection<? extends Card> c) {
        built();
        return super.addAll(i, c);
    }

    @Override
    public boolean removeAll(java.util.Collection<?> c) {
        built();
        return super.removeAll(c);
    }

    @Override
    public boolean removeAll(Iterable<?> c) {
        built();
        return super.removeAll(c);
    }

    @Override
    public boolean retainAll(java.util.Collection<?> c) {
        built();
        return super.retainAll(c);
    }

    @Override
    public void clear() {
        built();
        super.clear();
    }

    @Override
    public Card get(int i) {
        built();
        return super.get(i);
    }

    @Override
    public Card set(int i, Card e) {
        built();
        return super.set(i, e);
    }

    @Override
    public Card replace(int i, Card e) {
        built();
        return super.replace(i, e);
    }

    @Override
    public void add(int i, Card e) {
        built();
        super.add(i, e);
    }

    @Override
    public Card remove(int i) {
        built();
        return super.remove(i);
    }

    @Override
    public int indexOf(Object o) {
        built();
        return super.indexOf(o);
    }

    @Override
    public int lastIndexOf(Object o) {
        built();
        return super.lastIndexOf(o);
    }

    @Override
    public java.util.ListIterator<Card> listIterator() {
        built();
        return super.listIterator();
    }

    @Override
    public java.util.ListIterator<Card> listIterator(int i) {
        built();
        return super.listIterator(i);
    }

    @Override
    public CardCollection subList(int a, int b) {
        built();
        return super.subList(a, b);
    }

    @Override
    public void sort() {
        built();
        super.sort();
    }

    @Override
    public void sort(java.util.Comparator<? super Card> c) {
        built();
        super.sort(c);
    }

    @Override
    public Iterable<Card> threadSafeIterable() {
        built();
        return super.threadSafeIterable();
    }

    @Override
    public java.util.stream.Stream<Card> stream() {
        built();
        return super.stream();
    }

    @Override
    public boolean anyMatch(java.util.function.Predicate<? super Card> f) {
        built();
        return super.anyMatch(f);
    }

    @Override
    public boolean allMatch(java.util.function.Predicate<? super Card> f) {
        built();
        return super.allMatch(f);
    }

    @Override
    public CardCollection filter(java.util.function.Predicate<? super Card> f) {
        built();
        return super.filter(f);
    }
}
