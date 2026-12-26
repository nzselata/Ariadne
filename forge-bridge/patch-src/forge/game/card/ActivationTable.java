package forge.game.card;

import com.google.common.collect.ForwardingTable;
import com.google.common.collect.HashBasedTable;
import com.google.common.collect.HashMultiset;
import com.google.common.collect.Multiset;
import com.google.common.collect.Table;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.staticability.StaticAbility;

import java.util.Objects;
import java.util.Optional;

public class ActivationTable extends ForwardingTable<SpellAbility, Optional<StaticAbility>, Multiset<Player>> {
    // AZ BRIDGE PATCH: the table is created on first use. Every Card carries three of these and nearly all stay empty
    // for the card's life, while game copies and LKI snapshots construct Cards by the thousand. Reads of a table that
    // was never created answer as the empty table would; anything else creates it first, so behaviour is unchanged.
    Table<SpellAbility, Optional<StaticAbility>, Multiset<Player>> dataTable;

    @Override
    protected Table<SpellAbility, Optional<StaticAbility>, Multiset<Player>> delegate() {
        if (dataTable == null) {
            dataTable = HashBasedTable.create();
        }
        return dataTable;
    }

    @Override
    public boolean contains(Object rowKey, Object columnKey) {
        return dataTable != null && dataTable.contains(rowKey, columnKey);
    }

    @Override
    public Multiset<Player> get(Object rowKey, Object columnKey) {
        return dataTable == null ? null : dataTable.get(rowKey, columnKey);
    }

    @Override
    public boolean isEmpty() {
        return dataTable == null || dataTable.isEmpty();
    }

    @Override
    public int size() {
        return dataTable == null ? 0 : dataTable.size();
    }

    @Override
    public void clear() {
        if (dataTable != null) {
            dataTable.clear();
        }
    }

    protected SpellAbility getOriginal(SpellAbility sa) {
        SpellAbility original = null;
        SpellAbility root = sa.getRootAbility();

        // because trigger spell abilities are copied, try to get original one
        if (root.isTrigger()) {
            original = root.getTrigger().getOverridingAbility();
        } else {
            original = Objects.requireNonNullElse(root.getOriginalAbility(), root);
        }
        return original;
    }

    public void add(SpellAbility sa) {
        SpellAbility root = sa.getRootAbility();
        SpellAbility original = getOriginal(sa);

        if (original != null) {
            Optional<StaticAbility> st = Optional.ofNullable(root.getGrantorStatic());

            Multiset<Player> activators = Objects.requireNonNullElseGet(get(original, st), HashMultiset::create);
            activators.add(sa.getActivatingPlayer());
            delegate().put(original, st, activators);
        }
    }

    public int get(SpellAbility sa) {
        return getActivators(sa).size();
    }

    public Multiset<Player> getActivators(SpellAbility sa) {
        SpellAbility root = sa.getRootAbility();
        SpellAbility original = getOriginal(sa);
        Optional<StaticAbility> st = Optional.ofNullable(root.getGrantorStatic());

        if (contains(original, st)) {
            return get(original, st);
        }
        return HashMultiset.create();
    }
}
