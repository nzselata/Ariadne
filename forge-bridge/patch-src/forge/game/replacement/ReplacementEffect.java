/*
 * Forge: Play Magic: the Gathering.
 * Copyright (C) 2011  Forge Team
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package forge.game.replacement;

import java.util.List;
import java.util.Map;
import java.util.Objects;

import com.google.common.collect.*;

import forge.util.ITranslatable;
import org.apache.commons.lang3.StringUtils;

import forge.game.Game;
import forge.game.TriggerReplacementBase;
import forge.game.ability.AbilityFactory;
import forge.game.ability.AbilityKey;
import forge.game.ability.AbilityUtils;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.card.CardCollectionView;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;
import forge.util.CardTranslation;
import forge.util.Lang;
import forge.util.TextUtil;

/**
 * TODO: Write javadoc for this type.
 *
 */
public abstract class ReplacementEffect extends TriggerReplacementBase {
    // *** AZ BRIDGE PATCH: ATOMIC IDS. *** Stock is `private static int maxId` + `++maxId`, and equals()/hashCode()
    // compare the id ALONE. With N games on N threads in one JVM a lost update rolls the counter back, two objects
    // IN THE SAME GAME get the same id, Forge treats them as one, and a trigger / static / replacement silently
    // disappears (same-seed replays diverge under many threads and never on one; every divergence a dropped
    // ETB/dies trigger). An AtomicInteger is the whole fix; ids stay unique per JVM.
    // *** AND PER GAME. *** A JVM-global counter gives a replay DIFFERENT absolute ids than its base game, and
    // equals()/hashCode() use the id, so any HashSet/HashMap of these iterates in a different order: same-seed
    // replays diverge even SINGLE-threaded (every divergence a regeneration shield, a replacement effect).
    // Like Trigger's: an InheritableThreadLocal reset at game start (Match.prepareAllZones, on
    // the game thread; the AI's eval threads inherit it), from 1,000,000 so nothing minted before the reset collides.
    private static final InheritableThreadLocal<java.util.concurrent.atomic.AtomicInteger> AZ_MAX_ID_TL =
            new InheritableThreadLocal<java.util.concurrent.atomic.AtomicInteger>() {
                @Override
                protected java.util.concurrent.atomic.AtomicInteger initialValue() {
                    return new java.util.concurrent.atomic.AtomicInteger();
                }
            };
    public static void azResetIds() { AZ_MAX_ID_TL.set(new java.util.concurrent.atomic.AtomicInteger(1_000_000)); }
    private static int nextId() { return AZ_MAX_ID_TL.get().incrementAndGet(); }

    /** AZ BRIDGE: this thread's counter itself, swapped while the search mints objects of its own (azbridge.OwnIds). */
    public static java.util.concurrent.atomic.AtomicInteger azIdCounter() { return AZ_MAX_ID_TL.get(); }
    public static void azSetIdCounter(java.util.concurrent.atomic.AtomicInteger c) { AZ_MAX_ID_TL.set(c); }

    /** The ID. */
    private int id;

    private ReplacementType mode;

    private ReplacementLayer layer = ReplacementLayer.Other;

    /** The has run. */
    private boolean hasRun = false;

    private List<ReplacementEffect> otherChoices = null;
    private ReplacementEffectView view = null;

    /**
     * Gets the id.
     *
     * @return the id
     */
    public int getId() {
        return this.id;
    }

    /**
     * <p>
     * setID.
     * </p>
     *
     * @param id
     *            a int.
     */
    public final void setId(final int id) {
        this.id = id;
    }
    /**
     * Checks for run.
     *
     * @return the hasRun
     */
    public final boolean hasRun() {
        return this.hasRun;
    }

    /**
     * Instantiates a new replacement effect.
     *
     * @param map
     *            the map
     * @param host
     *            the host
     */
    public ReplacementEffect(final Map<String, String> map, final Card host, final boolean intrinsic) {
        this.id = nextId();
        this.intrinsic = intrinsic;
        originalMapParams.putAll(map);
        mapParams.putAll(map);
        this.setHostCard(host);
        if (map.containsKey("Layer")) {
            this.setLayer(ReplacementLayer.smartValueOf(map.get("Layer")));
        }
    }

    public ReplacementEffectView getView() {
        if (view == null)
            view = new ReplacementEffectView(this);
        else {
            view.updateHostCard(this);
            view.updateDescription(this);
        }
        return view;
    }
    /**
     * Sets the checks for run.
     *
     * @param hasRun
     *            the hasRun to set
     */
    public final void setHasRun(final boolean hasRun) {
        this.hasRun = hasRun;
    }

    public List<ReplacementEffect> getOtherChoices() {
        return otherChoices;
    }
    public void setOtherChoices(List<ReplacementEffect> choices) {
        this.otherChoices = choices;
    }

    /**
     * Can replace.
     *
     * @param runParams
     *            the run params
     * @return true, if successful
     */
    public abstract boolean canReplace(final Map<AbilityKey, Object> runParams);

    /**
     * <p>
     * requirementsCheck.
     * </p>
     * @param game
     *
     * @return a boolean.
     */
    public boolean requirementsCheck(Game game) {
        if (this.isSuppressed()) {
            return false; // Effect removed by effect
        }

        if (hasParam("PlayerTurn")) {
            if (getParam("PlayerTurn").equals("True")) {
                if (!game.getPhaseHandler().isPlayerTurn(getHostCard().getController())) {
                    return false;
                }
            } else {
                List<Player> players = AbilityUtils.getDefinedPlayers(getHostCard(), getParam("PlayerTurn"), this);
                if (!players.contains(game.getPhaseHandler().getPlayerTurn())) {
                    return false;
                }
            }
        }

        if (hasParam("ActivePhases")) {
            if (!PhaseType.parseRange(getParam("ActivePhases")).contains(game.getPhaseHandler().getPhase())) {
                return false;
            }
        }

        return meetsCommonRequirements(getMapParams());
    }

    public final ReplacementEffect copy(Card newHost, boolean lki) {
        return copy(newHost, lki, false);
    }
    /**
     * Gets the copy.
     *
     * @return the copy
     */
    public final ReplacementEffect copy(final Card host, final boolean lki, boolean keepTextChanges) {
        final ReplacementEffect res = (ReplacementEffect) clone();
        forge.azbridge.CopyTraits.note(this, res);

        copyHelper(res, host, lki || keepTextChanges);

        final SpellAbility sa = this.getOverridingAbility();
        if (sa != null) {
            final SpellAbility overridingAbilityCopy = sa.copy(host, lki);
            if (overridingAbilityCopy != null) {
                res.setOverridingAbility(overridingAbilityCopy);
            }
        }

        if (!lki) {
            if (!forge.azbridge.CopyTraits.keepIds()) {   // the id only
                res.setId(nextId());
            }
            res.setHasRun(false);
            res.setOtherChoices(null);
        }

        res.setActiveZone(validHostZones);
        res.setLayer(getLayer());
        return res;
    }

    /**
     * Sets the replacing objects.
     *  @param runParams
     *            the run params
     * @param spellAbility
     */
    public void setReplacingObjects(final Map<AbilityKey, Object> runParams, final SpellAbility spellAbility) {
        // Should be overridden by replacers that need it.
    }

    /**
     * @return the layer
     */
    public ReplacementLayer getLayer() {
        return layer;
    }

    /**
     * @param layer0 the layer to set
     */
    public void setLayer(ReplacementLayer layer0) {
        this.layer = layer0;
    }

    public String getDescription() {
        if (hasParam("Description") && !this.isSuppressed()) {
            String desc = AbilityUtils.applyDescriptionTextChangeEffects(getParam("Description"), this);
            ITranslatable nameSource = getHostName(this);
            desc = CardTranslation.translateMultipleDescriptionText(desc, nameSource);
            String translatedName = nameSource.getTranslatedName();
            desc = TextUtil.fastReplace(desc, "CARDNAME", translatedName);
            desc = TextUtil.fastReplace(desc, "NICKNAME", Lang.getInstance().getNickName(translatedName));
            if (desc.contains("EFFECTSOURCE")) {
                desc = TextUtil.fastReplace(desc, "EFFECTSOURCE", getHostCard().getEffectSource().toString());
            }
            // Add remaining shield amount
            if (mode == ReplacementType.DamageDone) {
                SpellAbility repSA = getOverridingAbility();
                if (repSA != null && repSA.getApi() == ApiType.ReplaceDamage && repSA.hasParam("Amount")) {
                    String varValue = repSA.getParam("Amount");
                    if (!StringUtils.isNumeric(varValue)) {
                        varValue = repSA.getSVar(varValue);
                        if (varValue.startsWith("Number$")) {
                            desc += " \nShields remain: " + varValue.substring(7);
                        }
                    }
                }
                if (repSA != null && repSA.getApi() == ApiType.ReplaceSplitDamage) {
                    String varValue = repSA.getParamOrDefault("VarName", "1");
                    if (varValue.equals("1")) {
                        desc += " \nShields remain: 1";
                    } else if (!StringUtils.isNumeric(varValue)) {
                        varValue = repSA.getSVar(varValue);
                        if (varValue.startsWith("Number$")) {
                            desc += " \nShields remain: " + varValue.substring(7);
                        }
                    }
                }
            }
            return desc;
        }
        return "";
    }

    /**
     * To string.
     *
     * @return a String
     */
    @Override
    public String toString() {
        return getHostCard().toString() + " - " + getDescription();
    }

    /** {@inheritDoc} */
    @Override
    public final Object clone() {
        try {
            return super.clone();
        } catch (final Exception ex) {
            throw new RuntimeException("ReplacementEffect : clone() error, " + ex);
        }
    }

    /** {@inheritDoc} */
    @Override
    public final boolean equals(final Object o) {
        if (!(o instanceof ReplacementEffect)) {
            return false;
        }

        return this.getId() == ((ReplacementEffect) o).getId();
    }

    /** {@inheritDoc} */
    @Override
    public int hashCode() {
        return Objects.hash(ReplacementEffect.class, getId());
    }

    public ReplacementType getMode() {
        return mode;
    }

    void setMode(ReplacementType mode) {
        this.mode = mode;
    }

    public SpellAbility ensureAbility() {
        SpellAbility sa = getOverridingAbility();
        if (sa == null && hasParam("ReplaceWith")) {
            sa = AbilityFactory.getAbility(getHostCard(), getParam("ReplaceWith"));
            setOverridingAbility(sa);
        }
        return sa;
    }

    protected boolean canReplaceETB(Map<AbilityKey, Object> runParams) {
        // if Card does affect something other than itself
        if (!hasParam("ValidCard") || !getParam("ValidCard").startsWith("Card.Self")) {
            // and it self is entering, skip
            if (getHostCard().equals(runParams.get(AbilityKey.Affected))) {
                return false;
            }
            // and it wasn't already on the field, skip
            if (getActiveZone() != null && getActiveZone().contains(ZoneType.Battlefield) && runParams.containsKey(AbilityKey.LastStateBattlefield)) {
                CardCollectionView lastBattlefield = (CardCollectionView) runParams.get(AbilityKey.LastStateBattlefield);
                if (lastBattlefield != null && !lastBattlefield.contains(getHostCard())) {
                    return false;
                }
            }
        }
        return true;
    }

    public boolean modeCheck(ReplacementType event, Map<AbilityKey, Object> runParams) {
        return event.equals(getMode());
    }
}
