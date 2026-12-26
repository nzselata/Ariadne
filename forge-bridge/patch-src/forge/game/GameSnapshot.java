package forge.game;

import com.google.common.collect.HashMultiset;
import com.google.common.collect.Lists;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.card.CardCopyService;
import forge.game.combat.Combat;
import forge.game.event.GameEventSnapshotRestored;
import forge.game.mana.Mana;
import forge.game.phase.PhaseHandler;
import forge.game.player.Player;
import forge.game.player.RegisteredPlayer;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.trigger.TriggerType;
import forge.game.zone.PlayerZoneBattlefield;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class GameSnapshot {
    private final Game origGame;
    private Game newGame = null;
    /** the last copy's source-to-copy card map (each card the copier copied), for the seeding. */
    private Map<Card, Card> azCopyOfLast;
    private boolean restore = false;

    private final SnapshotEntityMap gameObjectMap = new SnapshotEntityMap();

    public GameSnapshot(Game origGame) {
        this.origGame = origGame;
    }

    public Game getCopiedGame() {
        return origGame;
    }

    public Game makeCopy() {
        return makeCopy(null, true);
    }
    public Game makeCopy(List<RegisteredPlayer> replacementPlayers, boolean includeStack) {
        final int azWs = forge.azbridge.WalkCensus.enter(forge.azbridge.WalkCensus.COPY);   // -Daz.walkcensus: the scope its visits are charged to
        try {
            return makeCopyAzW(replacementPlayers, includeStack);
        } finally {
            forge.azbridge.WalkCensus.exit(azWs);
        }
    }

    private Game makeCopyAzW(List<RegisteredPlayer> replacementPlayers, boolean includeStack) {
        List<RegisteredPlayer> newPlayers;
        if (replacementPlayers != null) {
            newPlayers = replacementPlayers;
        } else {
            // Create new RegisteredPlayers based off original Match RPs
            newPlayers = Lists.newArrayList(origGame.getMatch().getPlayers());
        }
        GameRules currentRules = origGame.getRules();
        Match newMatch = new Match(currentRules, newPlayers, origGame.getView().getTitle());
        newGame = new Game(newPlayers, currentRules, newMatch);
        restore = false;
        // record every trait object copied for this game, so each copied card can carry its cached lists
        final java.util.IdentityHashMap<Object, Object> azTraits = forge.azbridge.CopyTraits.open();
        newGame.azBfQuiet = true;   // the copy's cards are placed, not moved
        try {
            forge.azbridge.CopyTraits.beginKeep();
            try {
                assignGameState(origGame, newGame, includeStack);
            } finally {
                forge.azbridge.CopyTraits.endKeep();
            }
        } finally {
            newGame.azBfQuiet = false;
            forge.azbridge.CopyTraits.close(azTraits);
        }
        //System.out.println("Storing game state with timestamp of :" + origGame.getTimestamp());
        forge.azbridge.MutationEpoch.trackCopy(newGame);
        forge.azbridge.StaticDeps.inherit(origGame, newGame);
        // -Daz.incstatics: the copy's first sweep applies statics to the cards the live game's record names
        final Map<Card, Card> azMap = azCopyOfLast;
        azCopyOfLast = null;
        // the effects the maintained statics own are carried onto the copy's cards (each static's own
        // cells), so the copy's first drain re-applies none of them
        newGame.azMStaticsCarriedFrom = origGame;
        newGame.azMStaticsCarried = forge.azbridge.MStatics.carry(origGame, newGame, c -> {
            final Card n = azMap == null ? null : azMap.get(c);
            return n != null ? n : (forge.game.card.Card) find(c);
        }, false, true);   // each card copied its static columns itself
        azXlateCreate = false;   // a library slot built later only finds copies; it makes none
        newGame.getAction().azIncSeedFrom(origGame.getAction(), c -> {
            // the copier's own source-to-copy map; a card it did not copy one by one (an unbuilt library's) is searched
            final Card n = azMap == null ? null : azMap.get(c);
            return n != null ? n : (forge.game.card.Card) find(c);
        });
        // AZ BRIDGE PATCH: the turn's spell and activation history lives on the stack, not the players
        newGame.getStack().azCopyTurnHistory(origGame.getStack(), this::find);
        forge.azbridge.CopyAudit.compare(origGame, newGame, azMap);   // -Daz.copyaudit: is the copy its original?
        return newGame;
    }

    public void restoreGameState(Game currentGame) {
        System.out.println("Restoring game state with timestamp of :" + newGame.getTimestamp());
        restore = true;

        currentGame.fireEvent(new GameEventSnapshotRestored(true));
        assignGameState(newGame, currentGame, true);
        currentGame.fireEvent(new GameEventSnapshotRestored(false));
    }

    public void assignGameState(Game fromGame, Game toGame, boolean includeStack) {
        for (int i = 0; i < fromGame.getPlayers().size(); i++) {
            Player origPlayer = fromGame.getPlayers().get(i);
            Player newPlayer = findBy(toGame, origPlayer);
            assignPlayerState(origPlayer, newPlayer);
        }

        PhaseHandler origPhaseHandler = fromGame.getPhaseHandler();
        Player newPlayerTurn = findBy(toGame, origPhaseHandler.getPlayerTurn());
        toGame.getPhaseHandler().devModeSet(origPhaseHandler.getPhase(), newPlayerTurn, origPhaseHandler.getTurn());
        toGame.getTriggerHandler().suppressMode(TriggerType.ChangesZone);
        for (Player p : toGame.getPlayers()) {
            ((PlayerZoneBattlefield) p.getZone(ZoneType.Battlefield)).setTriggers(false);
        }

        if (!restore) {
            forge.azbridge.HiddenZoneGate.inherit(fromGame, toGame);
        }
        toGame.azHoldViews();
        toGame.azAssembling = true;   // the sweep's candidate sets: the copy takes its source's sets below
        try {
            copyGameState(fromGame, toGame);
        } finally {
            toGame.azAssembling = false;
            toGame.azReleaseViews();
        }

        for (Player p : fromGame.getPlayers()) {
            Player toPlayer = findBy(toGame, p);
            p.copyCommandersToSnapshot(toPlayer, c -> findBy(toGame, c));
            if (!restore) {
                // Only wire these while storing: an effect card created after the
                // snapshot was taken has no counterpart to map on the way back, and
                // blanking the field there would make the lazy getter build a duplicate.
                p.copyEffectCardsToSnapshot(toPlayer, c -> findBy(toGame, c));
            }
            ((PlayerZoneBattlefield) toPlayer.getZone(ZoneType.Battlefield)).setTriggers(true);
        }
        toGame.getTriggerHandler().clearSuppression(TriggerType.ChangesZone);

        // ---- AZ BRIDGE PATCH ----
        // An unbuilt library's cards get these fixups from its builder, when they exist.
        if (restore) {   // a copy does these card by card as each is copied
            for (Card c : toGame.azCardsInGameBuilt()) {
                azFixupCopiedCard(fromGame, toGame, c);
            }
        }
        // ---- END AZ BRIDGE PATCH ----

        // Undo effects first before calculating them below, to avoid them applying twice.
//        for (StaticEffect effect : fromGame.getStaticEffects().getEffects()) {
//            effect.removeMapped(gameObjectMap);
//        }

        if (origPhaseHandler.getCombat() != null) {
            Combat combat = new Combat(origPhaseHandler.getCombat(), gameObjectMap);
            toGame.getPhaseHandler().setCombat(combat);
            //System.out.println(origPhaseHandler.getCombat().toString());
        }

        // I think re-assigning this is killing something?
        //toGame.getAction().checkStateEffects(true); //ensure state based effects and triggers are updated
//        toGame.getTriggerHandler().resetActiveTriggers();

        if (includeStack) {
            copyStack(fromGame, toGame);
        }

        if (restore) {
            for (Player p : toGame.getPlayers()) {
                p.updateAllZonesForView();
            }

            Combat combat = toGame.getPhaseHandler().getCombat();
            if (combat != null) {
                //System.out.println(combat.toString());
                toGame.updateCombatForView();
            }
            //System.out.println("RESTORED");
        }

        // TODO update thisTurnCast
    }

    public void assignPlayerState(Player origPlayer, Player newPlayer) {
        if (restore) {
            // Player controller of the original player isn't associated with the GUI at this point?
            origPlayer.dangerouslySetController(newPlayer.getController());
        }
        newPlayer.setLife(origPlayer.getLife(), null);
        newPlayer.setLifeLostLastTurn(origPlayer.getLifeLostLastTurn());
        newPlayer.setLifeLostThisTurn(origPlayer.getLifeLostThisTurn());
        newPlayer.setLifeGainedThisTurn(origPlayer.getLifeGainedThisTurn());
        newPlayer.setLifeStartedThisTurnWith(origPlayer.getLifeStartedThisTurnWith());
        newPlayer.setDamageReceivedThisTurn(origPlayer.getDamageReceivedThisTurn());
        newPlayer.setLandsPlayedThisTurn(origPlayer.getLandsPlayedThisTurn());
        forge.ai.simulation.GameCopier.azSetNumDrawnThisTurn(newPlayer, origPlayer.getNumDrawnThisTurn());   // AZ BRIDGE PATCH
        newPlayer.setCounters(HashMultiset.create(origPlayer.getCounters()));
        newPlayer.setBlessing(origPlayer.hasBlessing(), null);
        newPlayer.setLibrarySearched(origPlayer.getLibrarySearched());
        newPlayer.setSpellsCastLastTurn(origPlayer.getSpellsCastLastTurn());
        newPlayer.setCommitedCrimeThisTurn(origPlayer.getCommittedCrimeThisTurn());
        newPlayer.setExpentThisTurn(origPlayer.getExpentThisTurn());
        for (int j = 0; j < origPlayer.getSpellsCastThisTurn(); j++) {
            newPlayer.addSpellCastThisTurn();
        }
        newPlayer.setMaxHandSize(origPlayer.getMaxHandSize());
        newPlayer.setUnlimitedHandSize(origPlayer.isUnlimitedHandSize());
        newPlayer.setCrankCounter(origPlayer.getCrankCounter());
        // TODO creatureAttackedThisTurn

        // Copy mana pool
        copyManaPool(origPlayer, newPlayer);
    }

    private void copyManaPool(Player fromPlayer, Player toPlayer) {
        Game toGame = toPlayer.getGame();
        toPlayer.getManaPool().resetPool();
        for (Mana m : fromPlayer.getManaPool()) {
            toPlayer.getManaPool().addManaNoEvent(copyMana(m, toGame, toPlayer));
        }
        toPlayer.updateManaForView();
    }

    private Mana copyMana(Mana m, Game toGame, Player toPlayer) {
        Card fromCard = m.getSourceCard();
        Card toCard = findBy(toGame, fromCard);
        // Are we copying over mana abilities properly?
        if (toCard == null) {
            return m;
        }
        Mana newMana = new Mana(m.getColor(), toCard, m.getManaAbility(), toPlayer);
        newMana.getManaAbility().setSourceCard(toCard);
        return newMana;
    }

    private void copyStack(Game fromGame, Game toGame) {
        // Try to match the StackInstance ID. If we don't find it, generate a new stack instance that matches
        // If we do find it, we may need to alter the existing stack instance
        // If we find it and we're restoring, we dont need to do anything

        Map<Integer, SpellAbilityStackInstance> stackIds = new HashMap<>();
        for (SpellAbilityStackInstance toEntry : toGame.getStack()) {
            stackIds.put(toEntry.getId(), toEntry);
        }

        // AZ BRIDGE PATCH: a target that is itself a stack item (a counterspell's spell, a redirect's) is set after every
        // item is placed: items are placed top first, so the item it names is not on the copy yet when its targeter is.
        final List<Object[]> spellTargets = new ArrayList<>();
        for (SpellAbilityStackInstance origEntry : fromGame.getStack()) {
            int id = origEntry.getId();
            SpellAbilityStackInstance instance = stackIds.getOrDefault(id, null);

            if (instance != null) {
                if (!restore) {
                    System.out.println("Might need to alter " + origEntry.getSpellAbility() + " on stack");
                }

                continue;
            }

            System.out.println("Adding " + origEntry.getSpellAbility() + " to stack");

            SpellAbility origSa = origEntry.getSpellAbility();
            Card origHostCard = origSa.getHostCard();
            Card newCard = findBy(toGame, origHostCard);

            if (newCard == null) {
                // IF this card isn't in future world, it's likely a copy
                newCard = createCardCopy(toGame, findBy(toGame, origHostCard.getOwner()), origHostCard);
            }

            // FInd newEntry from origEntrys

            SpellAbility newSa = null;
            if (origSa.isSpell()) {
                newSa = findSAInCard(origSa, newCard);
            }

            // Is the SA on the stack?
            if (newSa != null) {
                newSa.setActivatingPlayer(findBy(toGame, origSa.getActivatingPlayer()));
                // *** EVERY LEVEL'S TARGETS, AND ONLY THE COPY'S. *** The copied card's ability can already hold
                // targets (the source card's own, objects of the ORIGINAL game): added to rather than replaced, the
                // copy's spell targeted the live player too, and resolving it on the copy made the LIVE player discard.
                // Sub-abilities target on their own (a second target of a charm or a split effect): mapped the same way.
                for (SpellAbility o = origSa, n = newSa; o != null && n != null; o = o.getSubAbility(), n = n.getSubAbility()) {
                    n.resetTargets();
                    if (!o.usesTargeting()) {
                        continue;
                    }
                    for (GameObject t : o.getTargets()) {
                        final GameObject m;
                        if (t instanceof Card) {
                            m = findBy(toGame, (Card) t);
                        } else if (t instanceof Player) {
                            m = findBy(toGame, (Player) t);
                        } else if (t instanceof SpellAbility) {
                            spellTargets.add(new Object[]{n, t, origSa});
                            continue;
                        } else {
                            System.out.println("Failed to restore target " + t + " for " + origSa);
                            continue;
                        }
                        n.getTargets().add(m);
                        // damage divided as its caster chose: each target's amount too, or the copy resolves it with none
                        if (o.isDividedAsYouChoose() && o.getDividedValue(t) != null) {
                            n.addDividedAllocation(m, o.getDividedValue(t));
                        }
                    }
                }
                if (origSa.getXManaCostPaid() != null) {
                    newSa.setXManaCostPaid(origSa.getXManaCostPaid());   // the X paid, which its amounts read
                }
                if (!restore) {
                    toGame.getStack().azPlace(newSa, id);   // a copy's item: in its place, top to bottom; not cast
                } else {
                    toGame.getStack().add(newSa, id);
                }
            }
        }
        // AZ BRIDGE PATCH: each spell target is the copy's item of the same stack instance id. Dropped, a copy's
        // counterspell countered nothing and a redirect re-aimed nothing, and every search valued that board.
        for (Object[] st : spellTargets) {
            final SpellAbility n = (SpellAbility) st[0];
            final SpellAbility t = (SpellAbility) st[1];
            final SpellAbilityStackInstance from = fromGame.getStack().getInstanceMatchingSpellAbilityID(t);
            if (from == null) {
                // gone from the live stack too (Rewind's spell, countered by its first link while its untap asks):
                // nothing stands for it, live or on the copy
                continue;
            }
            SpellAbility m = null;
            {
                for (SpellAbilityStackInstance to : toGame.getStack()) {
                    if (to.getId() == from.getId()) {
                        m = to.getSpellAbility();
                        break;
                    }
                }
            }
            if (m == null) {
                System.out.println("Failed to restore target " + t + " for " + st[2]);
                continue;
            }
            n.getTargets().add(m);
        }
    }

    public void copyGameState(Game fromGame, Game toGame) {
        toGame.setAge(fromGame.getAge());
        toGame.dangerouslySetTimestamp(fromGame.getTimestamp());
        if (!restore) {
            // Card copies keep their original ids, so the fresh-id counters have to
            // move with them or ids handed out later would collide.
            toGame.dangerouslySyncCardIdCounters(fromGame);
        }

        // TODO countersAddedThisTurn

        if (fromGame.getStartingPlayer() != null) {
            toGame.setStartingPlayer(findBy(toGame, fromGame.getStartingPlayer()));
        }
        if (fromGame.getMonarch() != null) {
            toGame.setMonarch(findBy(toGame, fromGame.getMonarch()));
        }
        if (fromGame.getMonarchBeginTurn() != null) {
            toGame.setMonarchBeginTurn(findBy(toGame, fromGame.getMonarchBeginTurn()));
        }
        if (fromGame.getHasInitiative() != null) {
            toGame.setHasInitiative(findBy(toGame, fromGame.getHasInitiative()));
        }
        if (fromGame.getDayTime() != null) {
            toGame.setDayTime(fromGame.getDayTime());
        }

        List<UnorderedEntities> unorderedEntities = Lists.newArrayList();
        final long azTs0 = toGame.getTimestamp();
        // ---- AZ BRIDGE PATCH ----
        // Storing a copy: each library's source cards, in zone order, are kept for the zone's builder instead of built.
        final Map<Player, List<Card>> azLazyLib = !restore ? new java.util.LinkedHashMap<>() : null;
        // ---- END AZ BRIDGE PATCH ----

        // each source card's copy, for the copy's zones to inherit the source's carriers
        final Map<Card, Card> azCopyOf = !restore ? new java.util.IdentityHashMap<>() : null;
        if (!restore) {
            azXlate = azCopyOf;   // references are translated through it as each card is copied
            azXlateTo = toGame;
            azXlateLazyLib = azLazyLib != null;   // every library card is copied later, into its slot
            azXlateCreate = true;
        }
        // ---- AZ BRIDGE PATCH: a copy of a copy defers a still-unbuilt library from its slots ----
        // Only a copy's library can be unbuilt (a live game's never is), so this changes nothing for one copy of a live
        // game. For a copy of a copy, reading the source's cards built every slot of its library only to defer them
        // again here; the slots themselves (an unbuilt slot's source card, or the card already built there) are what
        // the builder copies from, in zone order, and library cards never enter the loop below either way.
        final java.util.Set<Player> azPendingLib = new java.util.HashSet<>();
        if (azLazyLib != null) {
            for (Player p : fromGame.getPlayers()) {
                final forge.game.zone.Zone lib = p.getZone(ZoneType.Library);
                if (lib.azPending()) {
                    azLazyLib.put(p, lib.azIdsAndNames());
                    azPendingLib.add(p);
                } else {
                    // deferred from the original's own list (Zone.azDeferShared), never copied or read here
                    azLazyLib.put(p, null);
                    azPendingLib.add(p);
                }
            }
        }
        // ---- END AZ BRIDGE PATCH ----
        // each ordered zone's positions read in one pass over it, the first time a card of it is placed (not indexOf per
        // card, quadratic in the zone)
        final Map<forge.game.zone.Zone, java.util.IdentityHashMap<Card, Integer>> azPos = new java.util.IdentityHashMap<>();
        for(Card fromCard : getCardsToCopy(fromGame, !azPendingLib.isEmpty(), azLazyLib != null)) {
            final long azT = System.nanoTime();
            final long azB = forge.azbridge.CopyStats.allocated();
            if (azLazyLib != null && fromCard.getZone() != null && fromCard.getZone().is(ZoneType.Library)) {
                if (!azPendingLib.contains(fromCard.getZone().getPlayer())) {
                    azLazyLib.computeIfAbsent(fromCard.getZone().getPlayer(), k -> new java.util.ArrayList<>()).add(fromCard);
                }
                continue;
            }
            Card newCard = azXlate != null ? azXlate.get(fromCard) : null;   // created by a reference to it
            if (newCard == null) {
                newCard = findCardById(toGame, fromCard.getId());
            }
            Player toPlayer = findBy(toGame, fromCard.getController());
            ZoneType fromType = fromCard.getZone().getZoneType();
            int zonePosition = 0;
            if (ZoneType.ORDERED_ZONES.contains(fromType)) {
                // If the card is in an ordered zone, we need to find its position in the zone
                // and set it in the new game.
                final Integer at = azPos.computeIfAbsent(fromCard.getZone(), z -> {
                    final java.util.IdentityHashMap<Card, Integer> m = new java.util.IdentityHashMap<>();
                    int i = 0;
                    for (final Card c : z.getCards()) {
                        m.putIfAbsent(c, i++);   // indexOf's answer: the first place the object stands
                    }
                    return m;
                }).get(fromCard);
                zonePosition = at == null ? -1 : at;
            }

            if (newCard == null) {
                // Storing a game uses this path...
                newCard = createCardCopy(toGame, toPlayer, fromCard);
            } else {
                ZoneType type = newCard.getZone().getZoneType();
                if (type != fromType) {
                    if (type.equals(ZoneType.Stack)) {
                        toGame.getStackZone().remove(newCard);
                    } else {
                        toPlayer.getZone(type).remove(newCard);
                    }
                }
            }

            if (azCopyOf != null) {
                azCopyOf.put(fromCard, newCard);
            }
            if (newCard.azHasTurnActivations()) {
                toGame.azNoteActivated(newCard);   // cleanup's activation set: the copy carries the source's per-turn activations
            }
            if (zonePosition == 0) {
                setCardInCopiedGame(toGame, toPlayer, fromCard, newCard, fromType, zonePosition);
            } else {
                // stash this info
                unorderedEntities.add(new UnorderedEntities(toPlayer, fromCard, newCard, fromType, zonePosition));
            }
            forge.azbridge.CopyStats.zone(fromType, 1, System.nanoTime() - azT);
            forge.azbridge.CopyStats.zoneBytes(fromType, forge.azbridge.CopyStats.allocated() - azB);
        }

        final long azT = System.nanoTime();
        Collections.sort(unorderedEntities);
        for(UnorderedEntities ue : unorderedEntities) {
            setCardInCopiedGame(toGame, ue.toPlayer, ue.fromCard, ue.newCard, ue.fromType, ue.zonePosition);
        }
        forge.azbridge.CopyStats.placed(unorderedEntities.size(), System.nanoTime() - azT);
        forge.azbridge.CopyStats.timestamps(toGame.getTimestamp() - azTs0);
        if (azLazyLib != null) {
            // What the eager copy would have stamped: Zone.add takes the copy's turn when the card is added.
            final int azTurn = toGame.getPhaseHandler().getTurn();
            final long azEpoch = forge.azbridge.MutationEpoch.isTracked(fromGame)
                    ? forge.azbridge.MutationEpoch.current(fromGame) : Long.MIN_VALUE;
            for (Map.Entry<Player, List<Card>> e : azLazyLib.entrySet()) {
                final Player toPlayer = findBy(toGame, e.getKey());
                final java.util.function.Consumer<List<Card>> azBuilder = src -> {
                    if (azEpoch != Long.MIN_VALUE && forge.azbridge.MutationEpoch.current(fromGame) != azEpoch) {
                        forge.azbridge.LazyLibrary.stale();
                    }
                    for (Card fromCard : src) {
                        // a slot built later records its own copies (none is open then)
                        final java.util.IdentityHashMap<Object, Object> azOwn = forge.azbridge.CopyTraits.open();
                        forge.azbridge.CopyTraits.beginKeep();   // a slot built later is still the copy's assembly
                        try {
                            final Card newCard = createCardCopy(toGame, toPlayer, fromCard);
                            setCardInCopiedGame(toGame, toPlayer, fromCard, newCard, ZoneType.Library, 0);
                            newCard.setTurnInZone(azTurn);
                        } finally {
                            forge.azbridge.CopyTraits.endKeep();
                            forge.azbridge.CopyTraits.close(azOwn);
                        }
                    }
                };
                if (e.getValue() == null) {
                    toPlayer.getZone(ZoneType.Library).azDeferShared(e.getKey().getZone(ZoneType.Library), azBuilder);
                } else {
                    toPlayer.getZone(ZoneType.Library).azDefer(e.getValue(), azBuilder);
                    forge.azbridge.LazyLibrary.deferred(e.getValue().size());
                }
            }
        }

        // AZ BRIDGE PATCH: the copy's zones take the source zones' carriers (ZoneCarriers.inherit)
        azCopyOfLast = azCopyOf;   // the maintained tables' seeding maps each card through it, not a search by id
        if (azCopyOf != null) {
            for (final Player fromPlayer : fromGame.getPlayers()) {
                final Player toPlayer = findBy(toGame, fromPlayer);
                for (final ZoneType zt : ZoneType.values()) {
                    final forge.game.zone.Zone fz = fromPlayer.getZone(zt);
                    final forge.game.zone.Zone tz = toPlayer == null ? null : toPlayer.getZone(zt);
                    if (fz != null && tz != null) {
                        forge.azbridge.ZoneCarriers.inherit(fz, tz, azCopyOf, tz.azPending());
                    }
                }
            }
            forge.azbridge.ZoneCarriers.inherit(fromGame.getStackZone(), toGame.getStackZone(), azCopyOf, false);
            // the sweep's candidate sets, each card mapped to its copy
            for (final Card c : fromGame.azCtlDirty) {
                final Card n = azCopyOf.get(c);
                if (n != null) {
                    toGame.azCtlDirty.add(n);
                }
            }
            for (final Card c : fromGame.azPairedSet) {
                final Card n = azCopyOf.get(c);
                if (n != null) {
                    toGame.azPairedSet.add(n);
                }
            }
            // the copy's next SBA check looks at what the source's would have -- its changed cards, mapped to
            // their copies -- instead of a full check of every card; a changed card the copy did not map keeps it full
            boolean azAll = fromGame.azSbaAll;
            toGame.azSbaCards.clear();
            if (!azAll) {
                for (final Card c : fromGame.azSbaCards) {
                    final Card n = azCopyOf.get(c);
                    if (n == null) {
                        azAll = true;
                        break;
                    }
                    toGame.azSbaCards.add(n);
                }
            }
            toGame.azSbaAll = azAll;
            toGame.azSbaAllWhy = azAll ? "copy of a game with it set (" + fromGame.azSbaAllWhy + ")" : null;
        }

        // This loop happens later to make sure all cards are in the correct zone first
        // (a copy's cards had their references translated as each was copied)
        for (Card newCard : !restore ? CardCollection.EMPTY : toGame.getCardsIn(ZoneType.Battlefield)) {
            Card fromCard = fromGame.findById(newCard.getId());

            if (fromCard.isAttachedToEntity()) {
                Card fromAttachedTo = fromCard.getAttachedTo();
                Card newAttachedTo = fromAttachedTo == null ? null : toGame.findById(fromAttachedTo.getId());
                if (newAttachedTo != null) {
                    newCard.setEntityAttachedTo(newAttachedTo);
                    newAttachedTo.addAttachedCard(newCard);
                } else if (fromCard.getEntityAttachedTo() instanceof Player fromEnchanted) {
                    // AZ BRIDGE PATCH: an aura on a player (a Curse) stays on that player; getAttachedTo names cards only,
                    // so a copy used to drop it, and every effect reading "enchanted player" went missing in the copy
                    final Player newEnchanted = findBy(toGame, fromEnchanted);
                    if (newEnchanted != null) {
                        newCard.setEntityAttachedTo(newEnchanted);
                        newEnchanted.addAttachedCard(newCard);
                    }
                }
            }
            if (fromCard.getCloneOrigin() != null) {
                newCard.setCloneOrigin(toGame.findById(fromCard.getCloneOrigin().getId()));
            }
            if (fromCard.getHaunting() != null) {
                newCard.setHaunting(toGame.findById(fromCard.getHaunting().getId()));
            }
            if (fromCard.getEffectSource() != null) {
                newCard.setEffectSource(toGame.findById(fromCard.getEffectSource().getId()));
            }
            if (fromCard.isPaired()) {
                newCard.setPairedWith(toGame.findById(fromCard.getPairedWith().getId()));
            }
            if (fromCard.getCopiedPermanent() != null) {
                newCard.setCopiedPermanent(toGame.findById(fromCard.getCopiedPermanent().getId()));
            }
            if (fromCard.hasMergedCard()) {
                // Without this the copied Merged zone cards would sit orphaned, and a
                // commander mutated under this permanent would look like it left the game.
                CardCollection mergedCards = new CardCollection();
                for (Card fromMerged : fromCard.getMergedCards()) {
                    Card newMerged = findCardById(toGame, fromMerged.getId());
                    if (newMerged == null) {
                        continue;
                    }
                    if (newMerged != newCard) {
                        newMerged.setMergedToCard(newCard);
                    }
                    mergedCards.add(newMerged);
                }
                if (!mergedCards.isEmpty()) {
                    newCard.setMergedCards(mergedCards);
                }
            }
            // TODO: Verify that the above relationships are preserved bi-directionally or not.
        }
    }

    /** The post-copy fixups of one copied card (its remembered objects, its abilities' activating player). */
    private void azFixupCopiedCard(Game fromGame, Game toGame, Card c) {
        Card origCard = fromGame.findById(c.getId());

        if (origCard == null) {
            // This card doesn't exist in original state
            // What does that mean?
            System.out.println("Missing card " + c);
            return;
        }

        // Why is this here? This whole area seems wrong
        if (origCard.hasRemembered()) {
            for (Object o : origCard.getRemembered()) {
                if (o instanceof GameObject) {
                    // Sometimes, a spell can "remember" a token card that's not in any zone
                    // (and thus wouldn't have been copied) - for example Swords to Plowshares
                    // remembering its target for LKI. Skip these to not crash in find().
                    if (o instanceof Card && ((Card)o).getZone() == null) {
                        continue;
                    }
                    // Fix this with something else
                    c.addRemembered(find((GameObject) o));
                } else {
                    System.err.println(c + " Remembered: " + o + "/" + o.getClass());
                    c.addRemembered(o);
                }
            }
        }
        // AZ BRIDGE PATCH: a card's IMPRINTED cards travel with it, mapped into the copy as remembered objects are. The copy
        // builds a card from its stats and left the list empty, so on every lookahead copy Semblance Anvil reduced nothing
        // ("Card.sharesCardTypeWith Imprinted") and a cast the live game could pay came up short on the copy.
        if (origCard.hasImprintedCard() && !c.hasImprintedCard()) {
            for (Card ic : origCard.getImprintedCards()) {
                if (ic.getZone() == null) {
                    continue;                                   // not in any zone, so never copied
                }
                final GameObject m = find(ic);
                if (m instanceof Card mc) {
                    c.addImprintedCard(mc);
                }
            }
        }
        // I think this is still wrong, but might be needed for within cost payment?
        // ---- AZ BRIDGE PATCH: measure this loop before touching it --------------------------
        // c.getSpellAbilities() REBUILDS the whole collection every call (fresh FCollection,
        // CardState.updateSpellAbilities -> LandTraitChanges.applySpellAbility ->
        // AbilityFactory.getAbility -> new SpellAbility), per card, per copy. JFR: a large share
        // of game CPU under search -- all of it to patch a field that is usually null. Upstream's
        // own comment above says "I think this is still wrong, but might be needed".
        //
        // Whether it can simply be skipped is an empirical question, not a reasoning one:
        // -Daz.snapfixaudit counts how often the inner `if` ACTUALLY fires. The audit is
        // measurement only -- this patch changes no behaviour.
        //
        // Note the trap if it DOES fire: only some of what getSpellAbilities() returns is
        // persistent. The land/keyword-derived abilities are constructed fresh on every call, so
        // setActivatingPlayer on those is written to a throwaway object -- which is probably
        // what upstream's "still wrong" is about. Any fix has to distinguish the two.
        // The audit settles it, so this is not a guess: the inner condition DOES fire, across a
        // range of host cards (Goblin Motivator's tap ability, Plummet, ...). The loop is NOT
        // dead code and cannot be skipped.
        //
        // But every one of those hosts is an INTRINSIC ability, i.e. one that lives in
        // CardState's own `abilities` field. The rest of what getSpellAbilities() returns is
        // constructed fresh on each call, so setActivatingPlayer on those writes to an object
        // that is discarded the moment the collection goes out of scope -- which is very likely
        // what upstream's "I think this is still wrong" refers to.
        //
        // So: iterate the persistent abilities only. Same fixups, none of the rebuild. Keep
        // -Daz.snapfixaudit ON when validating: the fixup count must stay at its old value.
        final Iterable<SpellAbility> azFixupTargets = c.getCurrentState().getPersistentSpellAbilities();
        for (SpellAbility sa : azFixupTargets) {
            Player activatingPlayer = sa.getActivatingPlayer();
            if (forge.azbridge.SnapFix.AUDIT) {
                forge.azbridge.SnapFix.countScanned();
            }
            if (activatingPlayer != null && activatingPlayer.getGame() != toGame) {
                if (forge.azbridge.SnapFix.AUDIT) {
                    forge.azbridge.SnapFix.countFixed(sa);
                }
                sa.setActivatingPlayer(findBy(toGame, activatingPlayer));
            }
        }
        // ---- END AZ BRIDGE PATCH ----
    }

    private static CardCollectionView getCardsToCopy(Game game, boolean skipUnbuiltLibraries, boolean skipLibraries) {
        final CardCollection cards = new CardCollection();
        if (skipUnbuiltLibraries) {
            // getCardsInGame's walk and order, without building an unbuilt library (its slots are deferred whole)
            game.azForEachCardInGame(new forge.util.Visitor<Card>() {
                @Override
                public boolean visit(Card c) {
                    cards.add(c);
                    return true;
                }
            }, false, true, skipLibraries);
        } else {
            cards.addAll(game.getCardsInGame());
        }
        for (Player p : game.getPlayers()) {
            cards.addAll(p.getZone(ZoneType.Merged).getCards());
        }
        return cards;
    }

    private static Card findCardById(Game game, int id) {
        Card found = game.findById(id);
        if (found != null) {
            return found;
        }
        for (Player p : game.getPlayers()) {
            for (Card c : p.getZone(ZoneType.Merged).getCards()) {
                if (c.getId() == id) {
                    return c;
                }
            }
            for (Card c : ((PlayerZoneBattlefield) p.getZone(ZoneType.Battlefield)).getMeldedCards()) {
                if (c.getId() == id) {
                    return c;
                }
            }
        }
        return null;
    }

    private Card createCardCopy(Game newGame, Player newOwner, Card c) {
        Card newCard = new CardCopyService(c, newGame).copyCard(false, newOwner);
        newCard.dangerouslySetGame(newGame);
        return newCard;
    }

    private void setCardInCopiedGame(Game toGame, Player toPlayer, Card fromCard, Card newCard, ZoneType fromType, int zonePosition) {
        // Things should be sorted before getting here, so don't try to put it into its zone position
        //System.out.println("Setting card " + newCard + " at position " + zonePosition + " in " + toPlayer + "'s "+ fromType);
        if (fromType.equals(ZoneType.Stack)) {
            toGame.getStackZone().add(newCard);
            newCard.setZone(toGame.getStackZone());
        } else {
            toPlayer.getZone(fromType).add(newCard);
            newCard.setZone(toPlayer.getZone(fromType));
        }

        azCopyCardFields(fromCard, newCard);
    }

    /** The card's own fields, after it was placed (setCardInCopiedGame) or for an object no zone lists (azCardCopy). */
    private void azCopyCardFields(final Card fromCard, final Card newCard) {
        // AZ BRIDGE PATCH: the card's own fields (timestamps, tapped, face down, sickness, turn in zone, choices, monstrous
        // and renowned, clone states, then its state): one list (CopiedFields), which the copy audit checks row by row
        forge.azbridge.CopiedFields.copy(fromCard, newCard);
        if (!restore) {
            azCopyCardState(fromCard, newCard);
        }
    }

    /*
     * A copy is its original. copyCard builds each card from the original's states; the rest of its state (effect layers
     * not placed by a static, counters, damage) is copied with it here (Card.azCopyStateFrom), and a static's layers are
     * copied with the static (MStatics.carry). Nothing is restored or compared afterwards. Its traits keep their
     * originals' ids (CopyTraits.keepIds): a static's layer columns are keyed by its id.
     */
    /** Original card -> its copy, while a copy is assembled (and for its library slots built later). */
    private Map<Card, Card> azXlate;
    private Game azXlateTo;
    private boolean azXlateLazyLib, azXlateCreate;

    /**
     * The copy of {@code src}: the one already made, else made now (the main loop places it when it reaches it). A card in
     * no zone, or in a library slot the copy has not built, has no copy: counted, never a live object in the copy.
     */
    private Card azCardCopy(final Card src) {
        if (src == null || azXlate == null) {
            return null;
        }
        final Card n = azXlate.get(src);
        if (n != null) {
            return n;
        }
        if (!azXlateCreate) {
            forge.azbridge.CopyAudit.unresolved("a card with no copy, after the assembly");
            return null;
        }
        if (src.getZone() == null) {
            forge.azbridge.CopyAudit.unresolved("a card in no zone");
            return null;
        }
        if (src.getZone().is(ZoneType.Library) && azXlateLazyLib) {
            forge.azbridge.CopyAudit.unresolved("a card in an unbuilt library slot");
            return null;
        }
        final Card made = createCardCopy(azXlateTo, findBy(azXlateTo, src.getController()), src);
        azXlate.put(src, made);
        forge.azbridge.CopyAudit.early();
        if (Game.azZoneCardById(src.getZone(), src.getId()) != src) {
            // an object its zone does not list (a last-known-information snapshot something holds): copied as that, with
            // the whole of its state, its zone field naming the copy's zone, in no zone's list -- as the original is
            final forge.game.zone.Zone z = src.getZone().is(ZoneType.Stack) ? azXlateTo.getStackZone()
                    : findBy(azXlateTo, src.getZone().getPlayer()).getZone(src.getZone().getZoneType());
            made.setZone(z);
            azCopyCardFields(src, made);
            forge.azbridge.CopyAudit.detached();
        }
        return made;
    }

    /**
     * The card's whole state, then its references to other objects, each set from this card's side
     * (the attaching card, the exiled card, the remembering card), so a link is made once; then the cached answers it
     * shares with its original (kwpull, copypull: a faithful copy is its original).
     */
    private void azCopyCardState(final Card fromCard, final Card newCard) {
        final Game toGame = azXlateTo;
        newCard.azCopyStateFrom(fromCard, this::azCardCopy, p -> findBy(toGame, p));
        if (fromCard.isAttachedToEntity()) {
            if (fromCard.getEntityAttachedTo() instanceof Card to) {
                final Card t = azCardCopy(to);
                if (t != null) {
                    newCard.setEntityAttachedTo(t);
                    t.addAttachedCard(newCard);
                }
            } else if (fromCard.getEntityAttachedTo() instanceof Player to) {
                final Player t = findBy(toGame, to);
                newCard.setEntityAttachedTo(t);
                t.addAttachedCard(newCard);
            }
        }
        if (fromCard.getCloneOrigin() != null) {
            newCard.setCloneOrigin(azCardCopy(fromCard.getCloneOrigin()));
        }
        if (fromCard.getHaunting() != null) {
            newCard.setHaunting(azCardCopy(fromCard.getHaunting()));
        }
        if (fromCard.getEffectSource() != null) {
            newCard.setEffectSource(azCardCopy(fromCard.getEffectSource()));
        }
        if (fromCard.isPaired()) {
            newCard.setPairedWith(azCardCopy(fromCard.getPairedWith()));
        }
        if (fromCard.getCopiedPermanent() != null) {
            newCard.setCopiedPermanent(azCardCopy(fromCard.getCopiedPermanent()));
        }
        if (fromCard.hasMergedCard()) {
            final CardCollection merged = new CardCollection();
            for (final Card fm : fromCard.getMergedCards()) {
                final Card nm = fm == fromCard ? newCard : azCardCopy(fm);
                if (nm != null) {
                    if (nm != newCard) {
                        nm.setMergedToCard(newCard);
                    }
                    merged.add(nm);
                }
            }
            if (!merged.isEmpty()) {
                newCard.setMergedCards(merged);
            }
        }
        // exile links, from the exiled card's side: its exiler, the exiler's list of what it exiled, until-leaves
        final Card lw = fromCard.getExiledWith();
        if (lw != null) {
            final Card w = azCardCopy(lw);
            if (w != null) {
                newCard.setExiledWith(w);
                if (lw.hasExiledCard(fromCard)) {
                    w.addExiledCard(newCard);
                }
                if (lw.getUntilLeavesBattlefield().contains(fromCard)) {
                    w.addUntilLeavesBattlefield(newCard);
                }
            }
        }
        if (fromCard.getExiledBy() != null) {
            newCard.setExiledBy(findBy(toGame, fromCard.getExiledBy()));
        }
        // remembered and imprinted, as azFixupCopiedCard does, through the copier's map
        if (fromCard.hasRemembered()) {
            for (final Object o : fromCard.getRemembered()) {
                if (o instanceof Card rc) {
                    final Card m = azCardCopy(rc);
                    if (m != null) {
                        newCard.addRemembered(m);
                    }
                } else if (o instanceof Player rp) {
                    newCard.addRemembered(findBy(toGame, rp));
                } else if (o instanceof GameObject go) {
                    newCard.addRemembered(find(go));
                } else {
                    newCard.addRemembered(o);
                }
            }
        }
        if (fromCard.hasImprintedCard() && !newCard.hasImprintedCard()) {
            for (final Card ic : fromCard.getImprintedCards()) {
                final Card m = azCardCopy(ic);
                if (m != null) {
                    newCard.addImprintedCard(m);
                }
            }
        }
        for (final SpellAbility sa : newCard.getCurrentState().getPersistentSpellAbilities()) {
            final Player ap = sa.getActivatingPlayer();
            if (ap != null && ap.getGame() != toGame) {
                sa.setActivatingPlayer(findBy(toGame, ap));
            }
        }
        newCard.azPullForward(fromCard);   // the source's keyword and switched-P/T memo answers
        final java.util.IdentityHashMap<Object, Object> azTr = forge.azbridge.CopyTraits.current();
        if (azTr != null) {
            newCard.azPullLists(fromCard, azTr);
        }
    }

    private static SpellAbility findSAInCard(SpellAbility sa, Card c) {
        String saDesc = sa.getDescription();
        for (SpellAbility cardSa : c.getAllSpellAbilities()) {
            if (saDesc.equals(cardSa.getDescription())) {
                return cardSa;
            }
        }

        Map<String, String> origMap = sa.getOriginalMapParams();
        for (SpellAbility cardSa : c.getAllSpellAbilities()) {
            if (origMap.equals(cardSa.getOriginalMapParams())) {
                return cardSa;
            }
        }


        return null;
    }

    private record UnorderedEntities(
        Player toPlayer, Card fromCard, Card newCard, ZoneType fromType, int zonePosition
    ) implements Comparable<UnorderedEntities> {
        @Override
        public int compareTo(UnorderedEntities o) {
            return Integer.compare(this.zonePosition, o.zonePosition);
        }
    }

    public class SnapshotEntityMap implements IEntityMap {
        @Override
        public Game getGame() {
            if (restore) {
                return origGame;
            }
            return newGame;
        }

        @Override
        public GameObject map(GameObject o) {
            if (o instanceof Player) {
                return findBy(getGame(), (Player) o);
            } else if (o instanceof Card) {
                return findBy(getGame(), (Card) o);
            }
            return null;
        }

        @Override
        public Card map(final Card c) {
            return findBy(getGame(), c);
        }

        @Override
        public Player map(final Player p) {
            return findBy(getGame(), p);
        }
    }

    private Card findBy(Game toGame, Card fromCard) {
        return findCardById(toGame, fromCard.getId());
    }

    private Player findBy(Game toGame, Player fromPlayer) {
        return toGame.getPlayer(fromPlayer.getId());
    }

    public GameObject find(GameObject o) {
        // Is this finding the object in the new game?
        if (o instanceof Card) {
            return findBy(newGame, (Card) o);
        } else if (o instanceof Player) {
            return findBy(newGame, (Player) o);
        }

        return null;
    }
    public GameObject reverseFind(GameObject o) {
        // Is this finding the object in the orig game?
        if (o instanceof Card) {
            return findBy(origGame, (Card) o);
        } else if (o instanceof Player) {
            return findBy(origGame, (Player) o);
        }

        return null;
    }
}

