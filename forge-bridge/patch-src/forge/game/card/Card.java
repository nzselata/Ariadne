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
package forge.game.card;

import com.google.common.collect.*;
import forge.GameCommand;
import forge.ImageKeys;
import forge.StaticData;
import forge.card.*;
import forge.card.CardDb.CardArtPreference;
import forge.card.CardType.Supertype;
import forge.card.mana.ManaCost;
import forge.card.mana.ManaCostParser;
import forge.game.*;
import forge.game.ability.AbilityFactory;
import forge.game.ability.AbilityKey;
import forge.game.ability.AbilityUtils;
import forge.game.ability.ApiType;
import forge.game.ability.SpellAbilityEffect;
import forge.game.card.perpetual.PerpetualInterface;
import forge.game.combat.Combat;
import forge.game.combat.CombatLki;
import forge.game.cost.Cost;
import forge.game.event.*;
import forge.game.event.GameEventCardDamaged.DamageType;
import forge.game.keyword.*;
import forge.game.mana.ManaCostBeingPaid;
import forge.game.player.Player;
import forge.game.player.PlayerCollection;
import forge.game.replacement.*;
import forge.game.spellability.*;
import forge.game.staticability.*;
import forge.game.trigger.Trigger;
import forge.game.trigger.TriggerHandler;
import forge.game.trigger.TriggerType;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;
import forge.item.IPaperCard;
import forge.item.PaperCard;
import forge.trackable.TrackableProperty;
import forge.trackable.Tracker;
import forge.util.*;
import forge.util.collect.FCollection;
import forge.util.collect.FCollectionView;

import io.sentry.Breadcrumb;
import io.sentry.Sentry;

import org.apache.commons.lang3.StringUtils;
import org.apache.commons.lang3.mutable.MutableBoolean;
import org.apache.commons.lang3.tuple.Pair;
import org.apache.commons.lang3.tuple.Triple;
import org.tinylog.Logger;

import java.util.*;
import java.util.Map.Entry;
import java.util.function.Predicate;

import static java.lang.Math.max;

/**
 * <p>
 * Card class.
 * </p>
 *
 * Can now be used as keys in Tree data structures. The comparison is based
 * entirely on id.
 *
 * @author Forge
 * @version $Id$
 */
public class Card extends GameEntity implements Comparable<Card>, IHasSVars, ITranslatable {
    private Game game;
    private final IPaperCard paperCard;

    private final Map<CardStateName, CardState> states = Maps.newEnumMap(CardStateName.class);
    private CardState currentState;
    private CardStateName currentStateName = CardStateName.Original;
    private GamePieceType gamePieceType = GamePieceType.CARD;

    private Zone castFrom;
    private SpellAbility castSA;

    // Hidden keywords won't be displayed on the card
    // x=timestamp y=StaticAbility id
    private Table<Long, Long, List<String>> hiddenExtrinsicKeywords;

    // cards attached or otherwise linked to this card
    private CardCollection hauntedBy, devouredCards, exploitedCards, delvedCards, imprintedCards,
            exiledCards, encodedCards;
    private CardCollection gainControlTargets, chosenCards;
    private CardCollection mergedCards;
    private Map<Long, CardCollection> mustBlockCards = Maps.newHashMap();
    private List<Card> blockedThisTurn = Lists.newArrayList();
    private List<Card> blockedByThisTurn = Lists.newArrayList();

    private CardCollection untilLeavesBattlefield = new CardCollection();

    // if this card is attached or linked to something, what card is it currently attached to
    private Card encoding, cloneOrigin, haunting, effectSource, pairedWith, meldedWith;
    private Card mergedTo;

    private SpellAbility effectSourceAbility;
    private SpellAbility tokenSpawningAbility;

    private GameEntity entityAttachedTo;

    // changes by AF animate and continuous static effects

    // x=timestamp y=StaticAbility id
    private Table<Long, Long, ICardChangedType> changedCardTypesByText; // Layer 3
    private Table<Long, Long, ICardChangedType> changedCardTypesCharacterDefining; // Layer 4 CDA
    /**
     * AZ BRIDGE PATCH: the hash of the CDA table's keys, recomputed only after a write. The cache
     * keys read it on every call (every card is asked for its replacement effects per event); Forge rewrites the table
     * in place each static sweep, so it cannot be versioned without invalidating every trait-keyed cache each sweep.
     * Every write to the table is in this class (the field is private) and marks it dirty.
     */
    private boolean azCdaDirty = true;
    private long azCdaHash;

    private long azCdaKeys() {
        if (azCdaDirty) {
            azCdaHash = azTableKeys(changedCardTypesCharacterDefining);
            azCdaDirty = false;
        }
        return azCdaHash;
    }
    private Table<Long, Long, ICardChangedType> changedCardTypes; // Layer 4

    private Table<Long, Long, CardChangedName> changedCardNames; // Layer 3
    private Table<Long, Long, IKeywordsChange> changedCardKeywordsByText; // Layer 3 by Text Change
    protected KeywordsChange changedCardKeywordsByWord = new KeywordsChange(ImmutableList.<KeywordInterface>of(), ImmutableList.<KeywordInterface>of(), false); // Layer 3 by Word Change
    private Table<Long, Long, KeywordsChange> changedCardKeywords; // Layer 6

    // stores the keywords created by static abilities
    private Map<Triple<String, Long, Long>, KeywordInterface> storedKeywords;

    // x=timestamp y=StaticAbility id
    private Table<Long, Long, CardTraitChanges> changedCardTraitsByText; // Layer 3 by Text Change
    private Table<Long, Long, ICardTraitChanges> changedCardTraits; // Layer 6

    // stores the card traits created by static abilities
    private Table<StaticAbility, String, SpellAbility> storedSpellAbility;
    private Table<StaticAbility, String, Trigger> storedTrigger;
    private Table<StaticAbility, SpellAbility, SpellAbility> storedAbilityForTrigger;
    private Table<StaticAbility, String, ReplacementEffect> storedReplacementEffect;
    private Table<StaticAbility, String, StaticAbility> storedStaticAbility;

    private Table<StaticAbility, SpellAbility, SpellAbility> storedSpellAbililityByText;
    private Table<StaticAbility, String, SpellAbility> storedSpellAbililityGainedByText;
    private Table<StaticAbility, Trigger, Trigger> storedTriggerByText;
    private Table<StaticAbility, ReplacementEffect, ReplacementEffect> storedReplacementEffectByText;
    private Table<StaticAbility, StaticAbility, StaticAbility> storedStaticAbilityByText;

    private Map<Triple<String, Long, Long>, KeywordInterface> storedKeywordByText;

    // x=timestamp y=StaticAbility id
    private Table<Long, Long, CardColor> changedCardColorsByText; // Layer 3 by Text Change
    private Table<Long, Long, CardColor> changedCardColorsCharacterDefining; // Layer 5 CDA
    private Table<Long, Long, CardColor> changedCardColors; // Layer 5

    protected final Table<Long, Long, CardManaCost> changedCardManaCost = TreeBasedTable.create(); // Layer 3

    private NavigableMap<Long, CardCloneStates> clonedStates; // Layer 1

    private Table<Long, Long, Map<String, String>> changedSVars;

    private Map<StaticAbility, CardPlayOption> mayPlay = Maps.newHashMap();

    private Map<Long, PlayerCollection> mayLook;
    private final PlayerCollection mayLookFaceDownExile = new PlayerCollection();
    private final PlayerCollection mayLookTemp = new PlayerCollection();

    // don't use Enum Set Values or it causes a slow down
    private Multimap<Long, Keyword> cantHaveKeywords;

    private Map<CounterType, StaticAbility> counterTypeKeywordStatic;

    private final Map<Long, Integer> canBlockAdditional = Maps.newTreeMap();
    private final Set<Long> canBlockAny = Sets.newHashSet();

    // changes that say "replace each instance of one [color,type] by another - timestamp is the key of maps
    private final CardChangedWords changedTextColors = new CardChangedWords();
    private final CardChangedWords changedTextTypes = new CardChangedWords();

    private Set<Object> rememberedObjects;
    private List<String> draftActions;
    private Map<Player, String> flipResult;
    private List<Integer> storedRolls;

    private boolean isCommander = false;
    private boolean canMoveToCommandZone = false;

    private boolean startsGameInPlay = false;
    private boolean drawnThisTurn = false;
    private boolean foughtThisTurn = false;
    private boolean enlistedThisCombat = false;
    private boolean startedTheTurnUntapped = false;
    private boolean cameUnderControlSinceLastUpkeep = true; // for Echo
    private boolean tapped = false;
    private int tappedThisTurn;
    private boolean sickness = true; // summoning sickness
    private boolean collectible = false;
    private boolean tokenCard = false;
    private Card copiedPermanent;

    private boolean unearthed;
    private boolean ringbearer;
    private boolean monstrous;
    private boolean harnessed;
    private boolean renowned;
    private boolean solved;
    private boolean tributed;
    private Card preparedEffect;
    private StaticAbility suspectedStatic = null;

    private SpellAbility manifestedSA;
    private SpellAbility cloakedSA;

    private boolean foretold;
    private boolean foretoldCostByEffect;

    private boolean plotted;

    private Set<CardStateName> unlockedRooms = EnumSet.noneOf(CardStateName.class);
    private Map<CardStateName, SpellAbility> unlockAbilities = Maps.newEnumMap(CardStateName.class);

    private boolean specialized;

    private int timesCrewedThisTurn = 0;
    private CardCollection crewedByThisTurn;

    private boolean saddled = false;
    private int timesSaddledThisTurn = 0;
    private CardCollection saddledByThisTurn;

    private boolean visitedThisTurn = false;

    private int classLevel = 1;

    private boolean discarded, surveilled, milled;

    private boolean flipped = false;
    private boolean facedown = false;
    private boolean turnedFaceUpThisTurn = false;
    // set for transform and meld, needed for clone effects
    private boolean backside = false;

    private Player phasedOut;
    private boolean directlyPhasedOut = true;
    private boolean wontPhaseInNormal = false;

    private boolean usedToPayCost = false;

    private boolean isEmblem = false;
    private boolean isBoon = false;

    private int exertThisTurn = 0;
    private PlayerCollection exertedByPlayer = new PlayerCollection();
    private PlayerCollection detainedByPlayer = new PlayerCollection();

    private PlayerCollection targetedFromThisTurn = new PlayerCollection();

    private long worldTimestamp = -1;
    private long bestowTimestamp = -1;
    private long transformedTimestamp = -1;
    private long prototypeTimestamp = -1;
    private long mutatedTimestamp = -1;
    private int timesMutated = 0;

    private long gameTimestamp = -1; // permanents on the battlefield
    private long layerTimestamp = -1; // order for Static Abilities

    // stack of set power/toughness
    // x=timestamp y=StaticAbility id
    // AZ BRIDGE PATCH: the four P/T layer tables start as ONE shared immutable empty table and become a fresh
    // TreeBasedTable at their first write (azPtW). Nearly every card's stay empty for its life, and game copies and LKI
    // snapshots construct Cards by the thousand. Reads see an empty table either way; every write site below swaps in
    // a mutable table first, and removes from a still-empty table report false without touching it (an immutable
    // table's remove throws even when the cell is absent), so a missed write site fails loudly instead of diverging.
    private static final Table<Long, Long, Pair<Integer, Integer>> AZ_EMPTY_PT = com.google.common.collect.ImmutableTable.of();

    private static Table<Long, Long, Pair<Integer, Integer>> azPtInit() {
        return AZ_EMPTY_PT;
    }
    private Table<Long, Long, Pair<Integer,Integer>> newPTText = azPtInit(); // Text Change Layer 3
    private Table<Long, Long, Pair<Integer,Integer>> newPTCharacterDefining = azPtInit(); // Layer 7a
    private Table<Long, Long, Pair<Integer,Integer>> newPT = azPtInit(); // Layer 7b
    private Table<Long, Long, Pair<Integer,Integer>> boostPT = azPtInit(); // Layer 7c

    private static Table<Long, Long, Pair<Integer, Integer>> azPtW(final Table<Long, Long, Pair<Integer, Integer>> t) {
        return t == AZ_EMPTY_PT ? TreeBasedTable.create() : t;
    }

    private CardDamageHistory damageHistory = new CardDamageHistory();
    private Map<Card, Integer> assignedDamageMap;
    private Map<Integer, Integer> damage = Maps.newHashMap();
    private boolean hasBeenDealtDeathtouchDamage;
    private boolean hasBeenDealtExcessDamageThisTurn;
    private int excessDamageThisTurnAmount = 0;

    // regeneration
    private int shieldCount = 0;
    private int regeneratedThisTurn;

    private int turnInZone;
    // the player that under which control it enters
    private Player turnInController;

    private Map<String, Integer> xManaCostPaidByColor;

    private Player owner;
    private Player controller;
    private long controllerTimestamp;
    private NavigableMap<Long, Player> tempControllers = Maps.newTreeMap();

    private String originalText = "", text = "";
    private String chosenType = "";
    private String chosenType2 = "";
    private List<String> notedTypes = new ArrayList<>();
    private List<String> chosenColors;
    private ColorSet markedColor;
    private List<String> chosenName = new ArrayList<>();
    private Integer chosenNumber;
    private Player chosenPlayer;
    private Player promisedGift;
    private Player protectingPlayer;
    private EvenOdd chosenEvenOdd = null;
    private Direction chosenDirection = null;
    private String chosenMode = "";
    private String currentRoom = null;
    private String sector = null;
    private String chosenSector = null;
    private int sprocket = 0;
    private Map<Player, CardCollection> chosenMap = Maps.newHashMap();

    // points to the host that exiled this card, usually the one that has this object it its exiledCards field
    // however it could also be a different card which isn't an error but means the exiling SA was gained
    private Card exiledWith;
    private Player exiledBy;
    private SpellAbility exiledSA;

    private Map<Long, Player> goad = Maps.newTreeMap();

    private List<GameCommand> leavePlayCommandList = Lists.newArrayList();
    private List<GameCommand> untapCommandList;
    private List<GameCommand> changeControllerCommandList;
    private List<GameCommand> unattachCommandList;
    private List<GameCommand> faceupCommandList;
    private List<GameCommand> facedownCommandList;
    private List<GameCommand> phaseOutCommandList;
    private List<Object[]> staticCommandList;

    // Zone-changing spells should store card's zone here
    private Zone currentZone;

    // LKI copies of cards are allowed to store the LKI about the zone the card was known to be in last.
    // For all cards except LKI copies this should always be null.
    private Zone savedLastKnownZone;
    // LKI copies of cards store CMC separately to avoid shenanigans with the game state visualization
    // breaking when the LKI object is changed to a different card state.
    private int lkiCMC = -1;

    private CombatLki combatLKI;

    protected boolean renderForUi = true;
    private final CardView view;

    private String overlayText = null;

    private int planeswalkerAbilityActivated;
    private boolean planeswalkerActivationLimitUsed;

    private final ActivationTable numberTurnActivations = new ActivationTable();
    private final ActivationTable numberGameActivations = new ActivationTable();
    private final ActivationTable numberAbilityResolved = new ActivationTable();

    private Map<SpellAbility, List<String>> chosenModesTurn;
    private Map<SpellAbility, List<String>> chosenModesGame;
    private Map<SpellAbility, List<String>> chosenModesYourCombat;
    private Map<SpellAbility, List<String>> chosenModesYourLastCombat;

    private Table<SpellAbility, StaticAbility, List<String>> chosenModesTurnStatic;
    private Table<SpellAbility, StaticAbility, List<String>> chosenModesGameStatic;
    private Table<SpellAbility, StaticAbility, List<String>> chosenModesYourCombatStatic;
    private Table<SpellAbility, StaticAbility, List<String>> chosenModesYourLastCombatStatic;

    private ReplacementEffect shieldCounterReplaceDamage = null;
    private ReplacementEffect shieldCounterReplaceDestroy = null;
    private ReplacementEffect stunCounterReplaceUntap = null;
    private ReplacementEffect finalityCounterReplaceDying = null;

    // Enumeration for CMC request types
    public enum SplitCMCMode {
        CurrentSideCMC,
        LeftSplitCMC,
        RightSplitCMC
    }

    /**
     * Instantiates a new card not associated to any paper card.
     * @param id0 the unique id of the new card.
     */

    /*
     * *** AZ BRIDGE PATCH: LAZY COLLECTION FIELDS -- GENERATED, see tools/lazify_card.py. ***
     *
     * Stock builds all of these at construction. CardCopyService.getLKICopy is a large share of
     * all allocation and a real share of CPU here, most of it from Game.copyLastState(), which
     * rebuilds a full LKI Card for every card on every battlefield and in every graveyard -- each
     * running dozens of eager collection initialisers that stay EMPTY forever in this format.
     *
     * Behaviourally inert: nothing changes about WHEN a copy happens or what it ends up holding,
     * only whether an empty container is materialised. No invalidation logic, so unlike a snapshot
     * change-detector (dozens of recursive fingerprint inputs, rejected as a harder version of what
     * made pinstatics corrupt combat legality) this cannot be silently wrong.
     *
     * Two traps the generator handles, both of which compile-and-are-wrong if hand-edited:
     *   - a field whose name is ALSO a method (canBlockAdditional, canBlockAny): a same-named
     *     accessor rebinds every use site to that method. Skipped, left eager.
     *   - cross-instance reads: copyFrom reads `other.<field>` on ANOTHER Card, so the rename must
     *     follow a dot. Missing that NPE'd at the first draw.
     *
     * 47 fields lazified, 2 skipped for a name collision: canBlockAdditional, canBlockAny
     */

    private Table<Long, Long, List<String>> hiddenExtrinsicKeywords() {
        if (hiddenExtrinsicKeywords == null) {
            hiddenExtrinsicKeywords = new AzVersionedTable<>(TreeBasedTable.create(), this, forge.azbridge.ZoneCarriers.TRAIT_KINDS, forge.azbridge.Deltas.KEYWORDS); // AZ BRIDGE PATCH: kinds it moves
        }
        return hiddenExtrinsicKeywords;
    }

    private Table<Long, Long, ICardChangedType> changedCardTypesByText() {
        if (changedCardTypesByText == null) {
            changedCardTypesByText = new AzVersionedTable<>(TreeBasedTable.create(), this, forge.azbridge.ZoneCarriers.TYPE_KINDS | forge.azbridge.ZoneCarriers.TRAIT_KINDS, forge.azbridge.Deltas.TYPES | forge.azbridge.Deltas.ALL_LISTS); // AZ BRIDGE PATCH: kinds it moves
        }
        return changedCardTypesByText;
    }

    private Table<Long, Long, ICardChangedType> changedCardTypesCharacterDefining() {
        if (changedCardTypesCharacterDefining == null) {
            changedCardTypesCharacterDefining = new AzDeltaTable<>(TreeBasedTable.create(), this, forge.azbridge.Deltas.TYPES | forge.azbridge.Deltas.ALL_LISTS);
        }
        return changedCardTypesCharacterDefining;
    }

    private Table<Long, Long, ICardChangedType> changedCardTypes() {
        if (changedCardTypes == null) {
            changedCardTypes = new AzVersionedTable<>(TreeBasedTable.create(), this, forge.azbridge.ZoneCarriers.TYPE_KINDS | forge.azbridge.ZoneCarriers.TRAIT_KINDS, forge.azbridge.Deltas.TYPES | forge.azbridge.Deltas.ALL_LISTS); // AZ BRIDGE PATCH: kinds it moves
        }
        return changedCardTypes;
    }

    private Table<Long, Long, CardChangedName> changedCardNames() {
        if (changedCardNames == null) {
            changedCardNames = new AzDeltaTable<>(TreeBasedTable.create(), this, forge.azbridge.Deltas.NAME);
        }
        return changedCardNames;
    }

    private Table<Long, Long, IKeywordsChange> changedCardKeywordsByText() {
        if (changedCardKeywordsByText == null) {
            changedCardKeywordsByText = new AzVersionedTable<>(TreeBasedTable.create(), this, forge.azbridge.ZoneCarriers.TRAIT_KINDS, forge.azbridge.Deltas.KEYWORDS | forge.azbridge.Deltas.ALL_LISTS); // AZ BRIDGE PATCH: kinds it moves
        }
        return changedCardKeywordsByText;
    }

    private Table<Long, Long, KeywordsChange> changedCardKeywords() {
        if (changedCardKeywords == null) {
            changedCardKeywords = new AzVersionedTable<>(TreeBasedTable.create(), this, forge.azbridge.ZoneCarriers.TRAIT_KINDS, forge.azbridge.Deltas.KEYWORDS | forge.azbridge.Deltas.ALL_LISTS); // AZ BRIDGE PATCH: kinds it moves
        }
        return changedCardKeywords;
    }

    private Map<Triple<String, Long, Long>, KeywordInterface> storedKeywords() {
        if (storedKeywords == null) {
            storedKeywords = Maps.newHashMap();
        }
        return storedKeywords;
    }

    private Table<Long, Long, CardTraitChanges> changedCardTraitsByText() {
        if (changedCardTraitsByText == null) {
            changedCardTraitsByText = new AzVersionedTable<>(TreeBasedTable.create(), this, forge.azbridge.ZoneCarriers.TRAIT_KINDS, forge.azbridge.Deltas.TRAITS); // AZ BRIDGE PATCH: kinds it moves
        }
        return changedCardTraitsByText;
    }

    private Table<Long, Long, ICardTraitChanges> changedCardTraits() {
        if (changedCardTraits == null) {
            changedCardTraits = new AzVersionedTable<>(TreeBasedTable.create(), this, forge.azbridge.ZoneCarriers.TRAIT_KINDS, forge.azbridge.Deltas.TRAITS); // AZ BRIDGE PATCH: kinds it moves
        }
        return changedCardTraits;
    }

    private Table<StaticAbility, String, SpellAbility> storedSpellAbility() {
        if (storedSpellAbility == null) {
            storedSpellAbility = TreeBasedTable.create();
        }
        return storedSpellAbility;
    }

    private Table<StaticAbility, String, Trigger> storedTrigger() {
        if (storedTrigger == null) {
            storedTrigger = TreeBasedTable.create();
        }
        return storedTrigger;
    }

    private Table<StaticAbility, SpellAbility, SpellAbility> storedAbilityForTrigger() {
        if (storedAbilityForTrigger == null) {
            storedAbilityForTrigger = HashBasedTable.create();
        }
        return storedAbilityForTrigger;
    }

    private Table<StaticAbility, String, ReplacementEffect> storedReplacementEffect() {
        if (storedReplacementEffect == null) {
            storedReplacementEffect = TreeBasedTable.create();
        }
        return storedReplacementEffect;
    }

    private Table<StaticAbility, String, StaticAbility> storedStaticAbility() {
        if (storedStaticAbility == null) {
            storedStaticAbility = TreeBasedTable.create();
        }
        return storedStaticAbility;
    }

    private Table<StaticAbility, SpellAbility, SpellAbility> storedSpellAbililityByText() {
        if (storedSpellAbililityByText == null) {
            storedSpellAbililityByText = HashBasedTable.create();
        }
        return storedSpellAbililityByText;
    }

    private Table<StaticAbility, String, SpellAbility> storedSpellAbililityGainedByText() {
        if (storedSpellAbililityGainedByText == null) {
            storedSpellAbililityGainedByText = TreeBasedTable.create();
        }
        return storedSpellAbililityGainedByText;
    }

    private Table<StaticAbility, Trigger, Trigger> storedTriggerByText() {
        if (storedTriggerByText == null) {
            storedTriggerByText = HashBasedTable.create();
        }
        return storedTriggerByText;
    }

    private Table<StaticAbility, ReplacementEffect, ReplacementEffect> storedReplacementEffectByText() {
        if (storedReplacementEffectByText == null) {
            storedReplacementEffectByText = HashBasedTable.create();
        }
        return storedReplacementEffectByText;
    }

    private Table<StaticAbility, StaticAbility, StaticAbility> storedStaticAbilityByText() {
        if (storedStaticAbilityByText == null) {
            storedStaticAbilityByText = HashBasedTable.create();
        }
        return storedStaticAbilityByText;
    }

    private Map<Triple<String, Long, Long>, KeywordInterface> storedKeywordByText() {
        if (storedKeywordByText == null) {
            storedKeywordByText = Maps.newHashMap();
        }
        return storedKeywordByText;
    }

    private Table<Long, Long, CardColor> changedCardColorsByText() {
        if (changedCardColorsByText == null) {
            changedCardColorsByText = new AzDeltaTable<>(TreeBasedTable.create(), this, forge.azbridge.Deltas.COLOUR);
        }
        return changedCardColorsByText;
    }

    private Table<Long, Long, CardColor> changedCardColorsCharacterDefining() {
        if (changedCardColorsCharacterDefining == null) {
            changedCardColorsCharacterDefining = new AzDeltaTable<>(TreeBasedTable.create(), this, forge.azbridge.Deltas.COLOUR);
        }
        return changedCardColorsCharacterDefining;
    }

    private Table<Long, Long, CardColor> changedCardColors() {
        if (changedCardColors == null) {
            changedCardColors = new AzDeltaTable<>(TreeBasedTable.create(), this, forge.azbridge.Deltas.COLOUR);
        }
        return changedCardColors;
    }

    private NavigableMap<Long, CardCloneStates> clonedStates() {
        if (clonedStates == null) {
            clonedStates = Maps.newTreeMap();
        }
        return clonedStates;
    }

    private Table<Long, Long, Map<String, String>> changedSVars() {
        if (changedSVars == null) {
            changedSVars = new AzVersionedTable<>(TreeBasedTable.create(), this, 0); // AZ BRIDGE PATCH: kinds it moves
        }
        return changedSVars;
    }

    private Map<Long, PlayerCollection> mayLook() {
        if (mayLook == null) {
            mayLook = Maps.newHashMap();
        }
        return mayLook;
    }

    private Multimap<Long, Keyword> cantHaveKeywords() {
        if (cantHaveKeywords == null) {
            cantHaveKeywords = MultimapBuilder.hashKeys().hashSetValues().build();
        }
        return cantHaveKeywords;
    }

    private Map<CounterType, StaticAbility> counterTypeKeywordStatic() {
        if (counterTypeKeywordStatic == null) {
            counterTypeKeywordStatic = Maps.newHashMap();
        }
        return counterTypeKeywordStatic;
    }

    private Set<Object> rememberedObjects() {
        if (rememberedObjects == null) {
            rememberedObjects = Sets.newLinkedHashSet();
        }
        return rememberedObjects;
    }

    private List<String> draftActions() {
        if (draftActions == null) {
            draftActions = Lists.newArrayList();
        }
        return draftActions;
    }

    private Map<Card, Integer> assignedDamageMap() {
        if (assignedDamageMap == null) {
            assignedDamageMap = Maps.newTreeMap();
        }
        return assignedDamageMap;
    }

    private List<GameCommand> untapCommandList() {
        if (untapCommandList == null) {
            untapCommandList = Lists.newArrayList();
        }
        return untapCommandList;
    }

    private List<GameCommand> changeControllerCommandList() {
        if (changeControllerCommandList == null) {
            changeControllerCommandList = Lists.newArrayList();
        }
        return changeControllerCommandList;
    }

    private List<GameCommand> unattachCommandList() {
        if (unattachCommandList == null) {
            unattachCommandList = Lists.newArrayList();
        }
        return unattachCommandList;
    }

    private List<GameCommand> faceupCommandList() {
        if (faceupCommandList == null) {
            faceupCommandList = Lists.newArrayList();
        }
        return faceupCommandList;
    }

    private List<GameCommand> facedownCommandList() {
        if (facedownCommandList == null) {
            facedownCommandList = Lists.newArrayList();
        }
        return facedownCommandList;
    }

    private List<GameCommand> phaseOutCommandList() {
        if (phaseOutCommandList == null) {
            phaseOutCommandList = Lists.newArrayList();
        }
        return phaseOutCommandList;
    }

    private List<Object[]> staticCommandList() {
        if (staticCommandList == null) {
            staticCommandList = Lists.newArrayList();
        }
        return staticCommandList;
    }

    private Map<SpellAbility, List<String>> chosenModesTurn() {
        if (chosenModesTurn == null) {
            chosenModesTurn = Maps.newHashMap();
        }
        return chosenModesTurn;
    }

    private Map<SpellAbility, List<String>> chosenModesGame() {
        if (chosenModesGame == null) {
            chosenModesGame = Maps.newHashMap();
        }
        return chosenModesGame;
    }

    private Map<SpellAbility, List<String>> chosenModesYourCombat() {
        if (chosenModesYourCombat == null) {
            chosenModesYourCombat = Maps.newHashMap();
        }
        return chosenModesYourCombat;
    }

    private Map<SpellAbility, List<String>> chosenModesYourLastCombat() {
        if (chosenModesYourLastCombat == null) {
            chosenModesYourLastCombat = Maps.newHashMap();
        }
        return chosenModesYourLastCombat;
    }

    private Table<SpellAbility, StaticAbility, List<String>> chosenModesTurnStatic() {
        if (chosenModesTurnStatic == null) {
            chosenModesTurnStatic = HashBasedTable.create();
        }
        return chosenModesTurnStatic;
    }

    private Table<SpellAbility, StaticAbility, List<String>> chosenModesGameStatic() {
        if (chosenModesGameStatic == null) {
            chosenModesGameStatic = HashBasedTable.create();
        }
        return chosenModesGameStatic;
    }

    private Table<SpellAbility, StaticAbility, List<String>> chosenModesYourCombatStatic() {
        if (chosenModesYourCombatStatic == null) {
            chosenModesYourCombatStatic = HashBasedTable.create();
        }
        return chosenModesYourCombatStatic;
    }

    private Table<SpellAbility, StaticAbility, List<String>> chosenModesYourLastCombatStatic() {
        if (chosenModesYourLastCombatStatic == null) {
            chosenModesYourLastCombatStatic = HashBasedTable.create();
        }
        return chosenModesYourLastCombatStatic;
    }

    public Card(final int id0, final Game game0) {
        this(id0, null, game0);
    }

    /**
     * Instantiates a new card with a given paper card.
     * @param id0 the unique id of the new card.
     * @param paperCard0 the {@link IPaperCard} of which the new card is a
     * representation, or {@code null} if this new {@link Card} doesn't represent any paper
     * card.
     * @see IPaperCard
     */
    public Card(final int id0, final IPaperCard paperCard0, final Game game0) {
        this(id0, paperCard0, game0, game0 == null ? null : game0.getTracker());
    }
    public Card(final int id0, final IPaperCard paperCard0, final Game game0, final Tracker tracker0) {
        super(id0);

        game = game0;
        paperCard = paperCard0;
        view = new CardView(id0, tracker0);
        currentState = new CardState(view.getCurrentState(), this);
        states.put(CardStateName.Original, currentState);
        view.updateChangedColorWords(this);
        view.updateChangedTypes(this);
        view.updateSickness(this);
        view.updateClassLevel(this);
        view.updateDraftAction(this);
        if (paperCard != null) {
            setMarkedColors(paperCard.getMarkedColors());
            setPaperFoil(paperCard.isFoil());
        }
    }

    public int getHiddenId() {
        return view.getHiddenId();
    }

    public long getPrototypeTimestamp() { return prototypeTimestamp; }

    public long getTransformedTimestamp() { return transformedTimestamp; }
    public void setTransformedTimestamp(long ts) { this.transformedTimestamp = ts; }

    // The following methods are used to selectively update certain view components (text,
    // P/T, card types) in order to avoid card flickering due to aggressive full update
    public void updateAbilityTextForView() {
        view.getCurrentState().updateAbilityText(this, getCurrentState());
    }
    public void updateNonAbilityTextForView() {
        view.updateNonAbilityText(this);
    }

    public void updateManaCostForView() {
        currentState.getView().updateManaCost(this);
        // TODO re-factor Spell ManaCost fallback to CardState ManaCost
        if (getFirstSpellAbility() != null && getFirstSpellAbility().isSpell()) {
            getFirstSpellAbility().setPayCosts(getFirstSpellAbility().getPayCosts().copyWithDefinedMana(getManaCost()));
        }
    }

    public void updatePTforView() {
        getView().updateLethalDamage(this);
        currentState.getView().updatePower(this);
        currentState.getView().updateToughness(this);
    }

    public final void updateTypesForView() {
        currentState.updateTypesForView();
    }

    public final void updateColorForView() {
        currentState.getView().updateColors(this);
        currentState.getView().updateHasChangeColors(hasChangedCardColors());
    }

    public void updateAttackingForView() {
        view.updateAttacking(this);
        getGame().updateCombatForView();
    }
    public void updateBlockingForView() {
        view.updateBlocking(this);
        //ensure blocking arrow shown/hidden as needed
        getGame().updateCombatForView();
    }

    public void updateStateForView() {
        view.updateState(this);
    }

    public CardState getCurrentState() {
        return currentState;
    }

    public CardStateName getAlternateStateName() {
        if (hasAlternateState()) {
            if (isSplitCard()) {
                return currentStateName == CardStateName.RightSplit ? CardStateName.LeftSplit : CardStateName.RightSplit;
            } else if (getRules() != null) {
                CardStateName changedState = getRules().getSplitType().getChangedStateName();
                if (currentStateName != changedState) {
                    return changedState;
                }
            }
            return CardStateName.Original;
        }
        else if (isFaceDown()) {
            return CardStateName.Original;
        }
        return null;
    }

    public CardState getAlternateState() {
        if (hasAlternateState() || isFaceDown()) {
            return states.get(getAlternateStateName());
        }
        return null;
    }

    public CardState getState(final CardStateName state) {
        if (state == CardStateName.FaceDown) {
            return getFaceDownState();
        }
        CardCloneStates clStates = getLastClonedState();
        if (clStates == null) {
            return getOriginalState(state);
        }
        return clStates.get(state);
    }

    public boolean hasState(final CardStateName state) {
        if (state == CardStateName.FaceDown || state == CardStateName.EmptyRoom) {
            return true;
        }
        CardCloneStates clStates = getLastClonedState();
        if (clStates == null) {
            return states.containsKey(state);
        }
        return clStates.containsKey(state);
    }

    public CardState getOriginalState(final CardStateName state) {
        if (state == CardStateName.FaceDown) {
            return getFaceDownState();
        }
        if (state == CardStateName.EmptyRoom) {
            return getEmptyRoomState();
        }
        return states.get(state);
    }

    public CardState getFaceDownState() {
        if (!states.containsKey(CardStateName.FaceDown)) {
            states.put(CardStateName.FaceDown, CardUtil.getFaceDownCharacteristic(this));
        }
        return states.get(CardStateName.FaceDown);
    }

    public void setOriginalStateAsFaceDown() {
        // For Ertai's Meddling a morph spell
        currentState = CardUtil.getFaceDownCharacteristic(this, CardStateName.Original);
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.STATE);   // every characteristic and list can differ
        forge.azbridge.Deltas.noteVersion(this);
        states.put(CardStateName.Original, currentState);
        forge.azbridge.Deltas.noteTraits(this);
    }

    public boolean changeToState(final CardStateName state) {
        if (hasState(state)) {
            return setState(state, true);
        }
        return false;
    }

    public boolean setState(final CardStateName state, boolean updateView) {
        return setState(state, updateView, false);
    }
    public boolean setState(final CardStateName state, boolean updateView, boolean forceUpdate) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE | forge.azbridge.EventKinds.KW | forge.azbridge.EventKinds.COLOR | forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        // a state switch (face up or down, transform, flip) changes which statics the card has: the walk must collect them
        forge.azbridge.Deltas.noteStaticSet(this);
        boolean rollback = state == CardStateName.Original
                && (currentStateName == CardStateName.Flipped || currentStateName == CardStateName.Backside);
        boolean transform = state == CardStateName.Flipped || state == CardStateName.Backside || state == CardStateName.Meld;
        boolean needsTransformAnimation = transform || rollback;
        // faceDown has higher priority over clone states
        // while text change states doesn't apply while the card is faceDown
        if (state != CardStateName.FaceDown && state != CardStateName.EmptyRoom) {
            CardCloneStates cloneStates = getLastClonedState();
            if (cloneStates != null) {
                if (!cloneStates.containsKey(state)) {
                    throw new RuntimeException(getName() + " tried to switch to non-existant cloned state \"" + state + "\"!");
                    //return false; // Nonexistant state.
                }
            } else if (!states.containsKey(state)) {
                System.out.println(getName() + " tried to switch to non-existant state \"" + state + "\"!");
                return false; // Nonexistant state.
            }
        }

        if (state.equals(currentStateName) && !forceUpdate) {
            return false;
        }

        // Cleared tests, about to change states
        if (currentStateName.equals(CardStateName.FaceDown) && state.equals(CardStateName.Original)) {
            this.setManifested(null);
            this.setCloaked(null);
        }

        currentStateName = state;
        currentState = getState(state);
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.STATE);   // every characteristic and list can differ
        forge.azbridge.Deltas.noteVersion(this);
        forge.azbridge.Deltas.noteTraits(this);   // another state, another replacement list

        updateTypeCache();
        if (updateView) {
            updateStateForView();
            view.updateNeedsTransformAnimation(needsTransformAnimation);

            if (game != null) {
                // update Type, color and keywords again if they have changed
                if (!changedCardTypes().isEmpty()) {
                    updateTypesForView();
                }
                updateColorForView();

                if (!changedCardKeywords().isEmpty()) {
                    updateKeywords();
                }

                if (state == CardStateName.FaceDown) {
                    view.updateHiddenId(game.nextHiddenCardId());
                }
                game.fireEvent(new GameEventCardStatsChanged(this)); //ensure stats updated for new characteristics
            }
        }
        return true;
    }

    public Set<CardStateName> getStates() {
        return states.keySet();
    }

    public CardStateName getCurrentStateName() {
        return currentStateName;
    }

    // use by CopyPermanent
    public void setStates(Map<CardStateName, CardState> map) {
        forge.azbridge.Deltas.noteTraits(this);
        states.clear();
        states.putAll(map);
    }

    public final void addAlternateState(final CardStateName state, final boolean updateView) {
        states.put(state, new CardState(this, state));
        if (updateView) {
            updateStateForView();
        }
    }

    public void clearStates(final CardStateName state, boolean updateView) {
        if (states.remove(state) == null) {
            return;
        }
        if (state == currentStateName) {
            currentStateName = CardStateName.Original;
        }
        if (updateView) {
            updateStateForView();
        }
    }

    public boolean changeCardState(final String mode, final String customState, final SpellAbility cause) {
        if (isPhasedOut()) {
            return false;
        }
        if (mode == null) {
            return changeToState(CardStateName.smartValueOf(customState));
        }

        // flip and face-down don't overlap. That is there is no chance to turn face down a flipped permanent
        // and then any effect have it turn upface again and demand its former flip state to be restored
        // Proof: Morph cards never have ability that makes them flip, Ixidron does not suppose cards to be turned face up again,
        // Illusionary Mask affects cards in hand.
        if (mode.equals("Transform") && (isTransformable() || hasMergedCard())) {
            if (!canTransform(cause)) {
                return false;
            }

            // Need to remove mutated states, otherwise the changeToState() will fail
            if (hasMergedCard()) {
                removeMutatedStates();
            }
            long ts = game.getNextTimestamp();
            CardCollectionView cards = hasMergedCard() ? getMergedCards() : new CardCollection(this);
            boolean retResult = false;
            for (final Card c : cards) {
                if (!c.isTransformable()) {
                    continue;
                }
                c.backside = !c.backside;
                // 613.7g A transforming double-faced permanent receives a new timestamp each time it transforms.
                c.setLayerTimestamp(ts);
                boolean result = c.changeToState(c.backside ? CardStateName.Backside : CardStateName.Original);
                retResult = retResult || result;
            }
            if (hasMergedCard()) {
                rebuildMutatedStates(cause);
            }

            // run valid Replacement here
            getGame().getReplacementHandler().run(ReplacementType.Transform, AbilityKey.mapFromAffected(this));

            // do the Transform trigger here, it can also happen if the resulting state doesn't change
            // Clear old dfc trigger from the trigger handler
            getGame().getTriggerHandler().clearActiveTriggers(this, null);
            getGame().getTriggerHandler().registerActiveTrigger(this, false);

            if (cause == null || !cause.hasParam("ETB")) {
                final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);
                getGame().getTriggerHandler().runTrigger(TriggerType.Transformed, runParams, false);
            }
            setTransformedTimestamp(ts);

            return retResult;
        } else if (mode.equals("Flip")) {
            // 709.4. Flipping a permanent is a one-way process.
            if (isFlipped()) {
                return false;
            }

            boolean retResult = false;
            if (isFlipCard() || hasMergedCard()) {
                // Need to remove mutated states, otherwise the changeToState() will fail
                if (hasMergedCard()) {
                    removeMutatedStates();
                }
                CardCollectionView cards = hasMergedCard() ? getMergedCards() : new CardCollection(this);
                for (final Card c : cards) {
                    c.flipped = true;
                    // a facedown card does flip but the state doesn't change
                    // flipping doesn't cause it to have a new layer timestamp
                    if (c.facedown) continue;

                    boolean result = c.changeToState(CardStateName.Flipped);
                    retResult = retResult || result;
                }
                if (hasMergedCard()) {
                    rebuildMutatedStates(cause);
                    game.getTriggerHandler().clearActiveTriggers(this, null);
                    game.getTriggerHandler().registerActiveTrigger(this, false);
                }
            } else {
                // a card without flip state can still flip rules vise
                retResult = true;
                this.flipped = true;
            }
            return retResult;
        } else if (mode.equals("TurnFaceUp")) {
            if (isFaceDown()) {
                return turnFaceUp(cause);
            }
        } else if (mode.equals("TurnFaceDown")) {
            CardStateName oldState = getCurrentStateName();
            if (oldState == CardStateName.Original || oldState == CardStateName.Flipped
                    || oldState == CardStateName.LeftSplit || oldState == CardStateName.RightSplit || oldState == CardStateName.EmptyRoom) {
                return turnFaceDown();
            }
        } else if (mode.equals("Meld") && isMeldable()) {
            return changeToState(CardStateName.Meld);
        } else if (mode.equals("Specialize") && canSpecialize()) {
            if (customState.equalsIgnoreCase("white")) {
                return changeToState(CardStateName.SpecializeW);
            } else if (customState.equalsIgnoreCase("blue")) {
                return changeToState(CardStateName.SpecializeU);
            } else if (customState.equalsIgnoreCase("black")) {
                return changeToState(CardStateName.SpecializeB);
            } else if (customState.equalsIgnoreCase("red")) {
                return changeToState(CardStateName.SpecializeR);
            } else if (customState.equalsIgnoreCase("green")) {
                return changeToState(CardStateName.SpecializeG);
            }
        } else if (mode.equals("Unspecialize") && isSpecialized()) {
            return changeToState(CardStateName.Original);
        }
        return false;
    }

    public Card manifest(Player p, SpellAbility sa, Map<AbilityKey, Object> params) {
        // Turn Face Down (even if it's DFC).
        // Sometimes cards are manifested while already being face down
        if (!turnFaceDown(true) && !isFaceDown()) {
            return null;
        }

        // Just in case you aren't the controller, now you are!
        setController(p, game.getNextTimestamp());

        // Mark this card as "manifested"
        setManifested(sa);

        // Move to p's battlefield
        Card c = game.getAction().moveToPlay(this, p, sa, params);
        if (c.isInPlay()) {
            c.setManifested(sa);
            c.turnFaceDown(true);
            c.updateStateForView();
        }

        return c;
    }

    public Card cloak(Player p, SpellAbility sa, Map<AbilityKey, Object> params) {
        // Turn Face Down (even if it's DFC).
        // Sometimes cards are manifested while already being face down
        if (!turnFaceDown(true) && !isFaceDown()) {
            return null;
        }

        // Just in case you aren't the controller, now you are!
        setController(p, game.getNextTimestamp());

        // Mark this card as "cloaked"
        setCloaked(sa);
        // give it Ward:2
        getFaceDownState().addIntrinsicKeyword("Ward:2", true);

        // Move to p's battlefield
        Card c = game.getAction().moveToPlay(this, p, sa, params);
        if (c.isInPlay()) {
            c.setCloaked(sa);
            c.turnFaceDown(true);
            c.updateStateForView();
        }

        return c;
    }

    public boolean turnFaceDown() {
        return turnFaceDown(false);
    }
    public boolean turnFaceDown(boolean override) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE | forge.azbridge.EventKinds.KW | forge.azbridge.EventKinds.COLOR | forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        CardCollectionView cards = hasMergedCard() ? getMergedCards() : new CardCollection(this);
        boolean retResult = false;
        long ts = game.getNextTimestamp();
        for (final Card c : cards) {
            if (override || !c.isDoubleFaced()) {
                c.facedown = true;
                forge.azbridge.Deltas.noteVersion(c);
                // 613.7f A permanent receives a new timestamp each time it turns face up or face down.
                c.setLayerTimestamp(ts);
                if (c.setState(CardStateName.FaceDown, true)) {
                    c.runFacedownCommands();
                    retResult = true;
                }
            }
        }
        if (retResult && hasMergedCard()) {
            removeMutatedStates();
            rebuildMutatedStates(null);
            game.getTriggerHandler().clearActiveTriggers(this, null);
            game.getTriggerHandler().registerActiveTrigger(this, false);
        }
        return retResult;
    }

    public boolean turnFaceDownNoUpdate() {
        facedown = true;
        forge.azbridge.Deltas.noteVersion(this);
        return setState(CardStateName.FaceDown, false);
    }

    public boolean canBeTurnedFaceUp() {
        Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(this);
        return !getGame().getReplacementHandler().cantHappenCheck(ReplacementType.TurnFaceUp, repParams);
    }

    public void forceTurnFaceUp() {
        turnFaceUp(false, null);
    }

    public boolean turnFaceUp(SpellAbility cause) {
        return turnFaceUp(true, cause);
    }
    public boolean turnFaceUp(boolean runTriggers, SpellAbility cause) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE | forge.azbridge.EventKinds.KW | forge.azbridge.EventKinds.COLOR | forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        if (!isFaceDown() || !canBeTurnedFaceUp()) {
            return false;
        }

        CardCollectionView cards = hasMergedCard() ? getMergedCards() : new CardCollection(this);
        boolean retResult = false;
        long ts = game.getNextTimestamp();
        for (final Card c : cards) {
            boolean result;
            if (c.isFlipped() && c.isFlipCard()) {
                result = c.setState(CardStateName.Flipped, true);
            } else {
                result = c.setState(CardStateName.Original, true);
            }

            c.facedown = false;
            forge.azbridge.Deltas.noteVersion(c);
            // 613.7f A permanent receives a new timestamp each time it turns face up or face down.
            c.setLayerTimestamp(ts);
            c.turnedFaceUpThisTurn = true;
            if (c.isInPlay()) {
                c.updateRooms();
            }
            c.updateStateForView(); //fixes cards with backside viewable
            // need to run faceup commands, currently
            // it does cleanup the modified facedown state
            if (result) {
                c.runFaceupCommands();
            }
            retResult = retResult || result;
        }

        if (!retResult) return false;

        final TriggerHandler triggerHandler = game.getTriggerHandler();
        if (hasMergedCard()) {
            removeMutatedStates();
            rebuildMutatedStates(cause);
            triggerHandler.clearActiveTriggers(this, null);
            triggerHandler.registerActiveTrigger(this, false);
        }
        if (runTriggers) {
            Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(this);
            repParams.put(AbilityKey.Cause, cause);
            game.getReplacementHandler().run(ReplacementType.TurnFaceUp, repParams);

            final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);
            runParams.put(AbilityKey.Cause, cause);

            triggerHandler.registerActiveTrigger(this, false);
            triggerHandler.runTrigger(TriggerType.TurnFaceUp, runParams, false);
        }

        return true;
    }

    public boolean wasTurnedFaceUpThisTurn() {
        return turnedFaceUpThisTurn;
    }

    public boolean canTransform(SpellAbility cause) {
        if (isFaceDown()) {
            return false;
        }
        Card transformCard = this;
        if (hasMergedCard()) {
            boolean hasTransformCard = false;
            for (final Card c : getMergedCards()) {
                if (c.isTransformable()) {
                    hasTransformCard = true;
                    transformCard = c;
                    break;
                }
            }
            if (!hasTransformCard) {
                return false;
            }
        } else if (!isTransformable()) {
            return false;
        }

        // below only when in play
        if (!isInPlay()) {
            return true;
        }

        CardStateName destState = transformCard.backside ? CardStateName.Original : CardStateName.Backside;

        // use Original State for the transform check
        if (!transformCard.getOriginalState(destState).getType().isPermanent()) {
            return false;
        }

        return !StaticAbilityCantTransform.cantTransform(this, cause);
    }

    @Override
    public final String getName() {
        return getName(currentState);
    }

    /**
     * AZ BRIDGE PATCH. The layer tables below (changed names, colours, set P/T, P/T boosts) are empty
     * for nearly every card in these formats, yet each read built a chain of iterators over them, and some created
     * the table itself. Every fast path returns exactly what the loop returns when it iterates nothing: when there is
     * nothing to iterate, do not build the iterator. Allocation matters here because the machine's memory bandwidth,
     * not its cores, bounds how many games run at once.
     */
    private static boolean azEmpty(Table<?, ?, ?> t) {
        return t == null || t.isEmpty();
    }

    public final String getName(CardState state) {
        if (azEmpty(changedCardNames)) {
            return state.getName();
        }
        String name = state.getName();
        for (CardChangedName change : this.changedCardNames().values()) {
            if (change.isOverwrite()) {
                name = change.newName();
            }
        }
        return name;
    }

    public final String getDisplayName() {
        return getDisplayName(currentState);
    }

    public final String getDisplayName(CardState state) {
        //If this card has a changed name, don't use flavor names.
        if(state.getFlavorName() == null || hasNameOverwrite())
            return getName(state);
        return state.getFlavorName();
    }

    public final boolean hasNameOverwrite() {
        if (azEmpty(changedCardNames)) {
            return false;
        }
        return changedCardNames().values().stream().anyMatch(CardChangedName::isOverwrite);
    }

    public final boolean hasNonLegendaryCreatureNames() {
        boolean result = false;
        for (CardChangedName change : this.changedCardNames().values()) {
            if (change.isOverwrite()) {
                result = false;
            } else if (change.addNonLegendaryCreatureNames()) {
                result = true;
            }
        }
        return result;
    }

    @Override
    public final void setName(final String name0) {
        currentState.setName(name0);
    }

    public void addChangedName(final String name0, boolean addNonLegendaryCreatureNames, long timestamp, long staticId) {
        changedCardNames().put(timestamp, staticId, new CardChangedName(name0, addNonLegendaryCreatureNames));
        updateNameforView();
    }

    public boolean removeChangedName(long timestamp, long staticId) {
        return removeChangedName(timestamp, staticId, true);
    }
    public boolean removeChangedName(long timestamp, long staticId, boolean updateView) {
        boolean changed = changedCardNames().remove(timestamp, staticId) != null;
        if (changed && updateView) {
            updateNameforView();
        }
        return changed;
    }

    public boolean clearChangedName() {
        boolean changed = !changedCardNames().isEmpty();
        changedCardNames().clear();
        return changed;
    }

    public void updateNameforView() {
        currentState.getView().updateName(currentState);
    }

    private record CardChangedName(String newName, boolean addNonLegendaryCreatureNames) {
        public boolean isOverwrite() {
            return newName != null;
        }
    }

    public void setGamePieceType(GamePieceType gamePieceType) {
        this.gamePieceType = gamePieceType;
        this.view.updateGamePieceType(this);
        updateTokenView();
    }

    public GamePieceType getGamePieceType() {
        return gamePieceType;
    }

    // is this "Card" supposed to be a token?
    public final boolean isToken() {
        if (isInPlay() && hasMergedCard()) {
            return getTopMergedCard().gamePieceType == GamePieceType.TOKEN;
        }
        return gamePieceType == GamePieceType.TOKEN;
    }
    public final boolean isRealToken() {
        return gamePieceType == GamePieceType.TOKEN;
    }

    public final boolean isCopiedSpell() {
        return this.gamePieceType == GamePieceType.COPIED_SPELL;
    }

    public final boolean isImmutable() {
        return this.gamePieceType == GamePieceType.EFFECT;
    }

    public final boolean isInAlternateState() {
        return currentStateName != CardStateName.Original;
    }

    public final boolean hasAlternateState() {
        // Note: Since FaceDown state is created lazily (whereas previously
        // it was always created), adjust threshold based on its existence.
        int threshold = states.containsKey(CardStateName.FaceDown) ? 2 : 1;

        int numStates = states.size();

        return numStates > threshold;
    }

    public final boolean isTransformable() {
        return getRules() != null && getRules().isTransformable();
    }

    public final boolean isMeldable() {
        return getRules() != null && getRules().getSplitType() == CardSplitType.Meld;
    }

    public final boolean isModal() {
        return getRules() != null && getRules().getSplitType() == CardSplitType.Modal;
    }

    public final boolean isDoubleFaced() {
        return isTransformable() || isMeldable();
    }

    public final boolean isFlipCard() {
        return hasState(CardStateName.Flipped);
    }

    public final boolean isSplitCard() {
        // Normal Split Cards, these need to return true before Split States are added
        if (getRules() != null && getRules().getSplitType() == CardSplitType.Split) {
            return true;
        }
        // in case or clones or copies
        return hasState(CardStateName.LeftSplit);
    }

    public final boolean isAdventureCard() {
        if (!hasState(CardStateName.Secondary))
            return false;
        return getState(CardStateName.Secondary).getType().hasSubtype("Adventure");
    }

    public final boolean isOnAdventure() {
        if (!isAdventureCard())
            return false;
        if (!equals(getExiledWith()))
            return false;
        if (!CardStateName.Secondary.equals(getExiledWith().getCurrentStateName()))
            return false;
        if (!getExiledWith().getType().hasSubtype("Adventure")) {
            return false;
        }
        return true;
    }

    public final boolean isBackSide() {
        return backside;
    }
    public final void setBackSide(boolean value) {
        backside = value;
    }

    public boolean isCloned() {
        return !clonedStates().isEmpty() && clonedStates().lastEntry().getKey() != mutatedTimestamp
                && clonedStates().lastEntry().getKey() != prototypeTimestamp;
    }

    public final boolean isFaceDown() {
        if (hasMergedCard()) {
            return getTopMergedCard().facedown;
        }
        return facedown;
    }

    public final boolean isRealFaceDown() {
        return facedown;
    }
    public final void setFaceDown(boolean value) {
        if (facedown != value) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.STATE);   // every characteristic and list can differ
        }
        facedown = value;
        forge.azbridge.Deltas.noteVersion(this);
        forge.azbridge.Deltas.noteTraits(this);
    }

    public final boolean isTransformed() {
        if (isMeldable() || hasMergedCard()) {
            return false;
        }
        return this.isTransformable() && isBackSide();
    }

    public final boolean isFlipped() {
        return flipped;
    }
    public final void setFlipped(boolean value) {
        flipped = value;
    }

    public final CardCollectionView getDevouredCards() {
        return CardCollection.getView(devouredCards);
    }
    public final void addDevoured(final Card c) {
        if (devouredCards == null) {
            devouredCards = new CardCollection();
        }
        devouredCards.add(c);
    }

    public final CardCollectionView getExploited() {
        return CardCollection.getView(exploitedCards);
    }
    public final void addExploited(final Card c) {
        if (exploitedCards == null) {
            exploitedCards = new CardCollection();
        }
        exploitedCards.add(c);
    }

    public final CardCollectionView getDelved() {
        return CardCollection.getView(delvedCards);
    }
    public final void addDelved(final Card c) {
        if (delvedCards == null) {
            delvedCards = new CardCollection();
        }
        delvedCards.add(c);
    }
    public final void clearDelved() {
        delvedCards = null;
    }

    public final CardCollectionView getConvoked() {
        if (getCastSA() == null) {
            return CardCollection.EMPTY;
        }
        return getCastSA().getTappedForConvoke();
    }

    public final CardCollectionView getEmerged() {
        if (getCastSA() == null) {
            return CardCollection.EMPTY;
        }
        return new CardCollection(getCastSA().getSacrificedAsEmerge());
    }

    public final Iterable<Object> getRemembered() {
        return rememberedObjects();
    }
    public final boolean hasRemembered() {
        return !rememberedObjects().isEmpty();
    }
    public final int getRememberedCount() {
        return rememberedObjects().size();
    }
    public final Object getFirstRemembered() {
        return Iterables.getFirst(rememberedObjects(), null);
    }
    public final <T> boolean isRemembered(T o) {
        return rememberedObjects().contains(o);
    }
    public final <T> void addRemembered(final T o) {
        if (rememberedObjects().add(o)) {
            view.updateRemembered(this);
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        }
    }
    public final <T> void addRemembered(final Iterable<T> objects) {
        boolean changed = false;
        for (T o : objects) {
            if (rememberedObjects().add(o)) {
                changed = true;
            }
        }
        if (changed) {
            view.updateRemembered(this);
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        }
    }
    public final <T> void removeRemembered(final T o) {
        if (rememberedObjects().remove(o)) {
            view.updateRemembered(this);
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        }
    }

    public final <T> void removeRemembered(final Iterable<T> list) {
        boolean changed = false;
        for (T o : list) {
            if (rememberedObjects().remove(o)) {
                changed = true;
            }
        }
        if (changed) {
            view.updateRemembered(this);
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        }
    }
    public final void clearRemembered() {
        if (rememberedObjects().isEmpty()) { return; }
        rememberedObjects().clear();
        view.updateRemembered(this);
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
    }
    public final void updateRemembered() {
        view.updateRemembered(this);
    }

    public final CardCollectionView getImprintedCards() {
        return CardCollection.getView(imprintedCards);
    }
    public final boolean hasImprintedCard() {
        return FCollection.hasElements(imprintedCards);
    }
    public final boolean hasImprintedCard(Card c) {
        return FCollection.hasElement(imprintedCards, c);
    }
    public final void addImprintedCard(final Card c) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        imprintedCards = view.addCard(imprintedCards, c, TrackableProperty.ImprintedCards);
    }
    public final void addImprintedCards(final Iterable<Card> cards) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        imprintedCards = view.addCards(imprintedCards, cards, TrackableProperty.ImprintedCards);
    }
    public final void removeImprintedCard(final Card c) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        imprintedCards = view.removeCard(imprintedCards, c, TrackableProperty.ImprintedCards);
    }
    public final void removeImprintedCards(final Iterable<Card> cards) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        imprintedCards = view.removeCards(imprintedCards, cards, TrackableProperty.ImprintedCards);
    }
    public final void clearImprintedCards() {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        imprintedCards = view.clearCards(imprintedCards, TrackableProperty.ImprintedCards);
    }

    public final void addToChosenMap(final Player p, final CardCollection chosen) {
        chosenMap.put(p, chosen);
    }
    public final Map<Player, CardCollection> getChosenMap() {
        return chosenMap;
    }

    public final CardCollectionView getGainControlTargets() { //used primarily with AbilityFactory_GainControl
        return CardCollection.getView(gainControlTargets);
    }
    public final void addGainControlTarget(final Card c) {
        gainControlTargets = view.addCard(gainControlTargets, c, TrackableProperty.GainControlTargets);
    }
    public final void removeGainControlTargets(final Card c) {
        gainControlTargets = view.removeCard(gainControlTargets, c, TrackableProperty.GainControlTargets);
    }
    public final boolean hasGainControlTarget() {
        return FCollection.hasElements(gainControlTargets);
    }
    public final boolean hasGainControlTarget(Card c) {
        return FCollection.hasElement(gainControlTargets, c);
    }

    public final CardCollectionView getUntilLeavesBattlefield() {
        return CardCollection.getView(untilLeavesBattlefield);
    }
    public final void addUntilLeavesBattlefield(final Card c) {
        untilLeavesBattlefield = view.addCard(untilLeavesBattlefield, c, TrackableProperty.UntilLeavesBattlefield);
    }
    public final void addUntilLeavesBattlefield(final Iterable<Card> cards) {
        untilLeavesBattlefield = view.addCards(untilLeavesBattlefield, cards, TrackableProperty.UntilLeavesBattlefield);
    }
    public final void removeUntilLeavesBattlefield(final Card c) {
        untilLeavesBattlefield = view.removeCard(untilLeavesBattlefield, c, TrackableProperty.UntilLeavesBattlefield);
    }

    public final CardCollectionView getExiledCards() {
        return CardCollection.getView(exiledCards);
    }
    public final boolean hasExiledCard() {
        return FCollection.hasElements(exiledCards);
    }
    public final boolean hasExiledCard(Card c) {
        return FCollection.hasElement(exiledCards, c);
    }
    public final void addExiledCard(final Card c) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        exiledCards = view.addCard(exiledCards, c, TrackableProperty.ExiledCards);
    }
    public final void addExiledCards(final Iterable<Card> cards) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        exiledCards = view.addCards(exiledCards, cards, TrackableProperty.ExiledCards);
    }
    public final void removeExiledCard(final Card c) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        exiledCards = view.removeCard(exiledCards, c, TrackableProperty.ExiledCards);
    }

    public final CardCollectionView getHauntedBy() {
        return CardCollection.getView(hauntedBy);
    }
    public final boolean isHaunted() {
        return FCollection.hasElements(hauntedBy);
    }
    public final boolean isHauntedBy(Card c) {
        return FCollection.hasElement(hauntedBy, c);
    }
    public final void addHauntedBy(Card c, final boolean update) {
        hauntedBy = view.addCard(hauntedBy, c, TrackableProperty.HauntedBy);
        if (c != null && update) {
            c.setHaunting(this);
        }
    }
    public final void addHauntedBy(Card c) {
        addHauntedBy(c, true);
    }
    public final void removeHauntedBy(Card c) {
        hauntedBy = view.removeCard(hauntedBy, c, TrackableProperty.HauntedBy);
    }

    public final Card getHaunting() {
        return haunting;
    }
    public final void setHaunting(final Card c) {
        haunting = view.setCard(haunting, c, TrackableProperty.Haunting);
    }

    public final Card getPairedWith() {
        return pairedWith;
    }
    public final void setPairedWith(final Card c) {
        if (pairedWith != c) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        }
        pairedWith = view.setCard(pairedWith, c, TrackableProperty.PairedWith);
        if (game != null) {
            game.azNotePaired(this, c != null);   // the static sweep's candidate sets (Game.azCtlDirty, azPairedSet)
        }
        // AZ BRIDGE PATCH: a pair forms or breaks with no game event
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_STATIC_DEPS | forge.azbridge.Deltas.G_SCOPE);
    }
    public final boolean isPaired() {
        return pairedWith != null;
    }

    public Card getMeldedWith() { return meldedWith; }
    public void setMeldedWith(Card meldedWith) { this.meldedWith = meldedWith; }

    public final CardCollectionView getEncodedCards() {
        return CardCollection.getView(encodedCards);
    }
    public final boolean hasEncodedCard() {
        return FCollection.hasElements(encodedCards);
    }
    public final boolean hasEncodedCard(Card c) {
        return FCollection.hasElement(encodedCards, c);
    }
    public final void addEncodedCard(final Card c) {
        encodedCards = view.addCard(encodedCards, c, TrackableProperty.EncodedCards);
    }
    public final void addEncodedCards(final Iterable<Card> cards) {
        encodedCards = view.addCards(encodedCards, cards, TrackableProperty.EncodedCards);
    }
    public final void removeEncodedCard(final Card c) {
        encodedCards = view.removeCard(encodedCards, c, TrackableProperty.EncodedCards);
    }
    public final void clearEncodedCards() {
        encodedCards = view.clearCards(encodedCards, TrackableProperty.EncodedCards);
    }

    public final Card getEncodingCard() {
        return encoding;
    }
    public final void setEncodingCard(final Card e) {
        encoding = e;
    }

    public final CardCollectionView getMergedCards() {
        return CardCollection.getView(mergedCards);
    }
    public final void setMergedCards(Iterable<Card> mc) {
        mergedCards = new CardCollection(mc);
    }

    public final Card getTopMergedCard() {
        return mergedCards.get(0);
    }
    public final boolean hasMergedCard() {
        return FCollection.hasElements(mergedCards);
    }
    public final void addMergedCard(final Card c) {
        if (mergedCards == null) {
            mergedCards = new CardCollection();
        }
        mergedCards.add(c);
    }
    public final void addMergedCardToTop(final Card c) {
        mergedCards.add(0, c);
    }
    public final void removeMergedCard(final Card c) {
        mergedCards.remove(c);
    }
    public final void clearMergedCards() {
        mergedCards.clear();
    }

    public final Card getMergedToCard() {
        return mergedTo;
    }
    public final void setMergedToCard(final Card c) {
        mergedTo = c;
    }
    public final boolean isMerged() {
        return getMergedToCard() != null;
    }

    public final boolean isMutated() {
        return mutatedTimestamp != -1;
    }
    public final long getMutatedTimestamp() {
        return mutatedTimestamp;
    }
    public final void setMutatedTimestamp(final long t) {
        mutatedTimestamp = t;
    }

    public final int getTimesMutated() {
        return timesMutated;
    }
    public final void setTimesMutated(final int t) {
        timesMutated = t;
    }

    public final void removeMutatedStates() {
        if (isMutated()) {
            removeCloneState(getMutatedTimestamp());
        }
    }
    public final void rebuildMutatedStates(final CardTraitBase sa) {
        if (!isFaceDown()) {
            final CardCloneStates mutatedStates = CardFactory.getMutatedCloneStates(this, sa);
            addCloneState(mutatedStates, getMutatedTimestamp());
        }
    }

    /**
     * Gives a collection of all cards that are melded, merged, or are otherwise representing
     * a single permanent alongside this one.
     * @param includeSelf Whether this card is included in the resulting CardCollection.
     */
    public final CardCollection getAllComponentCards(boolean includeSelf) {
        CardCollection out = new CardCollection();
        if(includeSelf)
            out.add(this);
        if(this.getMeldedWith() != null)
            out.add(this.getMeldedWith());
        if(mergedTo != null) //Should be safe to recurse here so long as mergedTo remains a one-way relationship.
            out.addAll(mergedTo.getAllComponentCards(true));
        if(this.hasMergedCard())
            out.addAll(mergedCards);
        if(!includeSelf) //mergedCards includes self.
            out.remove(this);
        return out;
    }

    public final void moveMergedToSubgame(SpellAbility cause) {
        if (hasMergedCard()) {
            Zone zone = getZone();
            int pos = -1;
            for (int i = 0; i < zone.size(); i++) {
                if (zone.get(i) == this) {
                    pos = i;
                    break;
                }
            }
            Card newTop = null;
            for (final Card c : mergedCards) {
                if (c != this) {
                    newTop = c;
                }
            }

            if (newTop != null) {
                removeMutatedStates();
                newTop.mergedCards = mergedCards;
                newTop.mergedTo = null;
                mergedCards = null;
                mergedTo = newTop;

                newTop.mutatedTimestamp = mutatedTimestamp;
                newTop.timesMutated = timesMutated;
                mutatedTimestamp = -1;
                timesMutated = 0;

                zone.remove(this);
                newTop.getZone().add(this);
                setZone(newTop.getZone());

                newTop.getZone().remove(newTop);
                zone.add(newTop, pos);
                newTop.setZone(zone);
            }
        }

        Card topCard = getMergedToCard();
        if (topCard != null) {
            setMergedToCard(null);
            topCard.removeMergedCard(this);
            topCard.removeMutatedStates();
            topCard.rebuildMutatedStates(cause);
        }
    }

    public final void retainPaidList(final SpellAbility cause, final String list) {
        for (Card craft : cause.getPaidList(list)) {
            if (!craft.equals(this) && !craft.isToken()) {
                addExiledCard(craft);
                craft.setExiledWith(this);
                craft.setExiledBy(cause.getActivatingPlayer());
            }
        }
    }

    public final List<Integer> getStoredRolls() {
        return storedRolls;
    }
    public final List<String> getStoredRollsForView() {
        List<String> forView = new ArrayList<>();
        for (Integer i : storedRolls) {
            forView.add(String.valueOf(i));
        }
        return forView;
    }
    public final void addStoredRolls(final List<Integer> results) {
        if (storedRolls == null) {
            storedRolls = Lists.newArrayList();
        }
        storedRolls.addAll(results);
        storedRolls.sort(null);
        view.updateStoredRolls(this);
    }
    public final void replaceStoredRoll(final Map<Integer, Integer> replaceMap) {
        for (Integer oldValue : replaceMap.keySet()) {
            storedRolls.remove(oldValue);
            storedRolls.add(replaceMap.get(oldValue));
        }
        storedRolls.sort(null);
        view.updateStoredRolls(this);
    }

    public final String getFlipResult(final Player flipper) {
        if (flipResult == null) {
            return null;
        }
        return flipResult.get(flipper);
    }
    public final void addFlipResult(final Player flipper, final String result) {
        if (flipResult == null) {
            flipResult = Maps.newTreeMap();
        }
        flipResult.put(flipper, result);
    }
    public final void clearFlipResult() {
        flipResult = null;
    }

    public final int getXManaCostPaid() {
        if (getCastSA() != null) {
            Integer paid = getCastSA().getXManaCostPaid();
            return paid == null ? 0 : paid;
        }
        return 0;
    }

    public final Map<String, Integer> getXManaCostPaidByColor() {
        return xManaCostPaidByColor;
    }
    public final void setXManaCostPaidByColor(final Map<String, Integer> xByColor) {
        xManaCostPaidByColor = xByColor;
    }

    public final int getXManaCostPaidCount(final String colors) {
        int count = 0;
        if (xManaCostPaidByColor != null) {
            for (Entry<String, Integer> m : xManaCostPaidByColor.entrySet()) {
                if (colors.contains(m.getKey())) {
                    count += m.getValue();
                }
            }
        }
        return count;
    }

    public List<Card> getBlockedThisTurn() {
        return blockedThisTurn;
    }
    public void addBlockedThisTurn(Card attacker) {
        blockedThisTurn.add(attacker);
    }
    public void clearBlockedThisTurn() {
        blockedThisTurn.clear();
    }

    public List<Card> getBlockedByThisTurn() {
        return blockedByThisTurn;
    }
    public void addBlockedByThisTurn(Card blocker) {
        blockedByThisTurn.add(blocker);
    }
    public void clearBlockedByThisTurn() {
        blockedByThisTurn.clear();
    }

    //MustBlockCards are cards that this Card must block if able in an upcoming combat.
    //This is cleared at the end of each turn.
    public final CardCollectionView getMustBlockCards() {
        return CardCollection.getView(Iterables.concat(mustBlockCards.values()));
    }
    public final void addMustBlockCard(long ts, final Card c) {
        mustBlockCards.put(ts, new CardCollection(c));
        view.updateMustBlockCards(this);
    }
    public final void addMustBlockCards(long ts, final Iterable<Card> attackersToBlock) {
        mustBlockCards.put(ts, new CardCollection(attackersToBlock));
        view.updateMustBlockCards(this);
    }
    public final void removeMustBlockCards(long ts) {
        mustBlockCards.remove(ts);
        view.updateMustBlockCards(this);
    }
    public final void clearMustBlockCards() {
        mustBlockCards.clear();
        view.updateMustBlockCards(this);
    }

    public final Card getCloneOrigin() {
        return cloneOrigin;
    }
    public final void setCloneOrigin(final Card cloneOrigin0) {
        cloneOrigin = view.setCard(cloneOrigin, cloneOrigin0, TrackableProperty.CloneOrigin);
    }

    public final boolean hasFirstStrike() {
        return hasKeyword(Keyword.FIRST_STRIKE);
    }
    public final boolean hasDoubleStrike() {
        return hasKeyword(Keyword.DOUBLE_STRIKE);
    }
    public final boolean hasSecondStrike() {
        return hasDoubleStrike() || !hasFirstStrike();
    }

    public final boolean hasSuspend() {
        return hasKeyword(Keyword.SUSPEND) && getLastKnownZone().is(ZoneType.Exile)
                && getCounters(CounterEnumType.TIME) >= 1;
    }

    public final boolean hasConverge() {
        return "Count$Converge".equals(getSVar("X")) || "Count$Converge".equals(getSVar("Y")) ||
            hasKeyword(Keyword.SUNBURST) || hasKeyword("Modular:Sunburst");
    }

    @Override
    public final boolean canReceiveCounters(final CounterType type) {
        if (isPhasedOut()) {
            return false;
        }
        if (StaticAbilityCantPutCounter.anyCantPutCounter(this, type)) {
            return false;
        }
        return true;
    }

    @Override
    public final boolean canRemoveCounters(final CounterType type) {
        if (isPhasedOut()) {
            return false;
        }
        final Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(this);
        repParams.put(AbilityKey.CounterType, type);
        repParams.put(AbilityKey.Result, 0);
        repParams.put(AbilityKey.IsDamage, false);
        if (game.getReplacementHandler().cantHappenCheck(ReplacementType.RemoveCounter, repParams)) {
            return false;
        }
        return true;
    }

    @Override
    public Integer getCounterMax(final CounterType counterType) {
        if (counterType.is(CounterEnumType.DREAM)) {
            return StaticAbilityMaxCounter.maxCounter(this, counterType);
        }
        return null;
    }

    @Override
    public void addCounterInternal(final CounterType counterType, final int n, final Player source, final boolean fireEvents, GameEntityCounterTable table, Map<AbilityKey, Object> params) {
        forge.azbridge.Deltas.noteSba(this);
        int addAmount = n;

        if (addAmount <= 0 || !canReceiveCounters(counterType)) {
            // CR 107.1b
            return;
        }
        final int oldValue = getCounters(counterType);

        Integer max = getCounterMax(counterType);
        if (max != null) {
            addAmount = Math.min(addAmount, max - oldValue);
            if (addAmount <= 0) {
                return;
            }
        }

        final int newValue = addAmount + oldValue;
        if (fireEvents) {
            getGame().updateLastStateForCard(this);

            final SpellAbility cause = (SpellAbility) params.get(AbilityKey.Cause);

            // Not sure why firing events wraps EVERYTHING ins

            final int powerBonusBefore = getPowerBonusFromCounters();
            final int toughnessBonusBefore = getToughnessBonusFromCounters();
            final int loyaltyBefore = getCurrentLoyalty();

            int addedThisTurn = getGame().getCounterAddedThisTurn(counterType, this);
            setCounters(counterType, newValue);
            getGame().addCounterAddedThisTurn(source, counterType, this, addAmount);
            view.updateCounters(this);

            //fire card stats changed event if p/t bonuses or loyalty changed from added counters
            if (powerBonusBefore != getPowerBonusFromCounters() || toughnessBonusBefore != getToughnessBonusFromCounters() || loyaltyBefore != getCurrentLoyalty()) {
                getGame().fireEvent(new GameEventCardStatsChanged(this));
            }

            // play the Add Counter sound
            getGame().fireEvent(new GameEventCardCounters(this, counterType, oldValue, newValue));

            // Run triggers
            final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);
            runParams.put(AbilityKey.Source, source);
            runParams.put(AbilityKey.CounterType, counterType);
            if (params != null) {
                runParams.putAll(params);
            }
            for (int i = 0; i < addAmount; i++) {
                runParams.put(AbilityKey.CounterAmount, oldValue + i + 1);
                getGame().getTriggerHandler().runTrigger(
                        TriggerType.CounterAdded, AbilityKey.newMap(runParams), false);
            }
            if (addAmount > 0) {
                runParams.put(AbilityKey.CounterAmount, addAmount);
                runParams.put(AbilityKey.FirstTime, addedThisTurn == 0);
                getGame().getTriggerHandler().runTrigger(
                        TriggerType.CounterAddedOnce, AbilityKey.newMap(runParams), false);
                if (cause != null) {
                    // 702.100b A creature “evolves” when one or more +1/+1 counters are put on it as a result of its evolve ability resolving.
                    if (cause.isKeyword(Keyword.EVOLVE) && counterType.is(CounterEnumType.P1P1)) {
                        getGame().getTriggerHandler().runTrigger(TriggerType.Evolved, AbilityKey.mapFromCard(this), false);
                    }

                    // 702.149c Some creatures with training have abilities that trigger when they train.
                    // “When this creature trains” means “When a resolving training ability puts a +1/+1 counter on this creature.”
                    if (cause.isKeyword(Keyword.TRAINING) && counterType.is(CounterEnumType.P1P1)) {
                        getGame().getTriggerHandler().runTrigger(TriggerType.Trains, AbilityKey.mapFromCard(this), false);
                    }
                }
            }
        } else {
            setCounters(counterType, newValue);

            getGame().addCounterAddedThisTurn(source, counterType, this, addAmount);
            view.updateCounters(this);
        }
        if (createCounterStatic(counterType)) {
            updateKeywords();
        }
        if (table != null) {
            table.put(source, this, counterType, addAmount);
        }
    }

    public boolean createCounterStatic(CounterType counterType) {
        StaticAbility result;
        if (counterType.is(CounterEnumType.MANABOND)) {
            result = counterTypeKeywordStatic().computeIfAbsent(counterType, ct -> {
                String s = "Mode$ Continuous | AffectedDefined$ Self | EffectZone$ All | AddType$ Land | RemoveCardTypes$ True | RemoveSubTypes$ True | RemoveAllAbilities$ True | AddAbility$ ManaReflected";
                StaticAbility stAb = StaticAbility.create(s, this, currentState, true);
                String abStr = "AB$ ManaReflected | Cost$ T | Valid$ Defined.Self | ColorOrType$ Color | ReflectProperty$ Is | SpellDescription$ Add one mana of any of this card's colors.";
                stAb.setSVar("ManaReflected", abStr);
                return stAb;
            });
        } else if (counterType.isKeywordCounter()) {
            result = counterTypeKeywordStatic().computeIfAbsent(counterType, ct -> {
                return StaticAbility.create("Mode$ Continuous | AffectedDefined$ Self | EffectZone$ All | AddKeyword$ " + ct.toString(), this, currentState, true);
            });

            if (!Keyword.smartValueOf(counterType.toString().split(":")[0]).isMultipleRedundant()) {
                result.putParam("KeywordMultiplier", String.valueOf(getCounters(counterType)));
            }
        } else if (counterType.is(CounterEnumType.HONE)) {
            // Each hone counter on an Equipment grants +1/+0 to the equipped creature.
            // The amount reads the live counter count, so it stays correct as counters change.
            result = counterTypeKeywordStatic().computeIfAbsent(counterType, ct -> {
                StaticAbility stAb = StaticAbility.create("Mode$ Continuous | EffectZone$ Battlefield | Affected$ Creature.EquippedBy | AddPower$ HoneCounters"
                        + " | Description$ Equipped creature gets +1/+0 for each hone counter on this Equipment.", this, currentState, true);
                stAb.setSVar("HoneCounters", "Count$CardCounters.HONE");
                return stAb;
            });
        } else {
            return false;
        }
        result.putParam("Timestamp", String.valueOf(game.getNextTimestamp()));
        return true;
    }

    @Override
    public final int subtractCounter(final CounterType counterName, final int n, final Player remover) {
        return subtractCounter(counterName, n, remover, false);
    }

    public final int subtractCounter(final CounterType counterName, final int n, final Player remover, final boolean isDamage) {
        forge.azbridge.Deltas.noteSba(this);
        int oldValue = getCounters(counterName);
        int newValue = max(oldValue - n, 0);

        final Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(this);
        repParams.put(AbilityKey.CounterType, counterName);
        repParams.put(AbilityKey.Result, newValue);
        repParams.put(AbilityKey.IsDamage, isDamage);
        switch (getGame().getReplacementHandler().run(ReplacementType.RemoveCounter, repParams)) {
            case NotReplaced:
                break;
            case Updated:
                int result = (int) repParams.get(AbilityKey.Result);
                newValue = result;
                if (newValue <= 0) {
                    newValue = 0;
                }
                break;
            case Replaced:
                return 0;
            default:
                break;
        }

        final int delta = oldValue - newValue;
        if (delta == 0) { return 0; }

        int powerBonusBefore = getPowerBonusFromCounters();
        int toughnessBonusBefore = getToughnessBonusFromCounters();
        int loyaltyBefore = getCurrentLoyalty();

        setCounters(counterName, newValue);
        view.updateCounters(this);

        if (newValue <= 0 && (counterName.is(CounterEnumType.MANABOND) || counterName.isKeywordCounter())) {
            updateKeywords();
        }

        //fire card stats changed event if p/t bonuses or loyalty changed from subtracted counters
        if (powerBonusBefore != getPowerBonusFromCounters() || toughnessBonusBefore != getToughnessBonusFromCounters() || loyaltyBefore != getCurrentLoyalty()) {
            getGame().fireEvent(new GameEventCardStatsChanged(this));
        }

        // Play the Subtract Counter sound
        getGame().fireEvent(new GameEventCardCounters(this, counterName, oldValue, newValue));

        getGame().addCounterRemovedThisTurn(counterName, this, delta);

        // Run triggers
        int curCounters = oldValue;
        final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);
        runParams.put(AbilityKey.CounterType, counterName);
        runParams.put(AbilityKey.Player, remover);
        for (int i = 0; i < delta && curCounters != 0; i++) {
            runParams.put(AbilityKey.NewCounterAmount, --curCounters);
            getGame().getTriggerHandler().runTrigger(TriggerType.CounterRemoved, AbilityKey.newMap(runParams), false);
        }
        runParams.put(AbilityKey.CounterAmount, delta);
        runParams.put(AbilityKey.NewCounterAmount, newValue);
        getGame().getTriggerHandler().runTrigger(TriggerType.CounterRemovedOnce, runParams, false);

        return delta;
    }

    @Override
    public final void setCounters(final Multiset<CounterType> allCounters) {
        forge.azbridge.Deltas.noteSba(this);
        boolean changed = counters.contains(CounterEnumType.MANABOND) || counters.elementSet().stream().allMatch(CounterType::isKeywordCounter);
        // the replacement carriers are the one carrier list counters move (AZ_REP_COUNTERS), before or after
        final boolean repCounters = azHasRepCounter(counters) || azHasRepCounter(allCounters);
        counters = allCounters;
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.COUNTERS | forge.azbridge.Deltas.PT
                | (repCounters ? forge.azbridge.Deltas.REPLACEMENT_LIST : 0L));
        forge.azbridge.Deltas.noteVersion(this);
        forge.azbridge.Deltas.noteTraits(this, repCounters ? 1 << forge.azbridge.ZoneCarriers.REPLACEMENTS : 0);
        view.updateCounters(this);

        if (!isLKI()) {
            for (CounterType ct : counters.elementSet()) {
                if (createCounterStatic(ct)) {
                    changed = true;
                }
            }
        }
        if (changed) {
            updateKeywords();
        }
    }

    @Override
    public final void clearCounters() {
        forge.azbridge.Deltas.noteSba(this);
        if (counters.isEmpty()) { return; }
        boolean changed = counters.contains(CounterEnumType.MANABOND) || counters.elementSet().stream().allMatch(CounterType::isKeywordCounter);

        counters.clear();
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.COUNTERS | forge.azbridge.Deltas.PT);
        forge.azbridge.Deltas.noteVersion(this);
        forge.azbridge.Deltas.noteTraits(this);
        view.updateCounters(this);

        if (changed) {
            updateKeywords();
        }
    }

    public final void putEtbCounters(Map<Optional<Player>, Multiset<CounterType>> etbCounters) {
        if (etbCounters == null) {
            return;
        }
        // used for LKI
        for (Multiset<CounterType> m : etbCounters.values()) {
            for (Multiset.Entry<CounterType> e : m.entrySet()) {
                CounterType ct = e.getElement();
                if (canReceiveCounters(ct)) {
                    setCounters(ct, getCounters(ct) + e.getCount());
                }
            }
        }
    }

    public final String getSVar(final String var) {
        for (Map<String, String> map : changedSVars().values()) {
            if (map.containsKey(var)) {
                return map.get(var);
            }
        }
        return currentState.getSVar(var);
    }

    public final boolean hasSVar(final String var) {
        for (Map<String, String> map : changedSVars().values()) {
            if (map.containsKey(var)) {
                return true;
            }
        }
        return currentState.hasSVar(var);
    }

    public final void setSVar(final String var, final String str) {
        currentState.setSVar(var, str);
    }

    public final void copyChangedSVarsFrom(Card other) {
        changedSVars().clear();
        changedSVars().putAll(other.changedSVars());
    }

    @Override
    public final Map<String, String> getSVars() {
        return currentState.getSVars();
    }

    public final void setSVars(final Map<String, String> newSVars) {
        currentState.setSVars(newSVars);
    }

    public final void removeSVar(final String var) {
        currentState.removeSVar(var);
    }

    public final void addChangedSVars(Map<String, String> map, long timestamp, long staticId) {
        this.changedSVars().put(timestamp, staticId, map);
    }
    public final void removeChangedSVars(long timestamp, long staticId) {
        this.changedSVars().remove(timestamp, staticId);
    }

    public final int getTurnInZone() {
        return turnInZone;
    }
    public final void setTurnInZone(final int turn) {
        turnInZone = turn;
    }

    public final boolean enteredThisTurn() {
        return getTurnInZone() == game.getPhaseHandler().getTurn();
    }

    public final Player getTurnInController() {
        return turnInController;
    }
    public final void setTurnInController(final Player p) {
        turnInController = p;
    }

    public final void setManaCost(final ManaCost s) {
        currentState.setManaCost(s);
    }
    public final ManaCost getOriginalManaCost() {
        return currentState.getManaCost();
    }

    public final ManaCost getManaCost() {
        ManaCost result = getOriginalManaCost();
        if (changedCardManaCost.isEmpty()) {
            return result;
        }
        for (CardManaCost mc : changedCardManaCost.values()) {
            if (mc.additional()) {
                result = ManaCost.combine(result, mc.mana());
            } else {
                result = mc.mana();
            }
        }
        return result;
    }

    public void calculatePerpetualAdjustedManaCost() {
        currentState.calculatePerpetualAdjustedManaCost();
        if (isSplitCard()) {
            if (currentState.getCard().getState(CardStateName.LeftSplit) != null) {
                currentState.getCard().getState(CardStateName.LeftSplit).calculatePerpetualAdjustedManaCost();
            }
            if (currentState.getCard().getState(CardStateName.RightSplit) != null) {
                currentState.getCard().getState(CardStateName.RightSplit).calculatePerpetualAdjustedManaCost();
            }
        }
    }

    public void addChangedManaCost(ManaCost cost, boolean additional, long timestamp, long staticId) {
        changedCardManaCost.put(timestamp, staticId, new CardManaCost(cost, additional));
        updateManaCostForView();
    }
    public boolean removeChangedManaCost(long timestamp, long staticId) {
        boolean result = changedCardManaCost.remove(timestamp, staticId) != null;
        updateManaCostForView();
        return result;
    }
    private record CardManaCost(ManaCost mana, boolean additional) {

    }


    public final boolean hasChosenPlayer() {
        return chosenPlayer != null;
    }
    public final Player getChosenPlayer() {
        return chosenPlayer;
    }
    public final void setChosenPlayer(final Player p) {
        if (chosenPlayer == p) { return; }
        chosenPlayer = p;
        view.updateChosenPlayer(this);
    }

    public final void setSecretChosenPlayer(final Player p) {
        chosenPlayer = p;
    }
    public final void revealChosenPlayer() {
        view.updateChosenPlayer(this);
    }

    public final boolean hasPromisedGift() {
        return promisedGift != null;
    }
    public final Player getPromisedGift() {
        return promisedGift;
    }
    public final void setPromisedGift(final Player p) {
        if (promisedGift == p) { return; }
        promisedGift = p;
        view.updatePromisedGift(this);
    }

    public final Player getProtectingPlayer() {
        return protectingPlayer;
    }
    public final void setProtectingPlayer(final Player p) {
        if (protectingPlayer == p) { return; }
        protectingPlayer = p;
        view.updateProtectingPlayer(this);
    }

    public final boolean hasChosenNumber() {
        return chosenNumber != null;
    }
    public final Integer getChosenNumber() {
        return chosenNumber;
    }

    public final void setChosenNumber(final int i) { setChosenNumber(i, false); }
    public final void setChosenNumber(final int i, final boolean secret) {
        chosenNumber = i;
        if (!secret) view.updateChosenNumber(this);
    }
    public final void clearChosenNumber() {
        chosenNumber = null;
        view.clearChosenNumber();
    }

    public final Card getExiledWith() {
        return exiledWith;
    }
    public final void setExiledWith(final Card e) {
        if (exiledWith != e) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);
        }
        exiledWith = view.setCard(exiledWith, e, TrackableProperty.ExiledWith);
        forge.azbridge.Deltas.noteVersion(this);
    }

    public final void cleanupExiledWith() {
        if (exiledWith == null || exiledWith.isLKI()) {
            return;
        }
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.RELATION);   // the link is cleared below

        // TODO this may not find the right card in case the ability was granted
        exiledWith.removeExiledCard(this);
        exiledWith.removeUntilLeavesBattlefield(this);

        exiledWith = null;
        forge.azbridge.Deltas.noteVersion(this);
        exiledBy = null;
        exiledSA = null;
    }

    public final Player getExiledBy() { return exiledBy; }
    public final void setExiledBy(final Player ep) {
        exiledBy = ep;
    }

    public final SpellAbility getExiledSA() { return exiledSA;}
    public final void setExiledSA(final SpellAbility sa) {
        exiledSA = sa;
    }

    public final String getChosenType() {
        return chosenType;
    }
    public final void setChosenType(final String s) {
        if (!java.util.Objects.equals(chosenType, s)) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.CHOSEN);
        }
        chosenType = s;
        view.updateChosenType(this);
    }
    public final boolean hasChosenType() {
        return chosenType != null && !chosenType.isEmpty();
    }

    public final void setSecretChosenType(final String s) {
        chosenType = s;
    }
    public final void revealChosenType() {
        view.updateChosenType(this);
    }

    // used by card Illusionary Terrain
    public final String getChosenType2() {
        return chosenType2;
    }
    public final void setChosenType2(final String s) {
        chosenType2 = s;
        view.updateChosenType2(this);
    }
    public final boolean hasChosenType2() {
        return chosenType2 != null && !chosenType2.isEmpty();
    }

    public final boolean hasAnyNotedType() {
        return notedTypes != null && !notedTypes.isEmpty();
    }

    public final void addNotedType(final String type) {
        notedTypes.add(type);
        view.updateNotedTypes(this);
    }

    public final Iterable<String> getNotedTypes() {
        if (notedTypes == null) {
            return Lists.newArrayList();
        }
        return notedTypes;
    }

    public final int getNumNotedTypes() {
        if (notedTypes == null) {
            return 0;
        }
        return notedTypes.size();
    }

    public final String getChosenColor() {
        if (hasChosenColor()) {
            return chosenColors.get(0);
        }
        return "";
    }
    public final Iterable<String> getChosenColors() {
        if (chosenColors == null) {
            return Lists.newArrayList();
        }
        return chosenColors;
    }
    public final void setChosenColors(final List<String> s) {
        if (!java.util.Objects.equals(chosenColors, s)) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.CHOSEN);
        }
        chosenColors = s;
        view.updateChosenColors(this);
    }
    public boolean hasChosenColor() {
        return chosenColors != null && !chosenColors.isEmpty();
    }
    public boolean hasChosenColor(String s) {
        return chosenColors != null && chosenColors.contains(s);
    }

    public final boolean hasPaperFoil() {
        return view.hasPaperFoil();
    }
    public final void setPaperFoil(final boolean v) {
        view.updatePaperFoil(v);
    }

    public final ColorSet getMarkedColors() {
        if (markedColor == null) {
            return ColorSet.C;
        }
        return markedColor;
    }
    public final void setMarkedColors(final ColorSet s) {
        markedColor = s;
        view.updateMarkedColors(this);
    }
    public boolean hasMarkedColor() {
        return markedColor != null && !markedColor.isColorless();
    }
    public final Card getChosenCard() {
        return getChosenCards().getFirst();
    }
    public final CardCollectionView getChosenCards() {
        return CardCollection.getView(chosenCards);
    }
    public final void setChosenCards(final Iterable<Card> cards) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.CHOSEN);

        chosenCards = view.setCards(chosenCards, cards, TrackableProperty.ChosenCards);
    }
    public boolean hasChosenCard() {
        return FCollection.hasElements(chosenCards);
    }
    public boolean hasChosenCard(Card c) {
        return FCollection.hasElement(chosenCards, c);
    }

    public Direction getChosenDirection() {
        return chosenDirection;
    }
    public void setChosenDirection(Direction chosenDirection0) {
        if (chosenDirection == chosenDirection0) { return; }
        chosenDirection = chosenDirection0;
        view.updateChosenDirection(this);
    }

    public String getChosenMode() {
        return chosenMode;
    }
    public void setChosenMode(String mode) {
        if (!java.util.Objects.equals(chosenMode, mode)) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.CHOSEN);
        }
        chosenMode = mode;
        view.updateChosenMode(this);
    }

    public String getCurrentRoom() {
        return currentRoom;
    }
    public void setCurrentRoom(String room) {
        currentRoom = room;
        view.updateCurrentRoom(this);
        updateAbilityTextForView();
    }
    public boolean isInLastRoom() {
        for (final Trigger t : getTriggers()) {
            SpellAbility sa = t.getOverridingAbility();
            if (sa.getParam("RoomName").equals(currentRoom) && !sa.hasParam("NextRoom")) {
                return true;
            }
        }
        return false;
    }

    public String getSector() {
        return sector;
    }
    public void assignSector(String s) {
        sector = s;
        view.updateSector(this);
    }
    public boolean hasSector() {
        return sector != null;
    }
    public String getChosenSector() {
        return chosenSector;
    }
    public final void setChosenSector(final String s) {
        chosenSector = s;
    }

    public int getSprocket() {
        return this.sprocket;
    }
    public void setSprocket(int sprocket) {
        int oldSprocket = this.sprocket;
        this.sprocket = sprocket;
        view.updateSprocket(this);
        game.fireEvent(new GameEventSprocketUpdate(this, oldSprocket, sprocket));
    }
    public void handleChangedControllerSprocketReset() {
        //See GameAction.stateBasedAction_Contraption.
        //This could be rolled into a bigger handleChangedController method, but I don't know what else would go in it.
        if(this.sprocket != 0)
            this.setSprocket(-1);
    }

    // used for cards like Meddling Mage...
    public final String getNamedCard() {
        return hasNamedCard() ? Iterables.getLast(chosenName) : "";
    }
    public final List<String> getNamedCards() {
        return chosenName;
    }
    public final void setNamedCards(final List<String> s) {
        chosenName = s;
        view.updateNamedCard(this);
    }

    public final void addNamedCard(final String s) {
        chosenName.add(s);
        view.updateNamedCard(this);
    }

    public boolean hasNamedCard() {
        return !chosenName.isEmpty();
    }

    public boolean hasChosenEvenOdd() {
        return chosenEvenOdd != null;
    }

    public EvenOdd getChosenEvenOdd() {
        return chosenEvenOdd;
    }
    public void setChosenEvenOdd(EvenOdd chosenEvenOdd0) {
        if (chosenEvenOdd == chosenEvenOdd0) { return; }
        chosenEvenOdd = chosenEvenOdd0;
        view.updateChosenEvenOdd(this);
    }

    public final String getSpellText() {
        return text;
    }

    public final void setText(final String t) {
        originalText = t;
        text = originalText;
    }

    // get the text that does not belong to a cards abilities (and is not really
    // there rules-wise)
    public final String getNonAbilityText() {
        final StringBuilder sb = new StringBuilder();
        final StringBuilder sbLong = new StringBuilder();

        for (String keyword : getHiddenExtrinsicKeywords()) {
            sbLong.append(keyword).append("\r\n");
        }
        if (sb.length() > 0) {
            sb.append("\r\n");
            if (sbLong.length() > 0) {
                sb.append("\r\n");
            }
        }
        if (sbLong.length() > 0) {
            sbLong.append("\r\n");
        }
        sb.append(sbLong);

        if (!mayPlay.isEmpty()) {
            PlayerCollection players = new PlayerCollection();
            for (CardPlayOption o : mayPlay.values()) {
                if (getController() == o.getPlayer() || o.grantsZonePermissions())
                    players.add(o.getPlayer());
            }
            if (!players.isEmpty()) {
                sb.append("May be played by: ");
                sb.append(Lang.joinHomogenous(players));
                sb.append("\r\n");
            }
        }

        return sb.toString();
    }

    // convert a keyword list to the String that should be displayed in game
    private String keywordsToText(final Collection<KeywordInterface> keywords) {
        final StringBuilder sb = new StringBuilder();
        final StringBuilder sbLong = new StringBuilder();

        List<String> printedKW = new ArrayList<>();

        int i = 0;
        for (KeywordInterface inst : keywords) {
            String keyword = inst.getOriginal();
            try {
                if (keyword.startsWith("etbCounter")) {
                    final String[] p = keyword.split(":");
                    final StringBuilder s = new StringBuilder();
                    if (p.length > 4) {
                        if (!"no desc".equals(p[4])) {
                            s.append(p[4]);
                        }
                    } else {
                        s.append(getName()).append(" enters with ");
                        s.append(Lang.nounWithNumeralExceptOne(p[2],
                                CounterType.getType(p[1]).getName().toLowerCase() + " counter"));
                        s.append(" on it.");
                    }
                    sbLong.append(s).append("\r\n");
                } else if (keyword.startsWith("DeckLimit")) {
                    final String[] k = keyword.split(":");
                    sbLong.append(k[2]).append("\r\n");
                } else if (keyword.startsWith("Enchant") && inst instanceof KeywordWithType kwt) {
                    String desc = kwt.getTypeDescription();
                    sbLong.append("Enchant ").append(desc).append("\r\n");
                } else if (keyword.startsWith("Morph") || keyword.startsWith("Megamorph")
                        || keyword.startsWith("Multikicker") || keyword.startsWith("Echo")
                        || keyword.startsWith("Disguise") || keyword.startsWith("Reflect")
                        || keyword.startsWith("Mayhem") || keyword.startsWith("Recover")
                        || keyword.startsWith("Sneak") || keyword.startsWith("Squad")
                        || keyword.startsWith("Emerge") || keyword.startsWith("More Than Meets the Eye")
                        || keyword.startsWith("Level up") || keyword.startsWith("Plot")
                        || keyword.startsWith("Impending") || keyword.equals("Suspend")) {
                    sbLong.append(inst.getTitle()).append(" (").append(inst.getReminderText()).append(")");
                    sbLong.append("\r\n");
                } else if (keyword.startsWith("Escape") || keyword.startsWith("Foretell:")
                        || keyword.startsWith("Madness:") || keyword.startsWith("Reconfigure")
                        || keyword.startsWith("Miracle") || keyword.startsWith("Offspring")) {
                    String[] k = keyword.split(":");
                    sbLong.append(k[0]);
                    if (k.length > 1) {
                        final Cost mCost;
                        if ("ManaCost".equals(k[1])) {
                            ManaCost cost;
                            if (keyword.startsWith("Miracle") && k.length > 2) {
                                // TODO better handle 2 hybrid, these should not be reduced?
                                ManaCostBeingPaid mcbp = new ManaCostBeingPaid(getManaCost());
                                mcbp.decreaseGenericMana(Integer.valueOf(k[2]));
                                cost = mcbp.toManaCost();
                            } else {
                                cost = getManaCost();
                            }
                            mCost = new Cost(cost, true);
                        } else {
                            mCost = new Cost(k[1], true);
                        }
                        if (mCost.isOnlyManaCost()) {
                            sbLong.append(" ");
                        } else {
                            sbLong.append("—");
                        }
                        if (keyword.startsWith("Reconfigure") && k.length > 2) {
                            final String[] altCost = new Cost(k[2], true).toString().split(" ");
                            sbLong.append("—").append(altCost[0]).append(" ").append(mCost.toString()).append(" or ").append(altCost[1]);
                        } else {
                            sbLong.append(mCost.toString());
                            if (!mCost.isOnlyManaCost()) {
                                sbLong.append(".");
                            }
                            if (k.length > 3) {
                                sbLong.append(". ").append(k[3]);
                            }
                        }
                        sbLong.append(" (").append(inst.getReminderText()).append(")");
                        sbLong.append("\r\n");
                    }
                } else if (keyword.startsWith("Cumulative upkeep")) {
                    sbLong.append("Cumulative upkeep ");
                    final String[] upkeepCostParams = keyword.split(":");
                    sbLong.append(upkeepCostParams.length > 2 ? "— " + upkeepCostParams[2] : ManaCostParser.parse(upkeepCostParams[1]));
                    sbLong.append("\r\n");
                } else if (keyword.startsWith("AlternateAdditionalCost")) {
                    final String[] costs = keyword.split(":", 2)[1].split(":");
                    sbLong.append("As an additional cost to cast this spell, ");
                    for (int n = 0; n < costs.length; n++) {
                        final Cost cost = new Cost(costs[n], false);
                        if (cost.isOnlyManaCost()) {
                            sbLong.append(" pay ");
                        }
                        sbLong.append(StringUtils.uncapitalize(cost.toSimpleString()));
                        sbLong.append(n + 1 == costs.length ? ".\r\n\r\n" : n + 2 == costs.length && costs.length > 2
                                ? ", or " : n + 2 == costs.length ? " or " : ", ");
                    }
                } else if (keyword.startsWith("Kicker")) {
                    sbLong.append(kickerDesc(keyword, inst.getReminderText())).append("\r\n");
                } else if (keyword.startsWith("Trample:")) {
                    sbLong.append(inst.getTitle()).append(" (").append(inst.getReminderText()).append(")").append("\r\n");
                } else if (keyword.startsWith("Hexproof:")) {
                    final String[] k = keyword.split(":");
                    sbLong.append(inst.getTitle());
                    // skip reminder text for more complicated Hexproofs
                    if (k.length <= 2 || !k[2].contains(" and ") && !k[2].contains("each")) {
                        sbLong.append(" (").append(inst.getReminderText()).append(")");
                    }
                    sbLong.append("\r\n");
                } else if (keyword.startsWith("Protection:")) {
                    final String[] k = keyword.split(":");
                    if (k.length > 2) {
                        sbLong.append("Protection from ").append(k[2]);
                    } else {
                        sbLong.append(inst.getTitle());
                    }
                    sbLong.append("\r\n");
                } else if (inst.getKeyword().equals(Keyword.COMPANION)) {
                    sbLong.append("Companion — ");
                    sbLong.append(((Companion)inst).getDescription());
                } else if (keyword.startsWith("MayFlash")) {
                    // Pseudo keywords, only print Reminder
                    sbLong.append(inst.getReminderText()).append("\r\n");
                } else if (keyword.equals("Provoke") || keyword.equals("Ingest") || keyword.equals("Unleash")
                        || keyword.equals("Living Weapon") || keyword.equals("Myriad") || keyword.equals("Exploit")
                        || keyword.equals("Changeling") || keyword.equals("Delve") || keyword.equals("Decayed")
                        || keyword.equals("Split second") || keyword.equals("Sunburst") || keyword.equals("Riot")
                        || keyword.equals("Soulbond") || keyword.equals("Retrace")
                        || keyword.equals("Double team") || keyword.equals("Living metal")
                        || keyword.equals("Foretell") // for the ones without cost
                        || keyword.equals("Ascend") || keyword.equals("Umbra armor")
                        || keyword.equals("Battle cry") || keyword.equals("Devoid")
                        || keyword.equals("Daybound") || keyword.equals("Nightbound")
                        || keyword.equals("Increment")
                        || keyword.equals("Choose a Background") || keyword.equals("Compleated")
                        || keyword.equals("Space sculptor") || keyword.equals("Doctor's companion")
                        || keyword.equals("Start your engines") || keyword.startsWith("Modular")
                        || keyword.startsWith("Bloodthirst") || keyword.startsWith("Dredge")
                        || keyword.startsWith("Fabricate") || keyword.startsWith("Soulshift") || keyword.startsWith("Bushido")
                        || keyword.startsWith("Saddle") || keyword.startsWith("Tribute") || keyword.startsWith("Absorb")
                        || keyword.startsWith("Graft") || keyword.startsWith("Fading") || keyword.startsWith("Vanishing:")
                        || keyword.startsWith("Afterlife") || keyword.startsWith("Hideaway") || keyword.startsWith("Toxic")
                        || keyword.startsWith("Afflict") || keyword.startsWith ("Poisonous") || keyword.startsWith("Rampage")
                        || keyword.startsWith("Renown") || keyword.startsWith("Annihilator") || keyword.startsWith("Ripple")
                        || keyword.startsWith("Ward")) {
                    sbLong.append(inst.getTitle()).append(" (").append(inst.getReminderText()).append(")");
                } else if (keyword.startsWith("Partner with:")) {
                    final String[] k = keyword.split(":");
                    sbLong.append("Partner with ").append(k[1]).append(" (").append(inst.getReminderText()).append(")");
                } else if (keyword.startsWith("Partner")) {
                    sbLong.append(inst.getTitle()).append(" (").append(inst.getReminderText()).append(")");
                } else if (keyword.startsWith("Prototype")) {
                    final String[] k = keyword.split(":");
                    final Cost cost = new Cost(k[1], false);
                    sbLong.append(k[0]).append(" ").append(cost.toSimpleString()).append(" ").append("[").append(k[2]);
                    sbLong.append("/").append(k[3]).append("] ").append("(").append(inst.getReminderText()).append(")");
                } else if (keyword.startsWith("Crew")) {
                    final String[] k = keyword.split(":");
                    sbLong.append("Crew ").append(k[1]);
                    if (k.length > 2) {
                        if (k[2].contains("ActivationLimit$ 1")) {
                            sbLong.append(". Activate only once each turn.");
                        }
                    }
                    sbLong.append(" (").append(inst.getReminderText()).append(")");
                } else if (keyword.startsWith("Casualty")) {
                    final String[] k = keyword.split(":");
                    sbLong.append("Casualty ").append(k[1]);
                    if (k.length >= 4) {
                        sbLong.append(". ").append(k[3]);
                    }
                    sbLong.append(" (").append(inst.getReminderText()).append(")");
                } else if (keyword.equals("Gift")) {
                    sbLong.append(keyword);
                    Trigger trig = inst.getTriggers().stream().findFirst().orElse(null);
                    if (trig != null && trig.getCardState().getFirstSpellAbilityWithFallback().hasAdditionalAbility("GiftAbility")) {
                        sbLong.append(" ").append(trig.getCardState().getFirstSpellAbilityWithFallback().getAdditionalAbility("GiftAbility").getParam("GiftDescription"));
                    }
                    sbLong.append("\r\n");
                } else if (keyword.startsWith("Starting intensity")) {
                    sbLong.append(TextUtil.fastReplace(keyword, ":", " "));
                } else if (keyword.contains("Haunt")) {
                    sb.append("\r\nHaunt (").append(inst.getReminderText()).append(")");
                } else if (keyword.startsWith("Bands with other")) {
                    final String[] k = keyword.split(":");
                    String desc = k.length > 2 ? k[2] : CardType.getPluralType(k[1]);
                    sbLong.append(k[0]).append(" ").append(desc).append(" (").append(inst.getReminderText()).append(")");
                } else if (keyword.equals("Convoke") || keyword.equals("Dethrone") || keyword.equals("Fear")
                         || keyword.equals("Melee") || keyword.equals("Improvise") || keyword.equals("Shroud")
                         || keyword.equals("Banding") || keyword.equals("Intimidate") || keyword.equals("Evolve")
                         || keyword.equals("Exalted") || keyword.equals("Extort") || keyword.equals("Flanking")
                         || keyword.equals("Horsemanship") || keyword.equals("Infect") || keyword.equals("Persist")
                         || keyword.equals("Phasing") || keyword.equals("Shadow") || keyword.equals("Skulk")
                         || keyword.equals("Undying") || keyword.equals("Wither") || keyword.equals("Bargain")
                         || keyword.equals("Mentor") || keyword.equals("Training")) {
                    if (sb.length() != 0) {
                        sb.append("\r\n");
                    }
                    sb.append(keyword);
                    if (!printedKW.contains(keyword)) {
                        sb.append(" (").append(inst.getReminderText()).append(")");
                        printedKW.add(keyword);
                    }
                } else if (keyword.equals("Cascade")) { // this could become a list for easy keywords that stack
                    if (printedKW.contains(keyword)) {
                        continue;
                    }
                    if (sb.length() != 0) {
                        sb.append("\r\n");
                    }

                    StringBuilder descStr = new StringBuilder(keyword);
                    int times = 0;
                    for (KeywordInterface keyw : keywords) {
                        String kw = keyw.getOriginal();
                        if (kw.equals(keyword)) {
                            descStr.append(times == 0 ? "" : ", " + StringUtils.uncapitalize(keyword));
                            times++;
                        }
                    }
                    sb.append(descStr).append(" ").append(" (").append(inst.getReminderText()).append(")");
                    printedKW.add(keyword);
                } else if (keyword.startsWith("Offering")) {
                    String type = keyword.split(":")[1];
                    if (sb.length() != 0) {
                        sb.append("\r\n");
                    }
                    sbLong.append(type).append(" offering");
                    sbLong.append(" (").append(inst.getReminderText()).append(")");
                } else if (keyword.startsWith("Equip") || keyword.startsWith("Fortify")
                        || keyword.startsWith("Unearth") || keyword.startsWith("Scavenge")
                        || keyword.startsWith("Spectacle") || keyword.startsWith("Evoke")
                        || keyword.startsWith("Bestow") || keyword.startsWith("Surge")
                        || keyword.startsWith("Transmute") || keyword.startsWith("Suspend")
                        || keyword.startsWith("Dash") || keyword.startsWith("Disturb")
                        || keyword.equals("Undaunted")
                        || keyword.startsWith("Cycling") || keyword.startsWith("TypeCycling")
                        || keyword.startsWith("Embalm") || keyword.equals("Prowess")
                        || keyword.startsWith("Strive") || keyword.startsWith("Escalate")
                        || keyword.startsWith("Eternalize") || keyword.startsWith("Reinforce") || keyword.startsWith("Outlast")
                        || keyword.startsWith("Champion") || keyword.startsWith("Freerunning") || keyword.startsWith("Prowl")
                        || keyword.startsWith("Amplify") || keyword.startsWith("Ninjutsu") || keyword.startsWith("Chapter")
                        || keyword.startsWith("Transfigure") || keyword.startsWith("Aura swap") || keyword.startsWith("ETBReplacement")
                        || keyword.startsWith("Encore") || keyword.startsWith("Mutate") || keyword.startsWith("Dungeon")
                        || keyword.startsWith("Class") || keyword.startsWith("Blitz") || keyword.startsWith("Web-slinging")
                        || keyword.startsWith("Specialize") || keyword.equals("Ravenous") || keyword.startsWith("Firebending")
                        || keyword.equals("For Mirrodin") || keyword.equals("Job select") || keyword.startsWith("Craft")
                        || keyword.startsWith("Landwalk") || keyword.startsWith("Visit") || keyword.startsWith("Mobilize")
                        || keyword.startsWith("Station") || keyword.startsWith("Warp") || keyword.startsWith("Devour")
                        || keyword.startsWith("Affinity")) {
                    // keyword parsing takes care of adding a proper description
                } else if (keyword.equals("Read ahead")) {
                    sb.append(Localizer.getInstance().getMessage("lblReadAhead")).append(" (").append(Localizer.getInstance().getMessage("lblReadAheadDesc"));
                    sb.append(" ").append(Localizer.getInstance().getMessage("lblSagaFooter")).append(" ").append(TextUtil.toRoman(getFinalChapterNr())).append(".");
                    sb.append(")").append("\r\n\r\n");
                } else if (keyword.startsWith("Backup")) {
                    if (printedKW.contains("Backup")) {
                        continue;
                    }
                    boolean plural = false;

                    StringBuilder descStr = new StringBuilder("Backup ");
                    int times = 0;
                    for (KeywordInterface keyw : keywords) {
                        String kw = keyw.getOriginal();
                        if (kw.startsWith("Backup")) {
                            final String[] k = keyword.split(":");
                            String magnitude = k[1];
                            if (times == 0 && k[2].endsWith("s")) {
                                plural = true;
                            }
                            descStr.append(times == 0 ? magnitude : ", backup " + magnitude);
                            times++;
                        }
                    }
                    sb.append(descStr).append(" ").append(" (");
                    String remStr = inst.getReminderText();
                    if (plural) {
                        remStr = remStr.replace("ability", "abilities");
                    }
                    sb.append(remStr).append(times > 1 ? " Each backup ability triggers separately." : "").append(")");
                    printedKW.add("Backup");
                } else if (keyword.startsWith("MayEffectFromOpening")) {
                    final String[] k = keyword.split(":");
                    // need to get SpellDescription from Svar
                    String desc = AbilityFactory.getMapParams(getSVar(k[1])).get("SpellDescription");
                    sbLong.append(desc);
                } else if (keyword.endsWith(".")) {
                    sbLong.append(keyword).append("\r\n");
                } else {
                    if (keyword.contains("Strike")) {
                        keyword = keyword.replace("Strike", "strike");
                    }
                    sb.append(i !=0 && sb.length() !=0 ? ", " : "");
                    sb.append(i > 0 && sb.length() !=0 ? StringUtils.uncapitalize(keyword) : keyword);
                }
                if (sbLong.length() > 0) {
                    sbLong.append("\r\n");
                }

                if (keyword.equals("Flash") || keyword.startsWith("Backup")) {
                    sb.append("\r\n\r\n");
                    i = 0;
                } else {
                    i++;
                }
            } catch (Exception e) {
                String msg = "Card:keywordToText: crash in Keyword parsing";

                Breadcrumb bread = new Breadcrumb(msg);
                bread.setData("Card", this.getName());
                bread.setData("Keyword", keyword);
                Sentry.addBreadcrumb(bread);

                throw new RuntimeException("Error in Card " + this.getName() + " with Keyword " + keyword, e);
            }
        }
        if (sb.length() > 0) {
            sb.append("\r\n");
            if (sbLong.length() > 0) {
                sb.append("\r\n");
            }
        }
        if (sbLong.length() > 0) {
            sbLong.append("\r\n");
        }
        sb.append(sbLong);
        return CardTranslation.translateMultipleDescriptionText(sb.toString(), this);
    }

    private String kickerDesc(String keyword, String remText) {
        final StringBuilder sbx = new StringBuilder();
        final String[] n = keyword.split(":");
        final Cost cost = new Cost(n[1], false);
        final String costStr = cost.toSimpleString();
        final boolean manaOnly = cost.isOnlyManaCost();
        sbx.append("Kicker").append(manaOnly ? " " + costStr : "—" + costStr + ".");
        if (Lists.newArrayList(n).size() > 2) {
            sbx.append(" and/or ");
            final Cost cost2 = new Cost(n[2], false);
            sbx.append(cost2.toSimpleString());
        }
        if (!manaOnly) {
            if (cost.hasNoManaCost()) {
                remText = remText.replaceFirst(" pay an additional", "");
                remText = remText.replace(remText.charAt(8), Character.toLowerCase(remText.charAt(8)));
            } else {
                remText = remText.replaceFirst(" an additional", "");
                char c = remText.charAt(remText.indexOf(",") + 2);
                remText = remText.replace(c, Character.toLowerCase(c));
                remText = remText.replaceFirst(", ", " and ");
            }
            remText = remText.replaceFirst("as", "in addition to any other costs as");
            if (remText.contains(" tap ")) {
                if (remText.contains("tap a")) {
                    String noun = remText.substring(remText.indexOf("untapped") + 9, remText.indexOf(" in "));
                    remText = remText.replace(remText.substring(12, remText.indexOf(" in ")),
                            Lang.nounWithNumeralExceptOne(1, noun) + " ");
                } else {
                    remText = remText.replaceFirst(" untapped ", "");
                }
            }
        }
        sbx.append(" (").append(remText).append(")\r\n");
        return sbx.toString();
    }

    // get the text of the abilities of a card
    public String getAbilityText() {
        return getAbilityText(currentState);
    }
    public String getAbilityText(final CardState state) {
        final String linebreak = "\r\n\r\n";
        boolean useGrayTag = true;
        if (getGame() != null) {
            useGrayTag = game.getRules().useGrayText();
        }
        final String grayTag = useGrayTag ? "<span style=\"color:gray;\">" : "";
        final String endTag = useGrayTag ? "</span>" : "";
        final CardTypeView type = state.getType();

        final StringBuilder sb = new StringBuilder();

        if (plotted) sb.append("Plotted\r\n");

        if (type.isInstant() || type.isSorcery()) {
            sb.append(abilityTextInstantSorcery(state));

            if (haunting != null) {
                sb.append("Haunting: ").append(haunting);
                sb.append("\r\n");
            }

            String result = sb.toString();
            while (result.endsWith("\r\n")) {
                result = result.substring(0, result.length() - 2);
            }
            return TextUtil.fastReplace(result, "CARDNAME", CardTranslation.getTranslatedName(state.getName()));
        }

        if (type.hasSubtype("Class")) {
            sb.append("(Gain the next level as a sorcery to add its ability.)").append(linebreak);
        }

        if (state.getStateName().equals(CardStateName.Backside) && state.getCard().isTransformable() &&
                state.getView().getOracleText().startsWith("(Transforms")) {
            sb.append("(").append(Localizer.getInstance().getMessage("lblTransformsFrom",
                    CardTranslation.getTranslatedName(state.getCard().getState(CardStateName.Original).getName())));
            sb.append(")").append(linebreak);
        }

        // Check if the saga card does not have the keyword Read ahead
        if (type.hasSubtype("Saga") && !state.hasKeyword(Keyword.READ_AHEAD) && state.getFinalChapterNr() > 0) {
            sb.append("(").append(Localizer.getInstance().getMessage("lblSagaHeader"));
            if (!state.getCard().isTransformable()) {
                sb.append(" ").append(Localizer.getInstance().getMessage("lblSagaFooter")).append(" ").append(TextUtil.toRoman(state.getFinalChapterNr())).append(".");
            }
            sb.append(")").append(linebreak);
        }

        // add As an additional cost to Permanent spells
        SpellAbility first = state.getFirstAbility();
        if (first != null && type.isPermanent()) {
            if (first.isSpell()) {
                Cost cost = first.getPayCosts();
                if (cost != null && !cost.isOnlyManaCost()) {
                    String additionalDesc = "";
                    if (first.hasParam("AdditionalDesc")) {
                        additionalDesc = first.getParam("AdditionalDesc");
                    }
                    sb.append(cost.toString().replace("\n", "")).append(" ").append(additionalDesc);
                    sb.append(linebreak);
                }
            }
        }

        if (monstrous) {
            sb.append("Monstrous\r\n");
        }
        if (harnessed) {
            sb.append("Harnessed\r\n");
        }
        if (renowned) {
            sb.append("Renowned\r\n");
        }
        if (solved) {
            sb.append("Solved\r\n");
        }
        if (saddled) {
            sb.append("Saddled\r\n");
        }
        if (isSuspected()) {
            sb.append("Suspected\r\n");
        }
        if (isManifested()) {
            sb.append("Manifested\r\n");
        }
        if (isCloaked()) {
            sb.append("Cloaked\r\n");
        }
        if (isPrepared()) {
            sb.append("Prepared\r\n");
        }
        String keywordText = keywordsToText(getUnhiddenKeywords(state).getValues());
        sb.append(keywordText).append(keywordText.length() > 0 ? linebreak : "");

        // Process replacement effects first so that "enters the battlefield tapped"
        // and "as ~ enters the battlefield, choose...", etc can be printed
        // here. The rest will be printed later.
        StringBuilder replacementEffects = new StringBuilder();
        for (final ReplacementEffect replacementEffect : state.getReplacementEffects()) {
            if (!replacementEffect.isSecondary() && !replacementEffect.isClassAbility()) {
                String text = replacementEffect.getDescription();
                // Get original description since text might be translated
                if (replacementEffect.hasParam("Description") &&
                        replacementEffect.getParam("Description").contains("enters")) {
                    sb.append(text).append(linebreak);
                } else {
                    replacementEffects.append(text).append(linebreak);
                }
            }
        }

        if (this.getRules() != null && state.getStateName().equals(CardStateName.Original)) {
            // try to look which what card this card can be meld to
            // only show this info if this card does not has the meld Effect itself

            boolean hasMeldEffect = hasSVar("Meld")
                    || state.getNonManaAbilities().anyMatch(SpellAbilityPredicates.isApi(ApiType.Meld));
            String meld = this.getRules().getMeldWith();
            if (meld != "" && !hasMeldEffect) {
                sb.append("\r\n");
                sb.append("(Melds with ").append(meld).append(".)");
                sb.append("\r\n");
            }
        }

        // Give spellText line breaks for easier reading
        sb.append(text.replaceAll("\\\\r\\\\n", "\r\n"));
        sb.append(linebreak);

        // Triggered abilities
        for (final Trigger trig : state.getTriggers()) {
            if (!trig.isSecondary() && !trig.isClassAbility()) {
                boolean disabled;
                // Disable text of other rooms
                if (type.isDungeon()) {
                    disabled = !trig.getOverridingAbility().getParam("RoomName").equals(getCurrentRoom());
                } else {
                    disabled = getGame() != null && !trig.requirementsCheck(getGame());
                }
                String trigStr = trig.replaceAbilityText(trig.toString(), state);
                if (disabled) sb.append(grayTag);
                sb.append(trigStr.replaceAll("\\\\r\\\\n", "\r\n"));
                if (disabled) sb.append(endTag);
                sb.append(linebreak);
            }
        }

        sb.append(replacementEffects);

        for (final StaticAbility stAb : state.getStaticAbilities()) {
            if (!stAb.isSecondary() && !stAb.isClassAbility()) {
                final String stAbD = stAb.toString();
                if (!stAbD.isEmpty()) {
                    boolean disabled = getGame() != null && getController() != null && game.getAge() != GameStage.Play && !stAb.checkConditions();
                    if (disabled) sb.append(grayTag);
                    sb.append(stAbD);
                    if (disabled) sb.append(endTag);
                    sb.append(linebreak);
                }
            }
        }

        final List<String> addedManaStrings = Lists.newArrayList();

        for (final SpellAbility sa : state.getSpellAbilities()) {
            // This code block is not shared by instants or sorceries. We don't need to check for permanence.
            if (sa == null || sa.isSecondary() || sa.isClassAbility()) {
                continue;
            }

            // should not print Spelldescription for Morph
            if (sa.isCastFaceDown()) {
                continue;
            }

            String sAbility = formatSpellAbility(sa);

            // add Adventure to AbilityText
            if (sa.isAdventure() && state.getStateName().equals(CardStateName.Original)) {
                StringBuilder sbSA = new StringBuilder();
                sbSA.append(Localizer.getInstance().getMessage("lblAdventure"));
                sbSA.append(" — ").append(CardTranslation.getTranslatedName(getState(CardStateName.Secondary)));
                sbSA.append(" ").append(sa.getPayCosts().toSimpleString());
                sbSA.append(": ");
                sbSA.append(sAbility);
                sAbility = sbSA.toString();
            } else if (sa.isOmen() && state.getStateName().equals(CardStateName.Original)) {
                StringBuilder sbSA = new StringBuilder();
                sbSA.append(Localizer.getInstance().getMessage("lblOmen"));
                sbSA.append(" — ").append(CardTranslation.getTranslatedName(getState(CardStateName.Secondary)));
                sbSA.append(" ").append(sa.getPayCosts().toSimpleString());
                sbSA.append(": ");
                sbSA.append(sAbility);
                sAbility = sbSA.toString();
            } else if (sa.isSpell() && sa.isBasicSpell()) {
                continue;
            } else if (sa.hasParam("DescriptionFromChosenName") && !getNamedCard().isEmpty()) {
                String name = getNamedCard();
                ICardFace namedFace = StaticData.instance().getCommonCards().getFaceByName(name);
                StringBuilder sbSA = new StringBuilder(sAbility);
                sbSA.append(linebreak);
                sbSA.append(Localizer.getInstance().getMessage("lblSpell"));
                sbSA.append(" — ");
                if(!namedFace.getManaCost().isNoCost()) {
                    sbSA.append(namedFace.getManaCost().getSimpleString()).append(": ");
                }
                sbSA.append(namedFace.getName()).append("\r\n");
                sbSA.append(namedFace.getType()).append("\r\n");
                sbSA.append(namedFace.getOracleText().replaceAll("\\\\n", "\r\n"));
                sbSA.append(linebreak);
                sAbility = sbSA.toString();
            }

            if (sa.getManaPart() != null) {
                if (addedManaStrings.contains(sAbility)) {
                    continue;
                }
                addedManaStrings.add(sAbility);
            }

            boolean alwaysShow = false;
            if (!sa.isIntrinsic()) alwaysShow = true; // allows added abilities to show on face-down stuff (e.g. Morph,Cloaked)
            if (!sAbility.endsWith(state.getName() + "\r\n") || alwaysShow) {
                sb.append(sAbility);
                sb.append("\r\n");
            }
        }

        // CantBlockBy static abilities
        if (game != null && isCreature() && isInPlay()) {
            // AZ BRIDGE PATCH: only the cards carrying statics; one with none contributes nothing
            for (final Card ca : game.azStaticSourceCarriers(StaticAbilityMode.CantBlockBy, StaticAbilityMode.MinMaxBlocker)) {
                if (equals(ca)) {
                    continue;
                }
                for (final StaticAbility stAb : ca.getStaticAbilities()) {
                    if (!stAb.checkConditions()) {
                        continue;
                    }

                    boolean found = false;
                    if (stAb.checkMode(StaticAbilityMode.CantBlockBy)) {
                        if (!stAb.hasParam("ValidAttacker") || (stAb.hasParam("ValidBlocker") && stAb.getParam("ValidBlocker").equals("Creature.Self"))) {
                            continue;
                        }
                        if (stAb.matchesValidParam("ValidAttacker", this)) {
                            found = true;
                        }
                    } else if (stAb.checkMode(StaticAbilityMode.MinMaxBlocker)) {
                        if (stAb.matchesValidParam("ValidCard", this)) {
                            found = true;
                        }
                    }

                    if (found) {
                        final Card host = stAb.getHostCard();

                        String currentName = host.getName();
                        String desc = TextUtil.fastReplace(stAb.toString(), "CARDNAME", currentName);
                        desc = TextUtil.fastReplace(desc, "NICKNAME", Lang.getInstance().getNickName(currentName));
                        if (host.getEffectSource() != null) {
                            desc = TextUtil.fastReplace(desc, "EFFECTSOURCE", host.getEffectSource().getName());
                        }
                        sb.append(desc);
                        sb.append(linebreak);
                    }
                }
            }
        }

        // Class Abilities
        if (isClassCard()) {
            sb.append(linebreak);
            // Currently the maximum levels of all Class cards are all 3
            for (int level = 1; level <= 3; ++level) {
                boolean disabled = level > getClassLevel() && isInPlay();
                // Class second part is a static ability that grants the other abilities
                for (final StaticAbility st : state.getStaticAbilities()) {
                    if (st.isClassLevelNAbility(level) && !st.isSecondary()) {
                        if (disabled) sb.append(grayTag);
                        sb.append(st.toString());
                        if (disabled) sb.append(endTag);
                        sb.append(linebreak);
                    }
                }
                // Currently all activated abilities on Class cards are level up abilities
                for (final SpellAbility sa : state.getSpellAbilities()) {
                    if (sa.isClassLevelNAbility(level) && !sa.isSecondary()) {
                        sb.append(sa.toString()).append(linebreak);
                    }
                }
            }
        }

        // NOTE:
        if (sb.toString().contains(" (NOTE: ")) {
            sb.insert(sb.indexOf("(NOTE: "), "\r\n");
        }
        if (sb.toString().contains("(NOTE: ") && sb.toString().contains(".) ")) {
            sb.insert(sb.indexOf(".) ") + 3, "\r\n");
        }

        if (isGoaded()) {
            sb.append("is goaded by: ").append(Lang.joinHomogenous(getGoaded()));
            sb.append("\r\n");
        }

        if (hasState(CardStateName.PreparedSpell) && state.getStateName().equals(CardStateName.Original)) {
            CardState prepState = getState(CardStateName.PreparedSpell);
            SpellAbility prepSA = prepState.getFirstSpellAbility();
            if (prepSA != null) {
                sb.append(Localizer.getInstance().getMessage("lblPrepared"));
                sb.append(" — ").append(CardTranslation.getTranslatedName(prepState));
                sb.append(" ").append(prepSA.getPayCosts().toSimpleString());
                sb.append(": ");
                sb.append(prepSA);
            }
        }

        // replace triple line feeds with double line feeds
        final String s = "\r\n\r\n\r\n";
        int start = sb.lastIndexOf(s);
        while (start != -1) {
            sb.replace(start, start + 4, "\r\n");
            start = sb.lastIndexOf(s);
        }

        String desc = TextUtil.fastReplace(sb.toString(), "CARDNAME", CardTranslation.getTranslatedName(state.getName()));
        if (getEffectSource() != null) {
            desc = TextUtil.fastReplace(desc, "EFFECTSOURCE", getEffectSource().getName());
        }

        // Ensure no more escaped linebreak are present
        desc = desc.replace("\\r", "\r")
            .replace("\\n", "\n");

        return desc.trim();
    }

    private StringBuilder abilityTextInstantSorcery(CardState state) {
        final StringBuilder sb = new StringBuilder();

        // Give spellText line breaks for easier reading
        String spellText = text.replaceAll("\\\\r\\\\n", "\r\n");
        sb.append(spellText);

        // NOTE:
        if (spellText.contains(" (NOTE: ")) {
            sb.insert(sb.indexOf("(NOTE: "), "\r\n");
        }
        if (spellText.contains("(NOTE: ") && spellText.endsWith(".)") && !spellText.endsWith("\r\n")) {
            sb.append("\r\n");
        }

        final StringBuilder sbSpell = new StringBuilder();

        // SpellAbilities should be displayed after Keywords
        for (final SpellAbility element : state.getSpellAbilities()) {
            if (!element.isSecondary()) {
                sbSpell.append(formatSpellAbility(element));
            }
        }
        final String strSpell = sbSpell.toString();

        final StringBuilder sbBefore = new StringBuilder();
        final StringBuilder sbAfter = new StringBuilder();

        for (final KeywordInterface inst : getKeywords(state)) {
            final String keyword = inst.getOriginal();

            try {
                if (keyword.equals("Ascend")  || keyword.equals("Changeling")
                        || keyword.equals("Aftermath") || keyword.equals("Wither")
                        || keyword.equals("Convoke") || keyword.equals("Delve")
                        || keyword.equals("Improvise") || keyword.equals("Retrace")
                        || keyword.equals("Undaunted") || keyword.equals("Cascade")
                        || keyword.equals("Devoid") ||  keyword.equals("Lifelink")
                        || keyword.equals("Bargain") || keyword.equals("Spree")
                        || keyword.equals("Tiered") || keyword.equals("Split second")) {
                    sbBefore.append(keyword).append(" (").append(inst.getReminderText()).append(")");
                    sbBefore.append("\r\n\r\n");
                } else if (keyword.equals("Conspire") || keyword.equals("Epic")
                        || keyword.equals("Suspend") || keyword.equals("Jump-start")
                        || keyword.equals("Fuse") || keyword.equals("Paradigm")) {
                    sbAfter.append(keyword).append(" (").append(inst.getReminderText()).append(")");
                    sbAfter.append("\r\n");
                } else if (keyword.startsWith("Casualty")) {
                    final String[] k = keyword.split(":");
                    sbBefore.append("Casualty ").append(k[1]);
                    if (k.length >= 4) {
                        sbBefore.append(". ").append(k[3]);
                    }
                    sbBefore.append(" (").append(inst.getReminderText()).append(")").append("\r\n\r\n");
                } else if (keyword.startsWith("Dredge") || keyword.startsWith("Ripple")) {
                    sbAfter.append(TextUtil.fastReplace(keyword, ":", " "));
                    sbAfter.append(" (").append(inst.getReminderText()).append(")").append("\r\n");
                } else if (keyword.startsWith("Starting intensity")) {
                    sbAfter.append(TextUtil.fastReplace(keyword, ":", " ")).append("\r\n");
                } else if (keyword.startsWith("Escalate") || keyword.startsWith("Buyback")
                        || keyword.startsWith("Freerunning") || keyword.startsWith("Prowl")
                        || keyword.startsWith("Sneak") || keyword.startsWith("Cleave")) {
                    sbBefore.append(inst.getTitle()).append(" (").append(inst.getReminderText()).append(")");
                    sbBefore.append("\r\n");
                } else if (keyword.startsWith("Multikicker")) {
                    final String[] n = keyword.split(":");
                    final Cost cost = new Cost(n[1], false);
                    sbBefore.append("Multikicker ").append(cost.toSimpleString()).append(" (").append(inst.getReminderText()).append(")").append("\r\n");
                } else if (keyword.startsWith("Kicker")) {
                    sbBefore.append(kickerDesc(keyword, inst.getReminderText())).append("\r\n");
                } else if (keyword.startsWith("AlternateAdditionalCost")) {
                    final String[] costs = keyword.split(":", 2)[1].split(":");
                    sbBefore.append("As an additional cost to cast this spell, ");
                    for (int n = 0; n < costs.length; n++) {
                        final Cost cost = new Cost(costs[n], false);
                        if (cost.isOnlyManaCost()) {
                            sbBefore.append(" pay ");
                        }
                        sbBefore.append(StringUtils.uncapitalize(cost.toSimpleString()));
                        sbBefore.append(n + 1 == costs.length ? ".\r\n\r\n" : n + 2 == costs.length && costs.length > 2
                                ? ", or " : n + 2 == costs.length ? " or " : ", ");
                    }
                } else if (keyword.startsWith("MayFlash")) {
                    // Pseudo keywords, only print Reminder
                    sbBefore.append(inst.getReminderText());
                    sbBefore.append("\r\n");
                } else if (keyword.startsWith("Entwine") || keyword.startsWith("Madness")
                        || keyword.startsWith("Miracle") || keyword.startsWith("Recover")
                        || keyword.startsWith("Escape") || keyword.startsWith("Foretell:")
                        || keyword.startsWith("Disturb") || keyword.startsWith("Overload")
                        || keyword.startsWith("Plot") || keyword.startsWith("Mayhem")
                        || keyword.startsWith("Splice")) {
                    sbAfter.append(inst.getTitle()).append(" (").append(inst.getReminderText()).append(")");
                    sbAfter.append("\r\n");
                } else if (keyword.equals("Gift")) {
                    sbBefore.append(keyword);
                    if (state.getFirstAbility().hasAdditionalAbility("GiftAbility")) {
                        sbBefore.append(" ").append(state.getFirstAbility().getAdditionalAbility("GiftAbility").getParam("GiftDescription"));
                    }
                    sbBefore.append("\r\n");
                } else if (keyword.equals("Remove CARDNAME from your deck before playing if you're not playing for ante.")) {
                    sbBefore.append(keyword);
                    sbBefore.append("\r\n");
                } else if (keyword.startsWith("Haunt")) {
                    sbAfter.append("Haunt (");
                    sbAfter.append("When this spell card is put into a graveyard after resolving, ");
                    sbAfter.append("exile it haunting target creature.");
                    sbAfter.append(")");
                    sbAfter.append("\r\n");
                } else if (keyword.equals("Storm")) {
                    sbAfter.append("Storm (");
                    sbAfter.append("When you cast this spell, copy it for each spell cast before it this turn.");

                    if (strSpell.contains("Target") || strSpell.contains("target")) {
                        sbAfter.append(" You may choose new targets for the copies.");
                    }

                    sbAfter.append(")");
                    sbAfter.append("\r\n");
                } else if (keyword.startsWith("Replicate")) {
                    final String[] n = keyword.split(":");
                    final Cost cost = new Cost(n[1], false);
                    sbBefore.append("Replicate ").append(cost.toSimpleString());
                    sbBefore.append(" (When you cast this spell, copy it for each time you paid its replicate cost.");
                    if (strSpell.contains("Target") || strSpell.contains("target")) {
                        sbBefore.append(" You may choose new targets for the copies.");
                    }
                    sbBefore.append(")\r\n");
                } else if (keyword.equals("Assist")) {
                    sbBefore.append(keyword).append(" (").
                    append(String.format(inst.getReminderText(), "{" + getManaCost().getGenericCost() + "}"))
                    .append(")");
                    sbBefore.append("\r\n\r\n");
                } else if (keyword.startsWith("DeckLimit")) {
                    final String[] k = keyword.split(":");
                    sbBefore.append(k[2]).append("\r\n");
                }
            } catch (Exception e) {
                String msg = "Card:abilityTextInstantSorcery: crash in Keyword parsing";

                Breadcrumb bread = new Breadcrumb(msg);
                bread.setData("Card", this.getName());
                bread.setData("Keyword", keyword);
                Sentry.addBreadcrumb(bread);

                throw new RuntimeException("Error in Card " + this.getName() + " with Keyword " + keyword, e);
            }
        }

        sb.append(CardTranslation.translateMultipleDescriptionText(sbBefore.toString(), state));

        // add Spells there to main StringBuilder
        sb.append(strSpell);

        for (final Trigger trig : state.getTriggers()) {
            if (!trig.isSecondary()) {
                sb.append(trig.replaceAbilityText(trig.toString(), state)).append("\r\n");
            }
        }

        for (final ReplacementEffect replacementEffect : state.getReplacementEffects()) {
            if (!replacementEffect.isSecondary()) {
                sb.append(replacementEffect.getDescription()).append("\r\n");
            }
        }

        for (final StaticAbility stAb : state.getStaticAbilities()) {
            if (!stAb.isSecondary()) {
                final String stAbD = stAb.toString();
                if (!stAbD.isEmpty()) {
                    sb.append(stAbD).append("\r\n");
                }
            }
        }

        sb.append(CardTranslation.translateMultipleDescriptionText(sbAfter.toString(), state));
        return sb;
    }

    private String formatSpellAbility(final SpellAbility sa) {
        final StringBuilder sb = new StringBuilder();
        sb.append(sa.toString()).append("\r\n\r\n");
        return sb.toString();
    }

    public final boolean canProduceColorMana(final Set<String> colors) {
        for (final SpellAbility mana : getManaAbilities()) {
            for (String s : colors) {
                if (mana.getApi() == ApiType.ManaReflected) {
                    if (CardUtil.getReflectableManaColors(mana).contains(s)) {
                        return true;
                    }
                } else if (mana.canProduce(MagicColor.toShortString(s))) {
                    return true;
                }
            }
        }
        return false;
    }

    public final boolean canProduceSameManaTypeWith(final Card c) {
        if (getManaAbilities().isEmpty()) {
            return false;
        }
        Set<String> colors = new HashSet<>();
        for (final SpellAbility ab : c.getManaAbilities()) {
            if (ab.getApi() == ApiType.ManaReflected) {
                colors.addAll(CardUtil.getReflectableManaColors(ab));
            } else {
                colors = CardUtil.canProduce(6, ab, colors);
            }
        }
        return canProduceColorMana(colors);
    }

    public final int getMaxManaProduced() {
        int max_produced = 0;
        for (SpellAbility m: getManaAbilities()) {
            m.setActivatingPlayer(getController());
            int mana_cost = m.getPayCosts().getTotalMana().getCMC();
            max_produced = max(max_produced, m.amountOfManaGenerated(true) - mana_cost);
        }
        return max_produced;
    }

    public final SpellAbility getFirstSpellAbility() {
        return Iterables.getFirst(currentState.getNonManaAbilities(), null);
    }

    public final SpellPermanent getSpellPermanent() {
        for (final SpellAbility sa : currentState.getNonManaAbilities()) {
            if (sa instanceof SpellPermanent) {
                return (SpellPermanent) sa;
            }
        }
        return null;
    }

    public final void addSpellAbility(final SpellAbility a) {
        addSpellAbility(a, true);
    }
    public final void addSpellAbility(final SpellAbility a, final boolean updateView) {
        a.setHostCard(this);
        if (currentState.addSpellAbility(a) && updateView) {
            currentState.getView().updateAbilityText(this, currentState);
        }
    }

    public final FCollectionView<SpellAbility> getSpellAbilities() {
        return currentState.getSpellAbilities();
    }
    public final FCollectionView<SpellAbility> getManaAbilities() {
        return currentState.getManaAbilities();
    }
    public final FCollectionView<SpellAbility> getNonManaAbilities() {
        return currentState.getNonManaAbilities();
    }

    public final boolean hasSpellAbility(final SpellAbility sa) {
        return currentState.hasSpellAbility(sa);
    }

    public final boolean hasSpellAbility(final int id) {
        return currentState.hasSpellAbility(id);
    }

    public boolean hasRemoveIntrinsic() {
        if (changedCardTypes().isEmpty()) {
            return false;
        }
        // only Layer 4 are affected, and it's never intrinsic
        return changedCardTypes().values().stream().anyMatch(ICardChangedType::isRemoveLandTypes);
    }

    public boolean hasNoAbilities() {
        if (!getUnhiddenKeywords().isEmpty()) {
            return false;
        }
        if (!getStaticAbilities().isEmpty()) {
            return false;
        }
        if (!currentState.getReplacementEffects(false).isEmpty()) {
            return false;
        }
        if (!getTriggers().isEmpty()) {
            return false;
        }
        for (SpellAbility sa : getSpellAbilities()) {
            // morph up and disguise up are not part of the card
            if (sa.isMorphUp() || sa.isDisguiseUp()) {
                continue;
            }
            // while Adventure and Omen are part of Secondary
            if ((sa.isAdventure() || sa.isOmen()) && !getCurrentStateName().equals(sa.getCardStateName())) {
                continue;
            }
            if (sa.isLandAbility()) {
                continue;
            }
            if (!(sa instanceof SpellPermanent && sa.isBasicSpell())) {
                return false;
            }
        }
        return true;
    }

    // AZ BRIDGE PATCH: trait generation. ------------------------------------------------------------
    /*
     * *** A GENERATION MAINTAINED AT MUTATION, NOT A FINGERPRINT RECOMPUTED AT READ. ***
     * getStaticAbilities is called very often per game. Keying its cache on a hash recomputed per call --
     * a zone lookup plus six table walks, and TreeBasedTable.cellSet() allocates cells -- cost real
     * CPU on the HIT path alone and multiplied GC, nearly what the rebuild it replaced cost.
     * So every layer table that grants traits, keywords or types is wrapped where its accessor
     * lazily creates it, and the wrapper bumps the trait generation (azGen) on put/remove/clear/putAll. Every
     * mutation goes through those accessors (the only direct field writes are the lazy creations
     * themselves), so a change cannot slip past; a remove that removes nothing still bumps, which
     * only costs a miss. The caches' audits (-Daz.staticcacheaudit, -Daz.abilitycacheaudit) rebuild
     * every hit and would show any mutation this does not see.
     */

    /**
     * a carried copy: what a static wrote on this card under its live id moves to the copy static's
     * id, and the abilities it granted name the copy static as their grantor, so the copy's own removal of the static
     * (by timestamp and id) finds them. Only the tables the copier carries; only the static's own column.
     */
    public void azRekeyStatic(final long fromId, final StaticAbility to) {
        final long toId = to.getId();
        azRekey(hiddenExtrinsicKeywords, fromId, toId);
        azRekey(changedCardTypesByText, fromId, toId);
        azRekey(changedCardTypesCharacterDefining, fromId, toId);
        azRekey(changedCardTypes, fromId, toId);
        azRekey(changedCardNames, fromId, toId);
        azRekey(changedCardKeywordsByText, fromId, toId);
        azRekey(changedCardKeywords, fromId, toId);
        azRekey(changedCardTraitsByText, fromId, toId);
        azRekey(changedCardTraits, fromId, toId);
        azRekey(changedCardColorsCharacterDefining, fromId, toId);
        azRekey(changedCardColors, fromId, toId);
        if (azHasColumn(newPTCharacterDefining, fromId)) {
            newPTCharacterDefining = azPtW(newPTCharacterDefining);
            azRekey(newPTCharacterDefining, fromId, toId);
        }
        if (azHasColumn(newPT, fromId)) {
            newPT = azPtW(newPT);
            azRekey(newPT, fromId, toId);
        }
        if (azHasColumn(boostPT, fromId)) {
            boostPT = azPtW(boostPT);
            azRekey(boostPT, fromId, toId);
        }
        for (final Table<Long, Long, ? extends Object> t : java.util.Arrays.<Table<Long, Long, ? extends Object>>asList(
                changedCardTraits, changedCardTraitsByText)) {
            if (t == null || !t.containsColumn(toId)) {
                continue;
            }
            for (final Object v : t.column(toId).values()) {
                if (v instanceof CardTraitChanges ctc) {
                    for (final SpellAbility sa : ctc.getAbilities()) {
                        if (sa.getGrantorStatic() != null && sa.getGrantorStatic().getId() == fromId) {
                            sa.setGrantorStatic(to);
                        }
                    }
                }
            }
        }
    }

    /**
     * a GameSnapshot copy: what one static wrote on {@code from} (its live id's column, in each table
     * a static writes) is copied onto this card under the copy static's id, hosted values copied onto this card (as
     * copyFrom copies them) and granted abilities naming the copy static. Nothing else of {@code from}'s tables.
     */
    public void azCopyStaticColumn(final Card from, final long fromId, final StaticAbility to) {
        azCopyStaticColumn(from, null, fromId, to, 0L, null);
    }

    /**
     * As above, and (when {@code fromSt} is given) what else the static wrote on {@code from}: its may-play option (keyed
     * by the static, re-made for the copy static and the copy's player), the may-look entry of its effect's timestamp
     * {@code ts} (the copy's players), and its SVar column. {@code players} maps a live player to the copy's.
     */
    public void azCopyStaticColumn(final Card from, final StaticAbility fromSt, final long fromId, final StaticAbility to,
                                   final long ts, final java.util.function.Function<Player, Player> players) {
        final long toId = to.getId();
        if (fromSt != null) {
            azCopyCol(from.changedSVars, changedSVars(), fromId, toId);
            final CardPlayOption o = from.mayPlay.get(fromSt);
            if (o != null) {
                setMayPlay(players.apply(o.getPlayer()), o.getPayManaCost() == CardPlayOption.PayManaCost.NO, o.getAltManaCost(),
                        o.isWithFlash(), o.grantsZonePermissions(), to);
            }
            final PlayerCollection look = from.mayLook == null ? null : from.mayLook.get(ts);
            if (look != null) {
                final PlayerCollection mapped = new PlayerCollection();
                for (final Player p : look) {
                    mapped.add(players.apply(p));
                }
                addMayLookAt(ts, mapped);
            }
            final Integer more = from.canBlockAdditional.get(ts);
            if (more != null) {
                addCanBlockAdditional(more, ts);
            }
            if (from.canBlockAny.contains(ts)) {
                addCanBlockAny(ts);
            }
        }
        if (azHasColumn(from.hiddenExtrinsicKeywords, fromId)) {
            for (final Map.Entry<Long, List<String>> e : from.hiddenExtrinsicKeywords.column(fromId).entrySet()) {
                hiddenExtrinsicKeywords().put(e.getKey(), toId, e.getValue());
            }
        }
        azCopyCol(from.changedCardTypesByText, changedCardTypesByText(), fromId, toId);
        azCopyCol(from.changedCardTypesCharacterDefining, changedCardTypesCharacterDefining(), fromId, toId);
        azCopyCol(from.changedCardTypes, changedCardTypes(), fromId, toId);
        azCopyCol(from.changedCardNames, changedCardNames(), fromId, toId);
        azCopyCol(from.changedCardColorsCharacterDefining, changedCardColorsCharacterDefining(), fromId, toId);
        azCopyCol(from.changedCardColors, changedCardColors(), fromId, toId);
        if (azHasColumn(from.changedCardKeywordsByText, fromId)) {
            for (final Map.Entry<Long, IKeywordsChange> e : from.changedCardKeywordsByText.column(fromId).entrySet()) {
                changedCardKeywordsByText().put(e.getKey(), toId, e.getValue().copy(this, true));
            }
        }
        if (azHasColumn(from.changedCardKeywords, fromId)) {
            for (final Map.Entry<Long, KeywordsChange> e : from.changedCardKeywords.column(fromId).entrySet()) {
                changedCardKeywords().put(e.getKey(), toId, e.getValue().copy(this, true));
            }
        }
        if (azHasColumn(from.changedCardTraitsByText, fromId)) {
            for (final Map.Entry<Long, CardTraitChanges> e : from.changedCardTraitsByText.column(fromId).entrySet()) {
                changedCardTraitsByText().put(e.getKey(), toId, e.getValue().copy(this, true));
            }
        }
        if (azHasColumn(from.changedCardTraits, fromId)) {
            for (final Map.Entry<Long, ICardTraitChanges> e : from.changedCardTraits.column(fromId).entrySet()) {
                changedCardTraits().put(e.getKey(), toId, e.getValue().copy(this, true));
            }
        }
        if (azHasColumn(from.newPTCharacterDefining, fromId)) {
            newPTCharacterDefining = azPtW(newPTCharacterDefining);
            newPTCharacterDefining.putAll(azColumnTable(from.newPTCharacterDefining, fromId, toId));
        }
        if (azHasColumn(from.newPT, fromId)) {
            newPT = azPtW(newPT);
            newPT.putAll(azColumnTable(from.newPT, fromId, toId));
        }
        if (azHasColumn(from.boostPT, fromId)) {
            boostPT = azPtW(boostPT);
            boostPT.putAll(azColumnTable(from.boostPT, fromId, toId));
        }
        // the granted abilities just copied name the live static: they are the copy static's
        for (final Table<Long, Long, ? extends Object> t : java.util.Arrays.<Table<Long, Long, ? extends Object>>asList(
                changedCardTraits, changedCardTraitsByText)) {
            if (t == null || !t.containsColumn(toId)) {
                continue;
            }
            for (final Object v : t.column(toId).values()) {
                if (v instanceof CardTraitChanges ctc) {
                    for (final SpellAbility sa : ctc.getAbilities()) {
                        if (sa.getGrantorStatic() != null && sa.getGrantorStatic().getId() == fromId) {
                            sa.setGrantorStatic(to);
                        }
                    }
                }
            }
        }
        azCdaDirty = true;
    }

    /** After carried columns were copied onto this card: its type, keyword and view caches read them. */
    public void azAfterCarry() {
        updateTypeCache();
        updateKeywordsCache();
        updateTypesForView();
        updatePTforView();
        updateNameforView();
    }

    private static <V> void azCopyCol(final Table<Long, Long, V> from, final Table<Long, Long, V> to, final long fromId, final long toId) {
        if (!azHasColumn(from, fromId)) {
            return;
        }
        for (final Map.Entry<Long, V> e : from.column(fromId).entrySet()) {
            to.put(e.getKey(), toId, e.getValue());
        }
    }

    private static <V> Table<Long, Long, V> azColumnTable(final Table<Long, Long, V> from, final long fromId, final long toId) {
        final Table<Long, Long, V> t = com.google.common.collect.HashBasedTable.create();
        for (final Map.Entry<Long, V> e : from.column(fromId).entrySet()) {
            t.put(e.getKey(), toId, e.getValue());
        }
        return t;
    }

    private static boolean azHasColumn(final Table<Long, Long, ?> t, final long col) {
        return t != null && !t.isEmpty() && t.containsColumn(col);
    }

    private static <V> void azRekey(final Table<Long, Long, V> t, final long from, final long to) {
        if (!azHasColumn(t, from) || from == to) {
            return;
        }
        final Map<Long, V> col = new java.util.HashMap<>(t.column(from));
        for (final Map.Entry<Long, V> e : col.entrySet()) {
            t.remove(e.getKey(), from);
            t.put(e.getKey(), to, e.getValue());
        }
    }

    /** A state's own trigger list changed (CardState.addTrigger, copyFrom): the zone re-reads its trigger carriers. */
    public void azTrigListChanged() {
        forge.azbridge.Deltas.noteTraits(this, 1 << forge.azbridge.ZoneCarriers.TRIGGERS);
    }

    private static final class AzVersionedTable<R, C, V> extends com.google.common.collect.ForwardingTable<R, C, V> {
        private final Table<R, C, V> d;
        private final Card owner;
        /** The carrier kinds a change to this table can move (a type table: the type kinds; keywords, traits: traits). */
        private final int kinds;
        /** the delta kinds a change to this table moves (Deltas.TRAITS: the lists the entry holds). */
        private final long dk;

        AzVersionedTable(Table<R, C, V> d, Card owner) {
            this(d, owner, forge.azbridge.ZoneCarriers.ALL_KINDS, 0L);
        }

        AzVersionedTable(Table<R, C, V> d, Card owner, int kinds) {
            this(d, owner, kinds, 0L);
        }

        AzVersionedTable(Table<R, C, V> d, Card owner, int kinds, long dk) {
            this.d = d;
            this.owner = owner;
            this.kinds = kinds;
            this.dk = dk;
        }

        private void azEmit(final Object v) {
            if (dk != 0L) {
                forge.azbridge.Deltas.emit(owner, dk == forge.azbridge.Deltas.TRAITS ? forge.azbridge.Deltas.traitKinds(v) : dk);
            }
        }

        @Override
        protected Table<R, C, V> delegate() {
            return d;
        }

        @Override
        public V put(R r, C c, V v) {
            forge.azbridge.Deltas.noteVersion(owner);
            forge.azbridge.Deltas.noteTraits(owner, kinds);
            final V was = d.put(r, c, v);
            azEmit(v);
            if (was != null) {
                azEmit(was);
            }
            return was;
        }

        @Override
        public V remove(Object r, Object c) {
            if (!d.contains(r, c)) {
                return null;   // removes nothing: nothing changed
            }
            forge.azbridge.Deltas.noteVersion(owner);
            forge.azbridge.Deltas.noteTraits(owner, kinds);
            final V was = d.remove(r, c);
            azEmit(was);
            return was;
        }

        @Override
        public void clear() {
            if (d.isEmpty()) {
                return;   // clears nothing: nothing changed
            }
            forge.azbridge.Deltas.noteVersion(owner);
            forge.azbridge.Deltas.noteTraits(owner, kinds);
            if (dk != 0L) {
                for (final V v : d.values()) {
                    azEmit(v);
                }
            }
            d.clear();
        }

        @Override
        public void putAll(Table<? extends R, ? extends C, ? extends V> t) {
            if (t.isEmpty()) {
                return;   // adds nothing: nothing changed
            }
            forge.azbridge.Deltas.noteVersion(owner);
            forge.azbridge.Deltas.noteTraits(owner, kinds);
            d.putAll(t);
            if (dk != 0L) {
                for (final Object v : t.values()) {
                    azEmit(v);
                }
            }
        }
    }

    /**
     * a change table that emits its delta kinds when its content changes and does nothing else (the tables
     * the trait generation never covered: names, colours, characteristic-defining types).
     */
    private static final class AzDeltaTable<R, C, V> extends com.google.common.collect.ForwardingTable<R, C, V> {
        private final Table<R, C, V> d;
        private final Card owner;
        private final long dk;

        AzDeltaTable(Table<R, C, V> d, Card owner, long dk) {
            this.d = d;
            this.owner = owner;
            this.dk = dk;
        }

        @Override
        protected Table<R, C, V> delegate() {
            return d;
        }

        @Override
        public V put(R r, C c, V v) {
            forge.azbridge.Deltas.emit(owner, dk);
            return d.put(r, c, v);
        }

        @Override
        public V remove(Object r, Object c) {
            if (!d.contains(r, c)) {
                return null;
            }
            forge.azbridge.Deltas.emit(owner, dk);
            return d.remove(r, c);
        }

        @Override
        public void clear() {
            if (d.isEmpty()) {
                return;
            }
            forge.azbridge.Deltas.emit(owner, dk);
            d.clear();
        }

        @Override
        public void putAll(Table<? extends R, ? extends C, ? extends V> t) {
            if (t.isEmpty()) {
                return;
            }
            forge.azbridge.Deltas.emit(owner, dk);
            d.putAll(t);
        }
    }

    /**
     * AZ BRIDGE PATCH: what a card IS for a combat question, independent of WHEN its effects were
     * stamped. The AI's hypotheticals ("what if I pump this creature") are fresh copies whose pump is
     * written under a NEW game timestamp every time, so a key over the trait tables' (timestamp,
     * staticId) keys made two identical hypotheticals look different: the attack memo hit 2 times in
     * 283 on the straggler while its board environment was stable. This keys on the keyword SET by
     * text, the trait/type entry counts, and the combat state -- the things a pump actually changes.
     */
    /**
     * AZ BRIDGE PATCH: everything CardCopyService.getLKICopy reads from this card, for the LKI cache's key.
     *
     * <p>*** IT MIRRORS THE COPY, FIELD FOR FIELD, AND READS ONLY STORED INPUTS. *** A cached LKI copy is handed out while
     * this value is unchanged, so any input the copy reads and this omits serves a stale snapshot: the omission of the
     * exiled cards once made an Oblivion Ring that died return nothing. Computed properties (power, colour, CMC,
     * permanence) are not hashed; the stored fields they are computed from are, so this stays exact without paying for
     * the layer recomputation on every lookup. A field the copy SHARES with the live card (it stores the same object)
     * needs only its identity; a field it copies by value needs its contents. Adding a line to the copy, or a stored
     * input to a property the copy reads, means adding it here.
     */
    public long azLkiSourceFp(int depth) {
        long h = 0xcbf29ce484222325L;
        h = azMix(h, getId());
        h = azMix(h, System.identityHashCode(owner));
        h = azMix(h, System.identityHashCode(controller));
        h = azMix(h, System.identityHashCode(getPaperCard()));
        h = azMix(h, (isCommander ? 1L : 0L) | (collectible ? 2L : 0L) | (flipped ? 4L : 0L) | (backside ? 8L : 0L)
                | (facedown ? 16L : 0L) | (tokenCard ? 32L : 0L) | (isEmblem ? 64L : 0L) | (tapped ? 128L : 0L)
                | (tributed ? 256L : 0L) | (unearthed ? 512L : 0L) | (monstrous ? 1024L : 0L) | (renowned ? 2048L : 0L)
                | (solved ? 4096L : 0L) | (saddled ? 8192L : 0L) | (foretold ? 1L << 14 : 0L)
                | (foretoldCostByEffect ? 1L << 15 : 0L) | (plotted ? 1L << 16 : 0L) | (discarded ? 1L << 17 : 0L)
                | (milled ? 1L << 18 : 0L) | (surveilled ? 1L << 19 : 0L));
        h = azMix(h, lkiCMC);
        h = azMix(h, xManaCostPaidByColor == null ? 0 : xManaCostPaidByColor.hashCode());   // X in the CMC on the stack
        h = azMix(h, currentZone == null ? -1 : currentZone.getZoneType().ordinal());
        h = azMix(h, System.identityHashCode(savedLastKnownZone));
        h = azMix(h, System.identityHashCode(effectSource));
        // the states: which exist, which is current, and what clones are layered over them
        h = azMix(h, currentStateName == null ? -1 : currentStateName.ordinal());
        h = azMix(h, System.identityHashCode(currentState));
        h = azMix(h, states.hashCode());
        h = azMix(h, clonedStates == null ? 0 : clonedStates.hashCode());
        h = azMix(h, System.identityHashCode(gamePieceType));
        // the layer tables power, toughness, colour, types, keywords and abilities are computed from, by content: a
        // re-applied static can change a value under the same key
        h = azMix(h, boostPT == null ? 0 : boostPT.hashCode());
        h = azMix(h, newPT == null ? 0 : newPT.hashCode());
        h = azMix(h, newPTText == null ? 0 : newPTText.hashCode());
        h = azMix(h, newPTCharacterDefining == null ? 0 : newPTCharacterDefining.hashCode());
        h = azMix(h, changedCardColors == null ? 0 : changedCardColors.hashCode());
        h = azMix(h, changedCardColorsCharacterDefining == null ? 0 : changedCardColorsCharacterDefining.hashCode());
        h = azMix(h, changedCardColorsByText == null ? 0 : changedCardColorsByText.hashCode());
        h = azMix(h, changedCardKeywords == null ? 0 : changedCardKeywords.hashCode());
        h = azMix(h, hiddenExtrinsicKeywords == null ? 0 : hiddenExtrinsicKeywords.hashCode());
        h = azMix(h, changedCardTypes == null ? 0 : changedCardTypes.hashCode());
        h = azMix(h, changedCardTypesCharacterDefining == null ? 0 : changedCardTypesCharacterDefining.hashCode());
        h = azMix(h, changedCardTypesByText == null ? 0 : changedCardTypesByText.hashCode());
        h = azMix(h, changedCardNames == null ? 0 : changedCardNames.hashCode());
        h = azMix(h, changedCardTraits == null ? 0 : changedCardTraits.hashCode());
        h = azMix(h, changedCardTraitsByText == null ? 0 : changedCardTraitsByText.hashCode());
        h = azMix(h, changedCardKeywordsByText == null ? 0 : changedCardKeywordsByText.hashCode());
        h = azMix(h, changedSVars == null ? 0 : changedSVars.hashCode());
        h = azMix(h, counterTypeKeywordStatic == null ? 0 : counterTypeKeywordStatic.hashCode());
        h = azMix(h, System.identityHashCode(changedCardKeywordsByWord));
        h = azMix(h, changedTextColors.hashCode());
        h = azMix(h, changedTextTypes.hashCode());
        h = azMix(h, perpetual == null ? 0 : perpetual.hashCode());
        h = azMix(h, counters.hashCode());
        h = azMix(h, damage == null ? 0 : damage.hashCode());
        h = azMix(h, System.identityHashCode(phasedOut));
        h = azMix(h, System.identityHashCode(promisedGift));
        h = azMix(h, saddled && saddledByThisTurn != null ? saddledByThisTurn.hashCode() : 0);
        h = azMix(h, System.identityHashCode(suspectedStatic));
        h = azMix(h, System.identityHashCode(damageHistory));
        h = azMix(h, excessDamageThisTurnAmount);
        h = azMix(h, blockedThisTurn.hashCode());
        h = azMix(h, blockedByThisTurn.hashCode());
        long at = 0;
        for (final Card a : getAllAttachedCards()) {
            at = azMix(at, depth > 0 ? a.azLkiSourceFp(depth - 1) : System.identityHashCode(a));
        }
        h = azMix(h, at);
        h = azMix(h, entityAttachedTo == null ? 0 : (entityAttachedTo instanceof Card && depth > 0
                ? ((Card) entityAttachedTo).azLkiSourceFp(depth - 1) : System.identityHashCode(entityAttachedTo)));
        h = azMix(h, System.identityHashCode(copiedPermanent));
        h = azMix(h, System.identityHashCode(haunting));
        h = azMix(h, hauntedBy == null ? 0 : hauntedBy.hashCode());
        h = azMix(h, intensity);
        h = azMix(h, rememberedObjects == null ? 0 : rememberedObjects.hashCode());
        h = azMix(h, imprintedCards == null ? 0 : imprintedCards.hashCode());
        h = azMix(h, chosenCards == null ? 0 : chosenCards.hashCode());
        h = azMix(h, java.util.Objects.hashCode(chosenType));
        h = azMix(h, java.util.Objects.hashCode(chosenType2));
        h = azMix(h, java.util.Objects.hashCode(getNamedCards()));
        h = azMix(h, chosenColors == null ? 0 : chosenColors.hashCode());
        h = azMix(h, chosenNumber == null ? -1 : chosenNumber);
        h = azMix(h, System.identityHashCode(chosenEvenOdd));
        h = azMix(h, System.identityHashCode(storedKeywords));
        h = azMix(h, System.identityHashCode(getStoredReplacements()));
        h = azMix(h, gameTimestamp);
        h = azMix(h, layerTimestamp);
        h = azMix(h, bestowTimestamp);
        h = azMix(h, turnInZone);
        h = azMix(h, System.identityHashCode(preparedEffect));
        h = azMix(h, System.identityHashCode(meldedWith));
        h = azMix(h, System.identityHashCode(castSA));
        h = azMix(h, System.identityHashCode(castFrom));
        h = azMix(h, System.identityHashCode(exiledBy));
        h = azMix(h, System.identityHashCode(exiledWith));
        h = azMix(h, System.identityHashCode(exiledSA));
        h = azMix(h, java.util.Objects.hashCode(getExiledCards()));
        h = azMix(h, getAbilityActivatedThisTurn().hashCode());
        h = azMix(h, getAbilityActivatedThisGame().hashCode());
        h = azMix(h, getAbilityResolvedThisTurn().hashCode());
        h = azMix(h, goad.hashCode());
        return h;
    }

    /** DIAGNOSTIC (generated from azLkiSourceFp): the key's terms one by one, for -Daz.lkimissprobe. */
    public long[] azLkiParts(int depth) {
        final long[] p = new long[80];
        p[0] = getId();
        p[1] = System.identityHashCode(owner);
        p[2] = System.identityHashCode(controller);
        p[3] = System.identityHashCode(getPaperCard());
        p[4] = (isCommander ? 1L : 0L) | (collectible ? 2L : 0L) | (flipped ? 4L : 0L) | (backside ? 8L : 0L)
                | (facedown ? 16L : 0L) | (tokenCard ? 32L : 0L) | (isEmblem ? 64L : 0L) | (tapped ? 128L : 0L)
                | (tributed ? 256L : 0L) | (unearthed ? 512L : 0L) | (monstrous ? 1024L : 0L) | (renowned ? 2048L : 0L)
                | (solved ? 4096L : 0L) | (saddled ? 8192L : 0L) | (foretold ? 1L << 14 : 0L)
                | (foretoldCostByEffect ? 1L << 15 : 0L) | (plotted ? 1L << 16 : 0L) | (discarded ? 1L << 17 : 0L)
                | (milled ? 1L << 18 : 0L) | (surveilled ? 1L << 19 : 0L);
        p[5] = lkiCMC;
        p[6] = xManaCostPaidByColor == null ? 0 : xManaCostPaidByColor.hashCode();
        p[7] = currentZone == null ? -1 : currentZone.getZoneType().ordinal();
        p[8] = System.identityHashCode(savedLastKnownZone);
        p[9] = System.identityHashCode(effectSource);
        // the states: which exist, which is current, and what clones are layered over them
        p[10] = currentStateName == null ? -1 : currentStateName.ordinal();
        p[11] = System.identityHashCode(currentState);
        p[12] = states.hashCode();
        p[13] = clonedStates == null ? 0 : clonedStates.hashCode();
        p[14] = System.identityHashCode(gamePieceType);
        // the layer tables power, toughness, colour, types, keywords and abilities are computed from, by content: a
        // re-applied static can change a value under the same key
        p[15] = boostPT == null ? 0 : boostPT.hashCode();
        p[16] = newPT == null ? 0 : newPT.hashCode();
        p[17] = newPTText == null ? 0 : newPTText.hashCode();
        p[18] = newPTCharacterDefining == null ? 0 : newPTCharacterDefining.hashCode();
        p[19] = changedCardColors == null ? 0 : changedCardColors.hashCode();
        p[20] = changedCardColorsCharacterDefining == null ? 0 : changedCardColorsCharacterDefining.hashCode();
        p[21] = changedCardColorsByText == null ? 0 : changedCardColorsByText.hashCode();
        p[22] = changedCardKeywords == null ? 0 : changedCardKeywords.hashCode();
        p[23] = hiddenExtrinsicKeywords == null ? 0 : hiddenExtrinsicKeywords.hashCode();
        p[24] = changedCardTypes == null ? 0 : changedCardTypes.hashCode();
        p[25] = changedCardTypesCharacterDefining == null ? 0 : changedCardTypesCharacterDefining.hashCode();
        p[26] = changedCardTypesByText == null ? 0 : changedCardTypesByText.hashCode();
        p[27] = changedCardNames == null ? 0 : changedCardNames.hashCode();
        p[28] = changedCardTraits == null ? 0 : changedCardTraits.hashCode();
        p[29] = changedCardTraitsByText == null ? 0 : changedCardTraitsByText.hashCode();
        p[30] = changedCardKeywordsByText == null ? 0 : changedCardKeywordsByText.hashCode();
        p[31] = changedSVars == null ? 0 : changedSVars.hashCode();
        p[32] = counterTypeKeywordStatic == null ? 0 : counterTypeKeywordStatic.hashCode();
        p[33] = System.identityHashCode(changedCardKeywordsByWord);
        p[34] = changedTextColors.hashCode();
        p[35] = changedTextTypes.hashCode();
        p[36] = perpetual == null ? 0 : perpetual.hashCode();
        p[37] = counters.hashCode();
        p[38] = damage == null ? 0 : damage.hashCode();
        p[39] = System.identityHashCode(phasedOut);
        p[40] = System.identityHashCode(promisedGift);
        p[41] = saddled && saddledByThisTurn != null ? saddledByThisTurn.hashCode() : 0;
        p[42] = System.identityHashCode(suspectedStatic);
        p[43] = System.identityHashCode(damageHistory);
        p[44] = excessDamageThisTurnAmount;
        p[45] = blockedThisTurn.hashCode();
        p[46] = blockedByThisTurn.hashCode();
        long at = 0;
        for (final Card a : getAllAttachedCards()) {
            at = azMix(at, depth > 0 ? a.azLkiSourceFp(depth - 1) : System.identityHashCode(a));
        }
        p[47] = at;
        p[48] = entityAttachedTo == null ? 0 : (entityAttachedTo instanceof Card && depth > 0
                ? ((Card) entityAttachedTo).azLkiSourceFp(depth - 1) : System.identityHashCode(entityAttachedTo));
        p[49] = System.identityHashCode(copiedPermanent);
        p[50] = System.identityHashCode(haunting);
        p[51] = hauntedBy == null ? 0 : hauntedBy.hashCode();
        p[52] = intensity;
        p[53] = rememberedObjects == null ? 0 : rememberedObjects.hashCode();
        p[54] = imprintedCards == null ? 0 : imprintedCards.hashCode();
        p[55] = chosenCards == null ? 0 : chosenCards.hashCode();
        p[56] = java.util.Objects.hashCode(chosenType);
        p[57] = java.util.Objects.hashCode(chosenType2);
        p[58] = java.util.Objects.hashCode(getNamedCards());
        p[59] = chosenColors == null ? 0 : chosenColors.hashCode();
        p[60] = chosenNumber == null ? -1 : chosenNumber;
        p[61] = System.identityHashCode(chosenEvenOdd);
        p[62] = System.identityHashCode(storedKeywords);
        p[63] = System.identityHashCode(getStoredReplacements());
        p[64] = gameTimestamp;
        p[65] = layerTimestamp;
        p[66] = bestowTimestamp;
        p[67] = turnInZone;
        p[68] = System.identityHashCode(preparedEffect);
        p[69] = System.identityHashCode(meldedWith);
        p[70] = System.identityHashCode(castSA);
        p[71] = System.identityHashCode(castFrom);
        p[72] = System.identityHashCode(exiledBy);
        p[73] = System.identityHashCode(exiledWith);
        p[74] = System.identityHashCode(exiledSA);
        p[75] = java.util.Objects.hashCode(getExiledCards());
        p[76] = getAbilityActivatedThisTurn().hashCode();
        p[77] = getAbilityActivatedThisGame().hashCode();
        p[78] = getAbilityResolvedThisTurn().hashCode();
        p[79] = goad.hashCode();
        return p;
    }

    public static final String[] AZ_LKI_PART_NAMES = {
        "getId()",
        "System.identityHashCode(owner)",
        "System.identityHashCode(controller)",
        "System.identityHashCode(getPaperCard())",
        "(isCommander ? 1L : 0L) | (collectible ? 2L : 0L) | (flipped",
        "lkiCMC",
        "xManaCostPaidByColor == null ? 0 : xManaCostPaidByColor.hash",
        "currentZone == null ? -1 : currentZone.getZoneType().ordinal",
        "System.identityHashCode(savedLastKnownZone)",
        "System.identityHashCode(effectSource)",
        "currentStateName == null ? -1 : currentStateName.ordinal()",
        "System.identityHashCode(currentState)",
        "states.hashCode()",
        "clonedStates == null ? 0 : clonedStates.hashCode()",
        "System.identityHashCode(gamePieceType)",
        "boostPT == null ? 0 : boostPT.hashCode()",
        "newPT == null ? 0 : newPT.hashCode()",
        "newPTText == null ? 0 : newPTText.hashCode()",
        "newPTCharacterDefining == null ? 0 : newPTCharacterDefining.",
        "changedCardColors == null ? 0 : changedCardColors.hashCode()",
        "changedCardColorsCharacterDefining == null ? 0 : changedCard",
        "changedCardColorsByText == null ? 0 : changedCardColorsByTex",
        "changedCardKeywords == null ? 0 : changedCardKeywords.hashCo",
        "hiddenExtrinsicKeywords == null ? 0 : hiddenExtrinsicKeyword",
        "changedCardTypes == null ? 0 : changedCardTypes.hashCode()",
        "changedCardTypesCharacterDefining == null ? 0 : changedCardT",
        "changedCardTypesByText == null ? 0 : changedCardTypesByText.",
        "changedCardNames == null ? 0 : changedCardNames.hashCode()",
        "changedCardTraits == null ? 0 : changedCardTraits.hashCode()",
        "changedCardTraitsByText == null ? 0 : changedCardTraitsByTex",
        "changedCardKeywordsByText == null ? 0 : changedCardKeywordsB",
        "changedSVars == null ? 0 : changedSVars.hashCode()",
        "counterTypeKeywordStatic == null ? 0 : counterTypeKeywordSta",
        "System.identityHashCode(changedCardKeywordsByWord)",
        "changedTextColors.hashCode()",
        "changedTextTypes.hashCode()",
        "perpetual == null ? 0 : perpetual.hashCode()",
        "counters.hashCode()",
        "damage == null ? 0 : damage.hashCode()",
        "System.identityHashCode(phasedOut)",
        "System.identityHashCode(promisedGift)",
        "saddled && saddledByThisTurn != null ? saddledByThisTurn.has",
        "System.identityHashCode(suspectedStatic)",
        "System.identityHashCode(damageHistory)",
        "excessDamageThisTurnAmount",
        "blockedThisTurn.hashCode()",
        "blockedByThisTurn.hashCode()",
        "at",
        "entityAttachedTo == null ? 0 : (entityAttachedTo instanceof ",
        "System.identityHashCode(copiedPermanent)",
        "System.identityHashCode(haunting)",
        "hauntedBy == null ? 0 : hauntedBy.hashCode()",
        "intensity",
        "rememberedObjects == null ? 0 : rememberedObjects.hashCode()",
        "imprintedCards == null ? 0 : imprintedCards.hashCode()",
        "chosenCards == null ? 0 : chosenCards.hashCode()",
        "java.util.Objects.hashCode(chosenType)",
        "java.util.Objects.hashCode(chosenType2)",
        "java.util.Objects.hashCode(getNamedCards())",
        "chosenColors == null ? 0 : chosenColors.hashCode()",
        "chosenNumber == null ? -1 : chosenNumber",
        "System.identityHashCode(chosenEvenOdd)",
        "System.identityHashCode(storedKeywords)",
        "System.identityHashCode(getStoredReplacements())",
        "gameTimestamp",
        "layerTimestamp",
        "bestowTimestamp",
        "turnInZone",
        "System.identityHashCode(preparedEffect)",
        "System.identityHashCode(meldedWith)",
        "System.identityHashCode(castSA)",
        "System.identityHashCode(castFrom)",
        "System.identityHashCode(exiledBy)",
        "System.identityHashCode(exiledWith)",
        "System.identityHashCode(exiledSA)",
        "java.util.Objects.hashCode(getExiledCards())",
        "getAbilityActivatedThisTurn().hashCode()",
        "getAbilityActivatedThisGame().hashCode()",
        "getAbilityResolvedThisTurn().hashCode()",
        "goad.hashCode()"
    };

    /**
     * AZ BRIDGE PATCH: the LKI cache key's terms beyond CardCopyService.azCardFingerprint -- the fields the LKI copy
     * reads that can change while the cheap fingerprint does not. Each was found moving under that fingerprint in real
     * games, where a cached copy would have been stale: the exiled cards (an Oblivion Ring that died returned nothing),
     * the links and choices, the type/keyword/colour/P-T tables, the activation and blocking records, the casting spell.
     * The keyword-instance memo (storedKeywords) is deliberately absent: it caches objects for what the keyword tables
     * already key, and it is rebuilt far more often than those change.
     */
    public long azLkiLinks() {
        long h = 0x9E3779B97F4A7C15L;
        h = azMix(h, exiledCards == null ? 0 : exiledCards.hashCode());
        h = azMix(h, rememberedObjects == null ? 0 : rememberedObjects.hashCode());
        h = azMix(h, imprintedCards == null ? 0 : imprintedCards.hashCode());
        h = azMix(h, chosenCards == null ? 0 : chosenCards.hashCode());
        h = azMix(h, java.util.Objects.hashCode(chosenType) * 31L + java.util.Objects.hashCode(chosenType2));
        h = azMix(h, java.util.Objects.hashCode(getNamedCards()));
        h = azMix(h, chosenColors == null ? 0 : chosenColors.hashCode());
        h = azMix(h, chosenNumber == null ? -1 : chosenNumber);
        h = azMix(h, System.identityHashCode(chosenEvenOdd));
        h = azMix(h, System.identityHashCode(exiledWith) * 31L + System.identityHashCode(exiledBy));
        h = azMix(h, System.identityHashCode(exiledSA));
        h = azMix(h, System.identityHashCode(castSA) * 31L + System.identityHashCode(castFrom));
        h = azMix(h, counters.hashCode());
        h = azMix(h, excessDamageThisTurnAmount);
        h = azMix(h, blockedThisTurn.hashCode() * 31L + blockedByThisTurn.hashCode());
        h = azMix(h, getAbilityActivatedThisTurn().hashCode());
        h = azMix(h, getAbilityActivatedThisGame().hashCode());
        h = azMix(h, getAbilityResolvedThisTurn().hashCode());
        h = azMix(h, changedCardTypes == null ? 0 : changedCardTypes.hashCode());
        h = azMix(h, changedCardTypesCharacterDefining == null ? 0 : changedCardTypesCharacterDefining.hashCode());
        h = azMix(h, changedCardKeywords == null ? 0 : changedCardKeywords.hashCode());
        h = azMix(h, hiddenExtrinsicKeywords == null ? 0 : hiddenExtrinsicKeywords.hashCode());
        h = azMix(h, changedCardTraits == null ? 0 : changedCardTraits.hashCode());
        h = azMix(h, changedCardColors == null ? 0 : changedCardColors.hashCode());
        h = azMix(h, boostPT == null ? 0 : boostPT.hashCode());
        h = azMix(h, newPT == null ? 0 : newPT.hashCode());
        h = azMix(h, clonedStates == null ? 0 : clonedStates.hashCode());
        h = azMix(h, gameTimestamp * 31L + layerTimestamp);
        h = azMix(h, turnInZone);
        h = azMix(h, System.identityHashCode(savedLastKnownZone));
        return h;
    }

    private static long azMix(long h, long v) {
        return (h ^ v) * 1099511628211L;
    }

    public long azSemanticFp() {
        long h = getId();
        h = (h ^ (currentState == null ? -1 : currentState.getStateName().ordinal())) * 1099511628211L;
        h = (h ^ ((isFaceDown() ? 1 : 0) | (isOnAdventure() ? 2 : 0))) * 1099511628211L;
        h = (h ^ (currentZone == null ? -1 : currentZone.getZoneType().ordinal())) * 1099511628211L;
        h = (h ^ getNetPower()) * 1099511628211L;
        h = (h ^ getNetToughness()) * 1099511628211L;
        h = (h ^ getDamage()) * 1099511628211L;
        h = (h ^ getCounters().hashCode()) * 1099511628211L;
        h = (h ^ ((isTapped() ? 1 : 0) | (isSick() ? 2 : 0) | (isPhasedOut() ? 4 : 0))) * 1099511628211L;
        h = (h ^ System.identityHashCode(getController())) * 1099511628211L;
        h = (h ^ getAttachedCards().size()) * 1099511628211L;
        h = (h ^ (getEntityAttachedTo() == null ? -1 : getEntityAttachedTo().getId())) * 1099511628211L;
        long kw = 0L;
        for (final forge.game.keyword.KeywordInterface k : getKeywords()) {
            kw += (long) String.valueOf(k.getOriginal()).hashCode() * 0x9E3779B97F4A7C15L;
        }
        h = (h ^ kw) * 1099511628211L;
        h = (h ^ (changedCardTraits == null ? 0 : changedCardTraits.size())) * 1099511628211L;
        h = (h ^ (changedCardTypes == null ? 0 : changedCardTypes.size())) * 1099511628211L;
        // colour and type CHANGES: "nonBlack", "SharesColorWith", protection and type-based Valid checks
        // read them. The resolved colour mask, and the type tables' keys (a hypothetical copy carries its
        // original's type changes; only pumps are re-stamped, and those live in the keyword/P-T tables).
        h = (h ^ getColor().getColor()) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardTypes)) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardTypesByText)) * 1099511628211L;
        h = (h ^ azCdaKeys()) * 1099511628211L;
        h = (h ^ (changedCardNames == null ? 0 : changedCardNames.size())) * 1099511628211L;
        // hidden keywords ("CARDNAME can't block.") by TEXT -- hasKeyword(String) reads them -- and detention
        long hk = 0L;
        if (hiddenExtrinsicKeywords != null) {
            for (final List<String> l : hiddenExtrinsicKeywords.values()) {
                for (final String k : l) {
                    hk += (long) k.hashCode() * 0x9E3779B97F4A7C15L;
                }
            }
        }
        h = (h ^ hk) * 1099511628211L;
        h = (h ^ (isDetained() ? 1 : 0)) * 1099511628211L;
        h = (h ^ (changedSVars == null ? 0 : changedSVars.size())) * 1099511628211L;
        return h;
    }

    /**
     * AZ BRIDGE PATCH: what a card contributes to the board's EFFECTS environment -- whether and which
     * statics/replacements/triggers it carries (identity, state, zone, the trait tables, controller). Not
     * tapped: PairMemo keys that separately, only for cards whose traits mention it. Not P/T, damage or
     * counters: an anthem creature attacking or taking damage does not change what it does to others.
     */
    public long azEffectsFp() {
        long h = getId();
        h = (h ^ (currentState == null ? -1 : currentState.getStateName().ordinal())) * 1099511628211L;
        h = (h ^ (currentZone == null ? -1 : currentZone.getZoneType().ordinal())) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardTraits)) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardTraitsByText)) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardKeywords)) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardKeywordsByText)) * 1099511628211L;
        h = (h ^ azTableKeys(hiddenExtrinsicKeywords)) * 1099511628211L;
        h = (h ^ azTableKeys(changedSVars)) * 1099511628211L;
        h = (h ^ System.identityHashCode(getController())) * 1099511628211L;
        return h;
    }

    /**
     * The replacement-list inputs azTraitsKey does not cover: the character-defining type table (not version-wrapped;
     * it decides the planeswalker/battle/saga/adventure rules) and, for the rules-host list, whether each counter type
     * that adds a replacement is present.
     */
    public long azRepExtraKey(final boolean rulesHost) {
        long h = azCdaKeys();
        if (rulesHost) {
            int bits = 0;
            for (int i = 0; i < AZ_REP_COUNTERS.length; i++) {
                bits |= getCounters(AZ_REP_COUNTERS[i]) > 0 ? 1 << i : 0;
            }
            h = h * 31 + bits;
        }
        return h;
    }

    /**
     * The counter types whose presence adds a replacement effect to the card (updateReplacementEffects: a shield
     * counter's damage and destroy replacements, a stun counter's untap replacement, a finality counter's dies-to-exile).
     * The one list both the replacement memo's key and the carrier note read: a type added there and not here leaves
     * its card out of the zone's replacement carriers, and the effect is never consulted.
     */
    public static final CounterEnumType[] AZ_REP_COUNTERS =
            {CounterEnumType.SHIELD, CounterEnumType.STUN, CounterEnumType.FINALITY};

    /** Whether a counter of this type adds a replacement effect (AZ_REP_COUNTERS). */
    public static boolean azAddsReplacement(final CounterType t) {
        for (final CounterEnumType e : AZ_REP_COUNTERS) {
            if (t.is(e)) {
                return true;
            }
        }
        return false;
    }

    private static boolean azHasRepCounter(final Multiset<CounterType> m) {
        for (final CounterType t : m.elementSet()) {
            if (azAddsReplacement(t)) {
                return true;
            }
        }
        return false;
    }

    /** O(1) key for the static/ability/keyword caches: the trait and counter versions plus state, face and zone. */
    /**
     * The trait generation: bumped at every write the trait key below reads -- the versioned layer tables, an in-place
     * traits edit, counters, the current state, the zone, face-down, exiled-with (what isOnAdventure reads of this card) --
     * and at every change to a state's own ability list (CardState). So the key is one field read: the caches keyed on it
     * are kept current by the writes, not re-derived on every read. Never 0: a memo field's default must not match.
     */
    public int azGen;
    // AZ BRIDGE PATCH (Zone.azPosAt): this card's order key in its battlefield, maintained as it enters or is
    // reordered: two cards compare as their places in the zone's list do
    public double azZonePos = Double.NaN;
    /** the BfLog seq of the entry that put this object on its battlefield [0] / graveyard [1] (-1: never). */
    public final int[] azLogAdd = {-1, -1};
    // AZ BRIDGE PATCH (LegalMoves.azSpellAbilities): this card's held ability lists, one
    // slot per activator; on the card so they die with it
    public Object[][] azAbil;
    /** whether this card's ability list reads beyond the card, per activator ({activator, Boolean} x 2);
     *  dropped with azAbil when an enumeration delta names the card. */
    public Object[] azBeyond;

    /** The characteristic-defining types' key (cached until that table is written), for a key that must see them. */

    public long azCdaKey() {
        return azCdaKeys();
    }

    public long azTraitsKey() {
        return (1L << 62) | (azGen & 0xffffffffL);
    }

    // AZ BRIDGE PATCH: ability-list key. -----------------------------------------------------------
    /**
     * A cheap key over everything that feeds {@code getAllPossibleAbilities(activator, false)} on
     * THIS card: its current state, face, adventure status and zone, and the key sets of the layer
     * tables that grant or text-change abilities and keywords. Forge records every granted trait on
     * the TARGET card, keyed (timestamp, staticId), so a grant appearing or disappearing changes
     * this key without rebuilding a single collection -- which is what lets the decision build reuse
     * a card's ability list across decisions (forge.azbridge.LegalMoves.azSpellAbilities).
     * A trait whose CONTENT changes under an unchanged key would be missed; the audit there counts it.
     */
    public long azAbilityListKey() {
        long h = 1469598103934665603L;
        h = (h ^ (currentState == null ? -1 : currentState.getStateName().ordinal())) * 1099511628211L;
        h = (h ^ ((isFaceDown() ? 1 : 0) | (isOnAdventure() ? 2 : 0))) * 1099511628211L;
        h = (h ^ (getZone() == null ? -1 : getZone().getZoneType().ordinal())) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardTraits)) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardTraitsByText)) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardKeywords)) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardKeywordsByText)) * 1099511628211L;
        h = (h ^ azTableKeys(hiddenExtrinsicKeywords)) * 1099511628211L;
        h = (h ^ azTableKeys(changedCardTypes)) * 1099511628211L;
        return h;
    }

    /** Order-independent hash of a layer table's (timestamp, staticId) keys. */
    private static long azTableKeys(final Table<Long, Long, ?> t) {
        if (t == null || t.isEmpty()) {
            return 0L;
        }
        long s = t.size();
        for (final Table.Cell<Long, Long, ?> c : t.cellSet()) {
            s += (c.getRowKey() * 0x9E3779B97F4A7C15L) ^ (c.getColumnKey() * 0xC2B2AE3D27D4EB4FL);
        }
        return s;
    }
    // ----------------------------------------------------------------------------------------------

    public void updateSpellAbilities(List<SpellAbility> list, CardState state) {
        for (final ICardTraitChanges ck : getChangedCardTraitsList(state)) {
            ck.applySpellAbility(list);
        }

        // add Facedown abilities from Original state but only if this state is face down
        // need CardStateView#getState or might crash in StackOverflow
        if (isInPlay()) {
            if (isFaceDown() && state.getStateName() == CardStateName.FaceDown) {
                for (SpellAbility sa : getState(CardStateName.Original).getNonManaAbilities()) {
                    if (sa.isTurnFaceUp()) {
                        list.add(sa);
                    }
                }
            }
        } else if (hasState(CardStateName.Secondary) && state.getStateName() == CardStateName.Original) {
            // Adventure and Omen may only be cast not from Battlefield
            list.addAll(getState(CardStateName.Secondary).getSpellAbilities());
        }

        // keywords should already been cleanup by layers
        getUnhiddenKeywords(state).applySpellAbility(list);
    }

    public final FCollectionView<SpellAbility> getAllSpellAbilities() {
        final FCollection<SpellAbility> res = new FCollection<>();
        for (final CardStateName key : states.keySet()) {
            res.addAll(getState(key).getNonManaAbilities());
            res.addAll(getState(key).getManaAbilities());
        }
        return res;
    }

    public final FCollectionView<SpellAbility> getSpells() {
        final FCollection<SpellAbility> res = new FCollection<>();
        for (final SpellAbility sa : currentState.getNonManaAbilities()) {
            if (sa.isSpell()) {
                res.add(sa);
            }
        }
        return res;
    }

    public final FCollectionView<SpellAbility> getBasicSpells() {
        return getBasicSpells(currentState);
    }
    public final FCollectionView<SpellAbility> getBasicSpells(CardState state) {
        final FCollection<SpellAbility> res = new FCollection<>();
        for (final SpellAbility sa : state.getNonManaAbilities()) {
            if (sa.isSpell() && sa.isBasicSpell()) {
                res.add(sa);
            }
        }
        return res;
    }

    // shield = regeneration
    public final int getShieldCount() {
        return shieldCount;
    }

    public final void incShieldCount() {
        shieldCount++;
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.SHIELD);
        view.updateShieldCount(this);
    }

    public final void decShieldCount() {
        shieldCount--;
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.SHIELD);
        view.updateShieldCount(this);
    }

    public final void resetShieldCount() {
        if (shieldCount != 0) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.SHIELD);
        }
        shieldCount = 0;
        view.updateShieldCount(this);
    }

    public final void addRegeneratedThisTurn() {
        regeneratedThisTurn++;
    }
    public final int getRegeneratedThisTurn() {
        return regeneratedThisTurn;
    }
    public final void setRegeneratedThisTurn(final int n) {
        regeneratedThisTurn = n;
    }

    public final boolean canBeShielded() {
        return !StaticAbilityCantRegenerate.cantRegenerate(this);
    }

    public final void updateTokenView() {
        view.updateToken(this);
    }

    public final boolean isTokenCard() {
        if (isInPlay() && hasMergedCard()) {
            return getTopMergedCard().tokenCard;
        }
        return tokenCard;
    }
    public final void setTokenCard(boolean tokenC) {
        if (tokenCard == tokenC) { return; }
        tokenCard = tokenC;
        view.updateTokenCard(this);
    }

    public final void setCollectible(boolean collectible) {
        this.collectible = collectible;
    }
    /**
     * Indicates whether this is a card in a player's collection that can be lost to an ante,
     * given away, ripped up, or is subject to any other effects beyond the scope of the match.
     * <p>
     * For cards that began in a player's deck, this is usually true. For tokens, cards that
     * are conjured, and game pieces that do not require ownership of a matching card (e.g.
     * sticker sheets and dungeons), this is usually false.
     * @return true if this card is part of its owner's collection.
     */
    public final boolean isCollectible() {
        return this.collectible;
    }

    public void updateWasDestroyed(boolean value) {
        view.updateWasDestroyed(value);
    }

    public final Card getCopiedPermanent() {
        return copiedPermanent;
    }
    public final void setCopiedPermanent(final Card c) {
        if (copiedPermanent == c) { return; }
        copiedPermanent = c;
        if(c != null) {
            currentState.setOracleText(c.getOracleText());
            currentState.setFunctionalVariantName(c.getCurrentState().getFunctionalVariantName());
        }
        //Could fetch the card rules oracle text in an "else" clause here,
        //but CardRules isn't aware of the card's state. May be better to
        //just stash the original oracle text if this comes up.
    }

    public final void addUntapCommand(final GameCommand c) {
        untapCommandList().add(c);
    }
    public final void addUnattachCommand(final GameCommand c) {
        unattachCommandList().add(c);
    }
    public final void addFaceupCommand(final GameCommand c) {
        faceupCommandList().add(c);
    }
    public final void addFacedownCommand(final GameCommand c) {
        facedownCommandList().add(c);
    }
    public final void addChangeControllerCommand(final GameCommand c) {
        changeControllerCommandList().add(c);
    }
    public final void addPhaseOutCommand(final GameCommand c) {
        phaseOutCommandList().add(c);
    }
    public final void addLeavesPlayCommand(final GameCommand c) {
        leavePlayCommandList.add(c);
    }

    public void addStaticCommandList(Object[] objects) {
        staticCommandList().add(objects);
        forge.azbridge.Deltas.noteTraits(this);   // the static sweep reads this list
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.STATIC_LIST);   // the static command list is part of what the sweep reads
    }
    public List<Object[]> getStaticCommandList() {
        return staticCommandList();
    }

    public final List<GameCommand> getLeavesPlayCommands() {
        return leavePlayCommandList;
    }
    public final void setLeavesPlayCommands(List<GameCommand> list) {
        leavePlayCommandList = list;
    }

    public final void runLeavesPlayCommands() {
        for (final GameCommand c : leavePlayCommandList) {
            c.run();
        }
        leavePlayCommandList.clear();
    }
    public final void runUntapCommands() {
        for (final GameCommand c : untapCommandList()) {
            c.run();
        }
        untapCommandList().clear();
    }
    public final void runUnattachCommands() {
        for (final GameCommand c : unattachCommandList()) {
            c.run();
        }
        unattachCommandList().clear();
    }
    public final void runFaceupCommands() {
        for (final GameCommand c : faceupCommandList()) {
            c.run();
        }
        faceupCommandList().clear();
    }
    public final void runFacedownCommands() {
        for (final GameCommand c : facedownCommandList()) {
            c.run();
        }
        facedownCommandList().clear();
    }
    public final void runChangeControllerCommands() {
        for (final GameCommand c : changeControllerCommandList()) {
            c.run();
        }
        changeControllerCommandList().clear();
    }
    public final void runPhaseOutCommands() {
        for (final GameCommand c : phaseOutCommandList()) {
            c.run();
        }
        phaseOutCommandList().clear();
    }

    public final void setSickness(boolean sickness0) {
        if (sickness == sickness0) { return; }
        sickness = sickness0;
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.SICK);
        view.updateSickness(this);
    }

    public final boolean hasSickness() {
        return sickness && !hasKeyword(Keyword.HASTE);
    }

    public final boolean isSick() {
        return hasSickness() && isCreature();
    }

    public final boolean isFirstTurnControlled() {
        return sickness;
    }

    public boolean hasBecomeTargetThisTurn() {
        return !targetedFromThisTurn.isEmpty();
    }
    public void addTargetFromThisTurn(Player p) {
        targetedFromThisTurn.add(p);
    }
    public boolean isValiant(Player p) {
        return getController().equals(p) && !targetedFromThisTurn.contains(p);
    }

    public boolean hasStartedTheTurnUntapped() {
        return startedTheTurnUntapped;
    }
    public void setStartedTheTurnUntapped(boolean untapped) {
        startedTheTurnUntapped = untapped;
    }

    public boolean cameUnderControlSinceLastUpkeep() {
        return cameUnderControlSinceLastUpkeep;
    }
    public void setCameUnderControlSinceLastUpkeep(boolean underControlSinceLastUpkeep) {
        this.cameUnderControlSinceLastUpkeep = underControlSinceLastUpkeep;
    }

    public final Player getOwner() {
        return owner;
    }
    public final void setOwner(final Player owner0) {
        if (owner == owner0) { return; }
        if (owner != null && owner.getGame() != this.getGame()) {
            // Sanity check.
            throw new RuntimeException();
        }
        owner = owner0;
        if (game != null) {
            game.azNoteControl(this);   // the static sweep's candidate sets (Game.azCtlDirty, azPairedSet)
        }
        view.updateOwner(this);
        view.updateController(this);
    }

    public final Player getController() {
        Entry<Long, Player> lastEntry = tempControllers.lastEntry();
        if (lastEntry != null) {
            final long lastTimestamp = lastEntry.getKey();
            if (lastTimestamp > controllerTimestamp) {
                return lastEntry.getValue();
            }
        }
        if (controller != null) {
            return controller;
        }
        return owner;
    }

    /** Typed deltas: the effective controller moved from {@code was}. */
    private void azEmitControl(final Player was) {
        if (getController() != was) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.CONTROLLER);
        }
    }

    public final void setController(final Player player, final long tstamp) {
        final Player azCtl0 = getController();   // typed deltas: the controller before
        forge.azbridge.Deltas.noteSba(this);
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.Z_BF);
        tempControllers.clear();
        controller = player;
        controllerTimestamp = tstamp;
        if (game != null) {
            game.azNoteControl(this);   // the static sweep's candidate sets (Game.azCtlDirty, azPairedSet)
        }
        view.updateController(this);
        azEmitControl(azCtl0);
    }

    public final void addTempController(final Player player, final long tstamp) {
        final Player azCtl0 = getController();   // typed deltas: the controller before
        forge.azbridge.Deltas.noteSba(this);
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.Z_BF);
        tempControllers.put(tstamp, player);
        if (game != null) {
            game.azNoteControl(this);   // the static sweep's candidate sets (Game.azCtlDirty, azPairedSet)
        }
        view.updateController(this);
        azEmitControl(azCtl0);
    }

    public final void removeTempController(final long tstamp) {
        final Player azCtl0 = getController();   // typed deltas: the controller before
        forge.azbridge.Deltas.noteSba(this);
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.Z_BF);
        if (tempControllers.remove(tstamp) != null) {
            if (game != null) {
                game.azNoteControl(this);   // the static sweep's candidate sets (Game.azCtlDirty, azPairedSet)
            }
            view.updateController(this);
        azEmitControl(azCtl0);
            azEmitControl(azCtl0);
        }
    }

    public final void removeTempController(final Player player) {
        final Player azCtl0 = getController();   // typed deltas: the controller before
        forge.azbridge.Deltas.noteSba(this);
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.Z_BF);
        boolean changed = false;
        // Remove each key that yields this player
        while (tempControllers.values().remove(player)) {
            changed = true;
        }
        if (changed) {
            if (game != null) {
                game.azNoteControl(this);   // the static sweep's candidate sets (Game.azCtlDirty, azPairedSet)
            }
            view.updateController(this);
        azEmitControl(azCtl0);
            azEmitControl(azCtl0);
        }
    }

    public final void clearTempControllers() {
        final Player azCtl0 = getController();   // typed deltas: the controller before
        if (tempControllers.isEmpty()) { return; }
        tempControllers.clear();
        if (game != null) {
            game.azNoteControl(this);   // the static sweep's candidate sets (Game.azCtlDirty, azPairedSet)
        }
        view.updateController(this);
        azEmitControl(azCtl0);
    }

    public final void clearControllers() {
        final Player azCtl0 = getController();   // typed deltas: the controller before
        if (tempControllers.isEmpty() && controller == null) { return; }
        tempControllers.clear();
        controller = null;
        if (game != null) {
            game.azNoteControl(this);   // the static sweep's candidate sets (Game.azCtlDirty, azPairedSet)
        }
        view.updateController(this);
        azEmitControl(azCtl0);
    }

    public boolean mayPlayerLook(final Player player) {
        return view.mayPlayerLook(player.getView());
    }

    public final void addMayLookFaceDownExile(final Player p) {
        mayLookFaceDownExile.add(p);
        updateMayLook();
    }

    public final void addMayLookAt(final long timestamp, final Iterable<Player> list) {
        PlayerCollection plist = new PlayerCollection(list);
        mayLook().put(timestamp, plist);
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.MAY_LOOK);

        if (isFaceDown() && isInZone(ZoneType.Exile)) {
            mayLookFaceDownExile.addAll(plist);
        }
        updateMayLook();
    }

    public final void removeMayLookAt(final long timestamp) {
        if (mayLook().remove(timestamp) != null) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.MAY_LOOK);
            updateMayLook();
        }
    }

    public final void addMayLookTemp(final Player player) {
        if (mayLookTemp.add(player)) {
            if (isFaceDown() && isInZone(ZoneType.Exile)) {
                mayLookFaceDownExile.add(player);
            }
            updateMayLook();
        }
    }

    public final void removeMayLookTemp(final Player player) {
        if (mayLookTemp.remove(player)) {
            updateMayLook();
        }
    }

    public final void updateMayLook() {
        PlayerCollection result = new PlayerCollection();
        for (PlayerCollection v : mayLook().values()) {
            result.addAll(v);
        }
        result.addAll(mayLookFaceDownExile);
        result.addAll(mayLookTemp);
        getView().setPlayerMayLook(result);
        forge.azbridge.Deltas.noteCarriers(this, forge.azbridge.ZoneCarriers.CASTABLE_KIND);   // the castable carriers
    }

    public final void updateMayPlay() {
        PlayerCollection result = new PlayerCollection();
        for (CardPlayOption o : mayPlay.values()) {
            if (o.grantsZonePermissions())
                result.add(o.getPlayer());
        }
        getView().setMayPlayPlayers(result);
        forge.azbridge.Deltas.noteCarriers(this, forge.azbridge.ZoneCarriers.CASTABLE_KIND);   // the castable carriers
    }

    /** The castable carriers: does any player hold a may-play permission on this card? */
    public final boolean azHasMayPlay() {
        return !mayPlay.isEmpty();
    }

    /** The castable carriers: the foretold flag, wherever the card is (isForetold reads it only in exile). */
    public final boolean azForetoldRaw() {
        return foretold;
    }

    public final CardPlayOption mayPlay(final StaticAbility sta) {
        if (sta == null) {
            return null;
        }
        return mayPlay.get(sta);
    }

    public final List<CardPlayOption> mayPlay(final Player player) {
        List<CardPlayOption> result = Lists.newArrayList();
        for (CardPlayOption o : mayPlay.values()) {
            if (o.getPlayer().equals(player)) {
                result.add(o);
            }
        }
        return result;
    }
    public final void setMayPlay(final Player player, final boolean withoutManaCost, final Cost altManaCost, final boolean withFlash, final boolean grantZonePermissions, final StaticAbility sta) {
        this.mayPlay.put(sta, new CardPlayOption(player, sta, withoutManaCost, altManaCost, withFlash, grantZonePermissions));
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.MAY_PLAY);

        this.updateMayPlay();
    }
    public final void removeMayPlay(final StaticAbility sta) {
        if (this.mayPlay.remove(sta) != null) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.MAY_PLAY);
        }
        this.updateMayPlay();
    }
    public final Map<StaticAbility, CardPlayOption> getMayPlay() {
        return Maps.newHashMap(mayPlay);
    }
    public final Map<StaticAbility, CardPlayOption> setMayPlay(Map<StaticAbility, CardPlayOption> mp) {
        return mayPlay = mp;
    }

    public void resetMayPlayTurn() {
        for (StaticAbility sta : getStaticAbilities()) {
            sta.resetMayPlayTurn();
        }
    }

    public final CardCollectionView getEquippedBy() {
        return CardLists.filter(getAttachedCards(), Card::isEquipment);
    }

    public final boolean isEquipped() {
        return getAttachedCards().anyMatch(Card::isEquipment);
    }
    public final boolean isEquippedBy(Card c) {
        return this.hasCardAttachment(c);
    }
    public final boolean isEquippedBy(final String cardName) {
        return this.hasCardAttachment(cardName);
    }

    public final CardCollectionView getFortifiedBy() {
        return CardLists.filter(getAttachedCards(), CardPredicates.FORTIFICATION);
    }

    public final boolean isFortified() {
        return getAttachedCards().anyMatch(CardPredicates.FORTIFICATION);
    }
    public final boolean isFortifiedBy(Card c) {
        // 301.5e + 301.6
        return hasCardAttachment(c);
    }

    public final boolean isFortifying() {
        return this.isAttachedToEntity();
    }

    public final Card getEquipping() {
        return this.getAttachedTo();
    }
    public final boolean isEquipping() {
        return this.isAttachedToEntity();
    }

    public final GameEntity getEntityAttachedTo() {
        return entityAttachedTo;
    }
    public final void setEntityAttachedTo(final GameEntity e) {
        if (entityAttachedTo == e) { return; }
        entityAttachedTo = e;
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.ATTACH);
        view.updateAttachedTo(this);
    }
    public final void removeAttachedTo(final GameEntity e) {
        if (entityAttachedTo == e) {
            setEntityAttachedTo(null);
        }
    }
    public final boolean isAttachedToEntity() {
        return entityAttachedTo != null;
    }
    public final boolean isAttachedToEntity(final GameEntity e) {
        return (entityAttachedTo == e);
    }

    public final Card getAttachedTo() {
        if (entityAttachedTo instanceof Card) {
            return (Card) entityAttachedTo;
        }
        return null;
    }

    public final Card getEnchantingCard() {
        return getAttachedTo();
    }
    public final Player getPlayerAttachedTo() {
        if (entityAttachedTo instanceof Player) {
            return (Player) entityAttachedTo;
        }
        return null;
    }
    public final boolean isEnchanting() {
        return isAttachedToEntity();
    }
    public final boolean isEnchantingCard() {
        return getEnchantingCard() != null;
    }

    public final void attachToEntity(final GameEntity entity, SpellAbility sa) {
        attachToEntity(entity, sa, false);
    }
    public final void attachToEntity(final GameEntity entity, SpellAbility sa, boolean overwrite) {
        forge.azbridge.Deltas.noteSba(this);
        if (entity instanceof Card) { forge.azbridge.Deltas.noteSba((Card) entity); }
        if (!overwrite && !entity.canBeAttached(this, sa)) {
            return;
        }

        GameEntity oldTarget = null;
        if (isAttachedToEntity()) {
            oldTarget = getEntityAttachedTo();
            // If attempting to reattach to the same object, don't do anything.
            if (oldTarget.equals(entity)) {
                return;
            }
            unattachFromEntity(oldTarget);
        }

        // They use double links... it's doubtful
        setEntityAttachedTo(entity);
        // 613.7e An Aura, Equipment, or Fortification receives a new timestamp each time it becomes attached to an object or player.
        setLayerTimestamp(getGame().getNextTimestamp());
        entity.addAttachedCard(this);

        // Play the Equip sound
        getGame().fireEvent(new GameEventCardAttachment(this, oldTarget, entity));

        // Run replacement effects
        final Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(this);
        repParams.put(AbilityKey.AttachTarget, entity);
        getGame().getReplacementHandler().run(ReplacementType.Attached, repParams);

        // run trigger
        final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
        runParams.put(AbilityKey.AttachSource, this);
        runParams.put(AbilityKey.AttachTarget, entity);
        getController().getGame().getTriggerHandler().runTrigger(TriggerType.Attached, runParams, false);

        if (hasKeyword(Keyword.RECONFIGURE)) {
            final Card eff = SpellAbilityEffect.createEffect(sa, sa.getActivatingPlayer(), "Reconfigure Effect", getImageKey());
            eff.setRenderForUI(false);
            eff.addRemembered(this);

            String s = "Mode$ Continuous | AffectedDefined$ RememberedCard | EffectZone$ Command | RemoveType$ Creature";
            eff.addStaticAbility(s);

            GameCommand until = () -> game.getAction().exileEffect(eff);
            addLeavesPlayCommand(until);
            addUnattachCommand(until);
            game.getAction().moveToCommand(eff, sa);
        }
    }

    public final void unattachFromEntity(final GameEntity entity) {
        unattachFromEntity(entity, entity);
    }
    public final void unattachFromEntity(final GameEntity entity, GameEntity old) {
        forge.azbridge.Deltas.noteSba(this);
        if (entity instanceof Card) { forge.azbridge.Deltas.noteSba((Card) entity); }
        if (entityAttachedTo == null || !entityAttachedTo.equals(entity)) {
            return;
        }

        if (isPhasedOut()) {
            return;
        }

        setEntityAttachedTo(null);
        entity.removeAttachedCard(this);

        // Handle Bestowed Aura part
        unanimateBestow();

        getGame().fireEvent(new GameEventCardAttachment(this, entity, null));

        final Map<AbilityKey, Object> runParams = AbilityKey.newMap();
        runParams.put(AbilityKey.AttachSource, this);
        runParams.put(AbilityKey.Object, old);
        getGame().getTriggerHandler().runTrigger(TriggerType.Unattached, runParams, false);

        runUnattachCommands();
    }

    public final boolean isModified() {
        if (this.isEquipped() || this.hasCounters()) {
            return true;
        }
        return this.getEnchantedBy().anyMatch(CardPredicates.isController(this.getController()));
    }

    public final void setType(final CardType type0) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE);   // -Daz.incstatics
        currentState.setType(type0);
    }

    public final void addType(final String type0) {
        currentState.addType(type0);
    }
    public final void addType(final Iterable<String> type0) {
        currentState.addType(type0);
    }

    public final void removeType(final CardType.Supertype st) {
        currentState.removeType(st);
    }

    public final void setCreatureTypes(Collection<String> ctypes) {
        currentState.setCreatureTypes(ctypes);
    }

    public final CardTypeView getType() {
        return currentState.getTypeWithChanges();
    }

    public final CardTypeView getOriginalType() {
        return getOriginalType(currentState);
    }
    public final CardTypeView getOriginalType(CardState state) {
        return state.getType();
    }

    public Iterable<ICardChangedType> getChangedCardTypes() {
        // If there are no changed types, just return an empty immutable list, which actually
        // produces a surprisingly large speedup by avoid lots of temp objects and making iteration
        // over the result much faster. (This function gets called a lot!)
        if (changedCardTypesByText().isEmpty() && changedCardTypesCharacterDefining().isEmpty() && changedCardTypes().isEmpty()) {
            return ImmutableList.of();
        }
        return ImmutableList.copyOf(Iterables.concat(
                changedCardTypesByText().values(), // Layer 3
                changedCardTypesCharacterDefining().values(), // Layer 4
                changedCardTypes().values() // Layer 4
            ));
    }

    public boolean clearChangedCardTypes() {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE);   // -Daz.incstatics
        boolean changed = false;

        if (!changedCardTypesByText().isEmpty())
            changed = true;
        changedCardTypesByText().clear();

        final boolean azCdaWas = !changedCardTypesCharacterDefining().isEmpty();
        if (azCdaWas)
            changed = true;
        changedCardTypesCharacterDefining().clear();
        if (azCdaWas) {
            azCdaDirty = true;
            forge.azbridge.Deltas.noteTraits(this);
        }

        if (!changedCardTypes().isEmpty())
            changed = true;
        changedCardTypes().clear();
        if (!azCdaWas && changed) {
            azTypeTouchedReplacements();
        }

        this.updateTypeCache();

        return changed;
    }

    /**
     * The character-defining type table is the one type input the trait caches and the replacement index
     * cannot see (it is not version-wrapped), so only a change to IT takes the trait note (Deltas.noteTraits) -- a new trait generation,
     * every carrier kind re-tested, the index rebuilt. A change to the other type tables already moved the generation
     * (AzVersionedTable) and re-filed the type kinds (the characteristic note, Deltas.noteChars); a type can still decide a rules-host replacement
     * (a planeswalker's), so the card's replacement kind is re-tested and the index rebuilt. The full touch on every
     * removal and clear would discard the card's ability caches each static sweep.
     */
    private void azTypeTouchedReplacements() {
        forge.azbridge.Deltas.noteCarriers(this, 1 << forge.azbridge.ZoneCarriers.REPLACEMENTS);
        forge.azbridge.Deltas.noteGame(getGame(), forge.azbridge.Deltas.G_WALK);
    }

    public boolean clearChangedCardColors() {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.COLOR);   // -Daz.incstatics
        boolean changed = hasChangedCardColors();

        changedCardColorsByText().clear();
        changedCardColorsCharacterDefining().clear();
        changedCardColors().clear();

        return changed;
    }

    public Table<Long, Long, IKeywordsChange> getChangedCardKeywordsByText() {
        return changedCardKeywordsByText();
    }

    public Iterable<? extends IKeywordsChange> getChangedCardKeywordsList(final CardState state) {
        if (changedCardKeywordsByText().isEmpty() && changedCardKeywordsByWord.isEmpty() && changedCardKeywords().isEmpty()) {
            return state.getLandTraitChanges();
        }
        return Iterables.concat(
            changedCardKeywordsByText().values(), // Layer 3
            ImmutableList.of(changedCardKeywordsByWord), // Layer 3
            state.getLandTraitChanges(), // Layer 4
            changedCardKeywords().values() // Layer 6
        );
    }

    public Table<Long, Long, KeywordsChange> getChangedCardKeywords() {
        return changedCardKeywords();
    }

    public void setChangedCardKeywords(Table<Long, Long, KeywordsChange> azSrc) {
        this.changedCardKeywords().clear();
        for (Table.Cell<Long, Long, KeywordsChange> entry : azSrc.cellSet()) {
            this.changedCardKeywords().put(entry.getRowKey(), entry.getColumnKey(), entry.getValue().copy(this, true));
        }
    }

    public final void addChangedCardTypesByText(final CardTypeView addType, final long timestamp, final long staticId) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE);   // -Daz.incstatics
        changedCardTypesByText().put(timestamp, staticId, new StateChangedType(addType));
        updateTypeCache();
    }
    public final boolean removeChangedCardTypesByText(final long timestamp, final long staticId) {
        boolean removed = changedCardTypesByText().remove(timestamp, staticId) != null;
        if (removed) {
            updateTypeCache();
        }
        return removed;
    }

    public final void addChangedCardTypes(final CardType addType, final CardType removeType, final boolean addAllCreatureTypes,
            final Set<RemoveType> remove,
            final long timestamp, final long staticId, final boolean updateView, final boolean cda) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE);   // -Daz.incstatics
        (cda ? changedCardTypesCharacterDefining() : changedCardTypes()).put(timestamp, staticId, new CardChangedType(
                addType, removeType, addAllCreatureTypes, remove));
        if (cda) {
            azCdaDirty = true;
            forge.azbridge.Deltas.noteTraits(this);
        }
        updateTypeCache();
        if (updateView) {
            updateTypesForView();
        }
    }

    public final boolean removeChangedCardTypes(final long timestamp, final long staticId) {
        return removeChangedCardTypes(timestamp, staticId, true);
    }
    public final boolean removeChangedCardTypes(final long timestamp, final long staticId, final boolean updateView) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE);   // -Daz.incstatics
        boolean removed = false;
        removed |= changedCardTypes().remove(timestamp, staticId) != null;
        final boolean azCdaRemoved = changedCardTypesCharacterDefining().remove(timestamp, staticId) != null;
        removed |= azCdaRemoved;
        if (azCdaRemoved) {
            azCdaDirty = true;
            forge.azbridge.Deltas.noteTraits(this);
        } else if (removed) {
            azTypeTouchedReplacements();
        }
        if (removed) {
            updateTypeCache();
            if (updateView)
                updateTypesForView();
        }
        return removed;
    }

    public final void updateTypeCache() {
        this.getCurrentState().updateTypes();
    }

    public boolean hasChangedCardColors() {
        return !changedCardColorsByText().isEmpty() || !changedCardColorsCharacterDefining().isEmpty() || !changedCardColors().isEmpty();
    }

    public void addColorByText(final ColorSet color, final boolean addToColors, final long timestamp, final StaticAbility stAb) {
        changedCardColorsByText().put(timestamp, stAb != null ? stAb.getId() : (long)0, new CardColor(color, addToColors));
        updateColorForView();
    }
    public final void removeColorByText(final long timestampIn, final long staticId) {
        if (changedCardColorsByText().remove(timestampIn, staticId) != null) {
            updateColorForView();
        }
    }

    public final void addColor(final ColorSet color, final boolean addToColors, final long timestamp, final StaticAbility stAb) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.COLOR);   // -Daz.incstatics
        (stAb != null && stAb.isCharacteristicDefining() ? changedCardColorsCharacterDefining() : changedCardColors()).put(
                timestamp, stAb != null ? stAb.getId() : (long)0, new CardColor(color, addToColors)
        );
        updateColorForView();
    }

    public final void removeColor(final long timestampIn, final long staticId) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.COLOR);   // -Daz.incstatics
        boolean removed = false;
        removed |= changedCardColors().remove(timestampIn, staticId) != null;
        removed |= changedCardColorsCharacterDefining().remove(timestampIn, staticId) != null;

        if (removed) {
            updateColorForView();
        }
    }

    public final void setColor(final String... color) {
        setColor(ColorSet.fromNames(color));
    }
    public final void setColor(final ColorSet color) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.COLOUR);
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.COLOR);   // -Daz.incstatics
        currentState.setColor(color);
    }

    public final ColorSet getColor() {
        return getColor(currentState);
    }
    public final ColorSet getColor(CardState state) {
        if (azEmpty(changedCardColorsByText) && azEmpty(changedCardColorsCharacterDefining)
                && azEmpty(changedCardColors)) {
            return ColorSet.fromMask(state.getColor().getColor());
        }
        byte colors = state.getColor().getColor();
        for (final CardColor cc : Iterables.concat(changedCardColorsByText().values(), changedCardColorsCharacterDefining().values(), changedCardColors().values())) {
            if (cc.additional()) {
                colors |= cc.color().getColor();
            } else {
                colors = cc.color().getColor();
            }
        }
        return ColorSet.fromMask(colors);
    }

    private record CardColor(ColorSet color, boolean additional) {

    }

    public final int getCurrentLoyalty() {
        return getCounters(CounterEnumType.LOYALTY);
    }
    public final void setBaseLoyalty(final int n) {
        currentState.setBaseLoyalty(Integer.toString(n));
    }

    public final int getCurrentDefense() {
        return getCounters(CounterEnumType.DEFENSE);
    }
    public final void setBaseDefense(final int n) {
        currentState.setBaseDefense(Integer.toString(n));
    }

    public final Set<Integer> getAttractionLights() {
        return currentState.getAttractionLights();
    }
    public final void setAttractionLights(Set<Integer> attractionLights) {
        currentState.setAttractionLights(attractionLights);
    }

    public final int getBasePower() {
        return currentState.getBasePower();
    }
    public final int getBaseToughness() {
        return currentState.getBaseToughness();
    }
    public final void setBasePower(final int n) {
        if (getBasePower() != n) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        }
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        currentState.setBasePower(n);
    }
    public final void setBaseToughness(final int n) {
        if (getBaseToughness() != n) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        }
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        currentState.setBaseToughness(n);
    }

    // values that are printed on card
    public final String getBasePowerString() {
        return (null == currentState.getBasePowerString()) ? String.valueOf(getBasePower()) : currentState.getBasePowerString();
    }
    public final String getBaseToughnessString() {
        return (null == currentState.getBaseToughnessString()) ? String.valueOf(getBaseToughness()) : currentState.getBaseToughnessString();
    }

    // values that are printed on card
    public final void setBasePowerString(final String s) {
        currentState.setBasePowerString(s);
    }
    public final void setBaseToughnessString(final String s) {
        currentState.setBaseToughnessString(s);
    }

    public final void addCloneState(CardCloneStates states, final long timestamp) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE | forge.azbridge.EventKinds.KW | forge.azbridge.EventKinds.COLOR | forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        clonedStates().put(timestamp, states);
        updateCloneState(true);
        updateWorldTimestamp(timestamp);
    }

    public final boolean removeCloneState(final long timestamp) {
        if (clonedStates().remove(timestamp) != null) {
            updateCloneState(true);
            updateWorldTimestamp(timestamp);
            return true;
        }
        return false;
    }

    public final boolean removeCloneState(final CardTraitBase ctb) {
        boolean changed = false;
        List<Long> toRemove = Lists.newArrayList();
        for (final Entry<Long, CardCloneStates> e : clonedStates().entrySet()) {
            if (ctb.equals(e.getValue().getSource())) {
                toRemove.add(e.getKey());
                changed = true;
            }
        }
        for (final Long l : toRemove) {
            clonedStates().remove(l);
        }
        if (changed) {
            updateCloneState(true);
        }

        return changed;
    }

    public final Card getCloner() {
        CardCloneStates clStates = getLastClonedState();
        if (!isCloned() || clStates == null) {
            return null;
        }
        return clStates.getHost();
    }

    public final boolean removeCloneStates() {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE | forge.azbridge.EventKinds.KW | forge.azbridge.EventKinds.COLOR | forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        if (clonedStates().isEmpty()) {
            return false;
        }
        clonedStates().clear();
        updateCloneState(false);
        return true;
    }

    public final Map<Long, CardCloneStates> getCloneStates() {
        return clonedStates();
    }

    public final void setCloneStates(Map<Long, CardCloneStates> val) {
        clonedStates().clear();
        clonedStates().putAll(val);
        updateCloneState(true);
    }

    private void updateCloneState(final boolean updateView) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.STATE);   // every characteristic and list can differ
        if (isFaceDown()) {
            setState(CardStateName.FaceDown, updateView, true);
        } else {
            setState(getFaceupCardStateName(), updateView, true);
        }
        updateChangedText();
    }

    public final CardStateName getFaceupCardStateName() {
        if (isFlipped() && hasState(CardStateName.Flipped)) {
            return CardStateName.Flipped;
        } else if (isSpecialized()) {
            return getCurrentStateName();
        } else if (backside && isDoubleFaced()) {
            CardStateName stateName = getRules().getSplitType().getChangedStateName();
            if (hasState(stateName)) {
                return stateName;
            }
        } else if (getCurrentStateName() == CardStateName.PreparedSpell) {
            return CardStateName.PreparedSpell;
        }
        return CardStateName.Original;
    }

    private CardCloneStates getLastClonedState() {
        if (clonedStates().isEmpty()) {
            return null;
        }
        return clonedStates().lastEntry().getValue();
    }

    public final Table<Long, Long, Pair<Integer, Integer>> getSetPTTable() {
        return newPT;
    }

    public final void setPTTable(Table<Long, Long, Pair<Integer, Integer>> table) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        if (table.isEmpty()) {
            newPT = AZ_EMPTY_PT;          // copying an empty table: stay on the shared empty one
            return;
        }
        newPT = azPtW(newPT);
        newPT.clear();
        newPT.putAll(table);
    }

    public final Table<Long, Long, Pair<Integer, Integer>> getSetPTCharacterDefiningTable() {
        return newPTCharacterDefining;
    }

    public final void setPTCharacterDefiningTable(Table<Long, Long, Pair<Integer, Integer>> table) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        if (table.isEmpty()) {
            newPTCharacterDefining = AZ_EMPTY_PT;          // copying an empty table: stay on the shared empty one
            return;
        }
        newPTCharacterDefining = azPtW(newPTCharacterDefining);
        newPTCharacterDefining.clear();
        newPTCharacterDefining.putAll(table);
    }

    public final void addNewPTByText(final Integer power, final Integer toughness, final long timestamp, final long staticId) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        newPTText = azPtW(newPTText);
        newPTText.put(timestamp, staticId, Pair.of(power, toughness));
    }
    public final boolean removeNewPTbyText(final long timestamp, final long staticId) {
        final boolean removed = newPTText != AZ_EMPTY_PT && newPTText.remove(timestamp, staticId) != null;
        if (removed) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        }
        return removed;
    }

    public final void addNewPT(final Integer power, final Integer toughness, final long timestamp, final long staticId) {
        addNewPT(power, toughness, timestamp, staticId, false, true);
    }
    public final void addNewPT(final Integer power, final Integer toughness, final long timestamp, final long staticId, final boolean cda, final boolean updateView) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        if (cda) {
            newPTCharacterDefining = azPtW(newPTCharacterDefining);
        } else {
            newPT = azPtW(newPT);
        }
        (cda ? newPTCharacterDefining : newPT).put(timestamp, staticId, Pair.of(power, toughness));
        if (forge.azbridge.PtTrace.ON) {
            forge.azbridge.PtTrace.record(this, "addNewPT " + power + "/" + toughness + (cda ? " cda" : "") + " ts=" + timestamp + " st=" + staticId);
        }
        if (updateView) {
            updatePTforView();
        }
    }

    public final void removeNewPT(final long timestamp, final long staticId) {
        removeNewPT(timestamp, staticId, true);
    }
    public final boolean removeNewPT(final long timestamp, final long staticId, final boolean updateView) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        boolean removed = false;

        removed |= newPT != AZ_EMPTY_PT && newPT.remove(timestamp, staticId) != null;
        removed |= newPTCharacterDefining != AZ_EMPTY_PT && newPTCharacterDefining.remove(timestamp, staticId) != null;
        if (removed) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        }
        if (removed && forge.azbridge.PtTrace.ON) {
            forge.azbridge.PtTrace.record(this, "removeNewPT ts=" + timestamp + " st=" + staticId);
        }

        if (removed && updateView) {
            updatePTforView();
        }
        return removed;
    }

    public Iterable<Pair<Integer, Integer>> getPTIterable() {
        return Iterables.concat(this.newPTText.values(), this.newPTCharacterDefining.values(), this.newPT.values());
    }

    public final boolean clearNewPT() {
        boolean changed = false;
        if (!newPTText.isEmpty()) {
            changed = true;
            newPTText.clear();
        }
        if (!newPTCharacterDefining.isEmpty()) {
            changed = true;
            newPTCharacterDefining.clear();
        }
        if (!newPT.isEmpty()) {
            changed = true;
            newPT.clear();
        }
        if (changed) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        }
        return changed;
    }

    public final int getCurrentPower() {
        if (newPTText.isEmpty() && newPTCharacterDefining.isEmpty() && newPT.isEmpty()) {
            return getBasePower();
        }
        int total = getBasePower();
        for (Pair<Integer, Integer> p : getPTIterable()) {
            if (p.getLeft() != null) {
                total = p.getLeft();
            }
        }
        return total;
    }

    public final StatBreakdown getUnswitchedPowerBreakdown() {
        // 208.3 A noncreature permanent has no power or toughness
        if (isInPlay() && !isCreature()) {
            return new StatBreakdown();
        }
        return new StatBreakdown(getCurrentPower(), getTempPowerBoost(), getPowerBonusFromCounters());
    }
    public final int getUnswitchedPower() {
        return getUnswitchedPowerBreakdown().getTotal();
    }

    public final int getPowerBonusFromCounters() {
        if (!hasCounters()) {
            return 0;
        }
        return getCounters(CounterEnumType.P1P1) + getCounters(CounterEnumType.P1P2) + getCounters(CounterEnumType.P1P0)
                - getCounters(CounterEnumType.M1M1) + 2 * getCounters(CounterEnumType.P2P2) - 2 * getCounters(CounterEnumType.M2M1)
                - 2 * getCounters(CounterEnumType.M2M2) - getCounters(CounterEnumType.M1M0) + 2 * getCounters(CounterEnumType.P2P0);
    }

    // AZ BRIDGE PATCH: the switched-P/T memo. ------------------------------------------------------------------------
    /**
     * Net power and toughness each searched every keyword for the literal switched-P/T keyword on every call, and the
     * combat solver, CombatUtil and the card views ask for them constantly. Whether it is present depends only on the
     * card's keywords: the granted and hidden keyword tables (version-wrapped, so azTraitsKey moves when they change),
     * its counters (keyword counters; the counter version is part of that key)
     * and its state's intrinsic keywords (the state is part of the key). -Daz.switchmemoaudit recomputes on every hit.
     */
    private static final boolean AZ_SWITCH_AUDIT = forge.azbridge.AzFlags.on("switchmemoaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_SWITCH_HITS = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_SWITCH_STALE = new java.util.concurrent.atomic.AtomicLong();
    private long azSwitchKey = Long.MIN_VALUE;
    private boolean azSwitchVal;

    private boolean azPtSwitchedFresh() {
        return getAmountOfKeyword("CARDNAME's power and toughness are switched") % 2 != 0;
    }

    private boolean azPtSwitched() {
        if (!azHiddenKwEmpty()) {
            return azPtSwitchedFresh();
        }
        final long k = azTraitsKey();
        if (k == azSwitchKey) {
            if (AZ_SWITCH_AUDIT) {
                final long h = AZ_SWITCH_HITS.incrementAndGet();
                if (azPtSwitchedFresh() != azSwitchVal && AZ_SWITCH_STALE.incrementAndGet() <= 10) {
                    System.out.println("[switchmemoaudit] STALE " + this + " cached=" + azSwitchVal);
                }
                if ((h & ((1 << 22) - 1)) == 0) {
                    System.out.println("[switchmemoaudit] " + h + " hits audited, " + AZ_SWITCH_STALE.get() + " stale");
                }
            }
            return azSwitchVal;
        }
        final boolean v = azPtSwitchedFresh();
        azSwitchVal = v;
        azSwitchKey = k;
        return v;
    }
    // ------------------------------------------------------------------------------------------------------------------

    public final StatBreakdown getNetPowerBreakdown() {
        if (azPtSwitched()) {
            return getUnswitchedToughnessBreakdown();
        }
        return getUnswitchedPowerBreakdown();
    }
    public final int getNetPower() {
        if (azPtSwitched()) {
            return getUnswitchedToughness();
        }
        return getUnswitchedPower();
    }

    public final int getCurrentToughness() {
        if (newPTText.isEmpty() && newPTCharacterDefining.isEmpty() && newPT.isEmpty()) {
            return getBaseToughness();
        }
        int total = getBaseToughness();
        for (Pair<Integer, Integer> p : getPTIterable()) {
            if (p.getRight() != null) {
                total = p.getRight();
            }
        }
        return total;
    }

    public static class StatBreakdown {
        public final int currentValue;
        public final int tempBoost;
        public final int bonusFromCounters;
        public StatBreakdown() {
            this.currentValue = 0;
            this.tempBoost = 0;
            this.bonusFromCounters = 0;
        }
        public StatBreakdown(int currentValue, int tempBoost, int bonusFromCounters) {
            this.currentValue = currentValue;
            this.tempBoost = tempBoost;
            this.bonusFromCounters = bonusFromCounters;
        }
        public int getTotal() {
            return currentValue + tempBoost + bonusFromCounters;
        }
        @Override
        public String toString() {
            return TextUtil.concatWithSpace("c:"+ currentValue,"tb:"+ tempBoost,"bfc:"+ bonusFromCounters);
        }
    }

    public final StatBreakdown getUnswitchedToughnessBreakdown() {
        // 208.3 A noncreature permanent has no power or toughness
        if (isInPlay() && !isCreature()) {
            return new StatBreakdown();
        }
        return new StatBreakdown(getCurrentToughness(), getTempToughnessBoost(), getToughnessBonusFromCounters());
    }
    public final int getUnswitchedToughness() {
        return getUnswitchedToughnessBreakdown().getTotal();
    }

    public final int getToughnessBonusFromCounters() {
        if (!hasCounters()) {
            return 0;
        }
        return getCounters(CounterEnumType.P1P1) + 2 * getCounters(CounterEnumType.P1P2) - getCounters(CounterEnumType.M1M1)
                + getCounters(CounterEnumType.P0P1) - 2 * getCounters(CounterEnumType.M0M2) + 2 * getCounters(CounterEnumType.P2P2)
                - getCounters(CounterEnumType.M0M1) - getCounters(CounterEnumType.M2M1) - 2 * getCounters(CounterEnumType.M2M2)
                + 2 * getCounters(CounterEnumType.P0P2);
    }

    public final StatBreakdown getNetToughnessBreakdown() {
        if (azPtSwitched()) {
            return getUnswitchedPowerBreakdown();
        }
        return getUnswitchedToughnessBreakdown();
    }
    public final int getNetToughness() {
        return getNetToughnessBreakdown().getTotal();
    }

    public final boolean toughnessAssignsDamage() {
        return StaticAbilityCombatDamageToughness.combatDamageToughness(this);
    }

    public final boolean assignNoCombatDamage() {
        return StaticAbilityAssignNoCombatDamage.assignNoCombatDamage(this);
    }

    // How much combat damage does the card deal
    public final int getNetCombatDamage() {
        return assignNoCombatDamage() ? 0 : (toughnessAssignsDamage() ? getNetToughnessBreakdown() : getNetPowerBreakdown()).getTotal();
    }

    // for cards like Giant Growth, etc.
    public final int getTempPowerBoost() {
        if (boostPT.isEmpty()) {
            return 0;
        }
        return boostPT.values().stream().mapToInt(Pair::getLeft).sum();
    }

    public final int getTempToughnessBoost() {
        if (boostPT.isEmpty()) {
            return 0;
        }
        return boostPT.values().stream().mapToInt(Pair::getRight).sum();
    }

    public void addPTBoost(final int power, final int toughness, final long timestamp, final long staticId) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        boostPT = azPtW(boostPT);
        boostPT.put(timestamp, staticId, Pair.of(power, toughness));
        if (forge.azbridge.PtTrace.ON) {
            forge.azbridge.PtTrace.record(this, "addPTBoost " + power + "/" + toughness + " ts=" + timestamp + " st=" + staticId);
        }
    }

    public boolean removePTBoost(final long timestamp, final long staticId) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        final boolean removed = boostPT != AZ_EMPTY_PT && boostPT.remove(timestamp, staticId) != null;
        if (removed) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        }
        if (removed && forge.azbridge.PtTrace.ON) {
            forge.azbridge.PtTrace.record(this, "removePTBoost ts=" + timestamp + " st=" + staticId);
        }
        return removed;
    }

    public Table<Long, Long, Pair<Integer, Integer>> getPTBoostTable() {
        return ImmutableTable.copyOf(boostPT);
    }

    public void setPTBoost(Table<Long, Long, Pair<Integer, Integer>> table) {
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PT);
        if (table.isEmpty()) {
            this.boostPT = AZ_EMPTY_PT;          // copying an empty table: stay on the shared empty one
            return;
        }
        this.boostPT = azPtW(this.boostPT);
        this.boostPT.clear();
        boostPT.putAll(table);
    }

    public List<String> getDraftActions() {
        return draftActions();
    }

    public void addDraftAction(String s) {
        draftActions().add(s);
    }

    private int intensity = 0;
    public final void addIntensity(final int n) {
        intensity += n;
        view.updateIntensity(this);
    }
    public final int getIntensity(boolean total) {
        if (total && hasKeyword(Keyword.STARTING_INTENSITY)) {
            return getKeywordMagnitude(Keyword.STARTING_INTENSITY) + intensity;
        }
        return intensity;
    }
    public final void setIntensity(final int n) { intensity = n; }
    public final boolean hasIntensity() {
        return intensity > 0;
    }

    private List<PerpetualInterface> perpetual = new ArrayList<>();
    public final boolean hasPerpetual() {
        return !perpetual.isEmpty();
    }
    public final List<PerpetualInterface> getPerpetual() {
        return perpetual;
    }

    public final void addPerpetual(PerpetualInterface p) {
        perpetual.add(p);
    }

    public final void removePerpetual(final long timestamp) {
        PerpetualInterface toRemove = null;
        for (PerpetualInterface p : perpetual) {
            if (p.getTimestamp() == timestamp) {
                toRemove = p;
                break;
            }
        }
        perpetual.remove(toRemove);
    }

    public final void setPerpetual(final Card oldCard) {
        setPerpetual(oldCard, true);
    }

    public final void setPerpetual(final Card oldCard, boolean applyEffects) {
        perpetual = oldCard.getPerpetual();
        if (applyEffects) {
            for (PerpetualInterface p : perpetual) {
                p.applyEffect(this);
            }
        }
    }

    public final boolean isUntapped() {
        return !tapped;
    }
    public final boolean isTapped() {
        return tapped;
    }
    // AZ BRIDGE PATCH (-Daz.tricktrace, diagnostics): cards of one game copy whose tapping or leaving play is printed
    // with the stack that did it
    public static final ThreadLocal<java.util.Set<Card>> AZ_WATCH = new ThreadLocal<>();
    private static final boolean AZ_WATCH_ON = forge.azbridge.AzFlags.on("tricktrace");

    private void azWatched(String what) {
        final java.util.Set<Card> w = AZ_WATCH.get();
        if (w != null && w.contains(this)) {
            final StringBuilder sb = new StringBuilder("  [watched] " + this + " " + what + " on game " + game.getId());
            final StackTraceElement[] fr = new Throwable().getStackTrace();
            for (int i = 2; i < Math.min(fr.length, 34); i++) {
                sb.append(" < ").append(fr[i].getClassName().replaceAll(".*[.]", "")).append('.').append(fr[i].getMethodName())
                        .append(':').append(fr[i].getLineNumber());
            }
            System.out.println(sb);
        }
    }

    public final void setTapped(boolean tapped0) {
        forge.azbridge.Deltas.notePreserve(this);   // no last-state snapshot
        if (tapped == tapped0) { return; }
        if (AZ_WATCH_ON && tapped0) {
            azWatched("tapped");
        }
        tapped = tapped0;
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.TAPPED);
        forge.azbridge.Deltas.noteGame(game, forge.azbridge.Deltas.G_SCOPE);   // a direct setTapped fires no event
        view.updateTapped(this);
    }

    public final boolean canTap() {
        return canTap(false);
    }
    public final boolean canTap(boolean attacker) {
        if (tapped) { return false; }

        // Check replacement effects
        Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(this);
        repParams.put(AbilityKey.IsCombat, attacker); // right name for parameter?
        return !getGame().getReplacementHandler().cantHappenCheck(ReplacementType.Tap, repParams);
    }

    public final boolean tap(boolean tapAnimation, SpellAbility cause, Player tapper) {
        return tap(false, tapAnimation, cause, tapper);
    }
    public final boolean tap(boolean attacker, boolean tapAnimation, SpellAbility cause, Player tapper) {
        if (tapped) { return false; }

        // Run replacement effects
        Map<AbilityKey, Object> repParams = AbilityKey.mapFromAffected(this);
        repParams.put(AbilityKey.IsCombat, attacker); // right name for parameter?

        switch (getGame().getReplacementHandler().run(ReplacementType.Tap, repParams)) {
        case NotReplaced:
            break;
        case Updated:
            break;
        default:
            return false;
        }

        final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);
        runParams.put(AbilityKey.Attacker, attacker);
        runParams.put(AbilityKey.Cause, cause);
        runParams.put(AbilityKey.Player, tapper);
        runParams.put(AbilityKey.FirstTime, tappedThisTurn == 0);
        runParams.put(AbilityKey.CostStack, getGame().costPaymentStack);
        runParams.put(AbilityKey.IndividualCostPaymentInstance, getGame().costPaymentStack.peek());
        getGame().getTriggerHandler().runTrigger(TriggerType.Taps, runParams, false);

        tappedThisTurn++;

        setTapped(true);
        view.updateNeedsTapAnimation(tapAnimation);
        getGame().fireEvent(new GameEventCardTapped(this, true));
        return true;
    }

    public final boolean canUntap(Player phase, boolean predict) {
        if (!predict && !tapped) { return false; }
        if (phase != null && isExertedBy(phase)) {
            return false;
        }
        if (phase != null && hasKeyword("This card doesn't untap during your next untap step.")) {
            return false;
        }
        Map<AbilityKey, Object> runParams = AbilityKey.mapFromAffected(this);
        runParams.put(AbilityKey.Player, phase);
        return !getGame().getReplacementHandler().cantHappenCheck(ReplacementType.Untap, runParams);
    }

    public final boolean untap() {
        return untap(null);
    }
    public final boolean untap(Player phase) {
        if (!tapped) { return false; }
        if (phase != null && isExertedBy(phase)) {
            return false;
        }

        Map<AbilityKey, Object> runParams = AbilityKey.mapFromAffected(this);
        runParams.put(AbilityKey.Player, phase);
        if (getGame().getReplacementHandler().run(ReplacementType.Untap, runParams) != ReplacementResult.NotReplaced) {
            return false;
        }

        getGame().getTriggerHandler().runTrigger(TriggerType.Untaps, AbilityKey.mapFromCard(this), false);

        runUntapCommands();
        setTapped(false);
        view.updateNeedsUntapAnimation(true);
        getGame().fireEvent(new GameEventCardTapped(this, false));
        return true;
    }

    public final SpellAbility getSpellAbilityForStaticAbility(final String str, final StaticAbility stAb) {
        SpellAbility result = storedSpellAbility().get(stAb, str);
        if (!canUseCachedTrait(result, stAb)) {
            result = AbilityFactory.getAbility(str, this, stAb);
            // apply text changes from the statics host
            result.changeTextIntrinsic(stAb.getChangedTextColors(), stAb.getChangedTextTypes());
            result.setIntrinsic(false);
            result.setGrantorStatic(stAb);
            storedSpellAbility().put(stAb, str, result);
        }
        return result;
    }

    public final Trigger getTriggerForStaticAbility(final String str, final StaticAbility stAb) {
        Trigger result = storedTrigger().get(stAb, str);
        if (!canUseCachedTrait(result, stAb)) {
            result = TriggerHandler.parseTrigger(str, this, false, stAb);
            // apply text changes from the statics host
            result.changeTextIntrinsic(stAb.getChangedTextColors(), stAb.getChangedTextTypes());
            storedTrigger().put(stAb, str, result);
        }
        return result;
    }

    public final Trigger addTriggerForStaticAbility(final Trigger trig, final StaticAbility stAb) {
        String str = trig.toString() + trig.getId();
        Trigger result = storedTrigger().get(stAb, str);
        if (result == null) {
            SpellAbility ab = null;
            if (trig.hasParam("Execute") && trig.getOverridingAbility() != null) {
                ab = storedAbilityForTrigger().get(stAb, trig.getOverridingAbility());
                if (ab == null) {
                    ab = trig.getOverridingAbility().copy(this, false);
                    storedAbilityForTrigger().put(stAb, trig.getOverridingAbility(), ab);
                }
            }
            result = trig.copy(this, false, false, ab);
            storedTrigger().put(stAb, str, result);
        }
        return result;
    }

    public void setStoredReplacements(Table<StaticAbility, String, ReplacementEffect> table) {
        storedReplacementEffect().clear();
        for (Table.Cell<StaticAbility, String, ReplacementEffect> c : table.cellSet()) {
            storedReplacementEffect().put(c.getRowKey(), c.getColumnKey(), c.getValue().copy(this, true));
        }
    }

    public final Table<StaticAbility, String, ReplacementEffect> getStoredReplacements() {
        return storedReplacementEffect();
    }

    public final ReplacementEffect getReplacementEffectForStaticAbility(final String str, final StaticAbility stAb) {
        ReplacementEffect result = storedReplacementEffect().get(stAb, str);
        if (!canUseCachedTrait(result, stAb)) {
            result = ReplacementHandler.parseReplacement(str, this, false, stAb);
            // apply text changes from the statics host
            result.changeTextIntrinsic(stAb.getChangedTextColors(), stAb.getChangedTextTypes());
            storedReplacementEffect().put(stAb, str, result);
        }
        return result;
    }

    public final StaticAbility getStaticAbilityForStaticAbility(final String str, final StaticAbility stAb) {
        StaticAbility result = storedStaticAbility().get(stAb, str);
        if (!canUseCachedTrait(result, stAb)) {
            result = StaticAbility.create(str, this, stAb.getCardState(), false);
            // apply text changes from the statics host
            result.changeTextIntrinsic(stAb.getChangedTextColors(), stAb.getChangedTextTypes());
            storedStaticAbility().put(stAb, str, result);
        }
        return result;
    }

    public final SpellAbility getSpellAbilityForStaticAbilityByText(final SpellAbility sa, final StaticAbility stAb) {
        SpellAbility result = storedSpellAbililityByText().get(stAb, sa);
        if (result == null) {
            result = sa.copy(this, false);
            result.setOriginalAbility(sa); // need to be set to get the Once Per turn Clause correct
            result.setGrantorStatic(stAb);
            result.setIntrinsic(true); // needs to be changed by CardTextChanges
            storedSpellAbililityByText().put(stAb, sa, result);
        }
        return result;
    }

    public final SpellAbility getSpellAbilityForStaticAbilityGainedByText(final String str, final StaticAbility stAb) {
        SpellAbility result = storedSpellAbililityGainedByText().get(stAb, str);
        if (result == null) {
            result = AbilityFactory.getAbility(str, this, stAb);
            result.setIntrinsic(true); // needs to be affected by Text
            result.setGrantorStatic(stAb);
            storedSpellAbililityGainedByText().put(stAb, str, result);
        }
        return result;
    }

    public final Trigger getTriggerForStaticAbilityByText(final Trigger tr, final StaticAbility stAb) {
        Trigger result = storedTriggerByText().get(stAb, tr);
        if (result == null) {
            result = tr.copy(this, false);
            result.setIntrinsic(true); // needs to be changed by CardTextChanges
            storedTriggerByText().put(stAb, tr, result);
        }
        return result;
    }

    public final ReplacementEffect getReplacementEffectForStaticAbilityByText(final ReplacementEffect re, final StaticAbility stAb) {
        ReplacementEffect result = storedReplacementEffectByText().get(stAb, re);
        if (result == null) {
            result = re.copy(this, false);
            result.setIntrinsic(true); // needs to be changed by CardTextChanges
            storedReplacementEffectByText().put(stAb, re, result);
        }
        return result;
    }

    public final StaticAbility getStaticAbilityForStaticAbilityByText(final StaticAbility st, final StaticAbility stAb) {
        StaticAbility result = storedStaticAbilityByText().get(stAb, st);
        if (result == null) {
            result = st.copy(this, false);
            result.setIntrinsic(true); // needs to be changed by CardTextChanges
            storedStaticAbilityByText().put(stAb, st, result);
        }
        return result;
    }

    public final KeywordInterface getKeywordForStaticAbilityByText(final KeywordInterface ki, final StaticAbility stAb, long idx) {
        Triple<String, Long, Long> triple = Triple.of(ki.getOriginal(), (long)stAb.getId(), idx);
        KeywordInterface result = storedKeywordByText().get(triple);
        if (result == null) {
            result = ki.copy(this, false);
            result.setStatic(stAb);
            result.setIdx(idx);
            result.setIntrinsic(true);
            storedKeywordByText().put(triple, result);
        }
        return result;
    }

    private boolean canUseCachedTrait(CardTraitBase cached, CardTraitBase stAb) {
        if (cached == null) {
            return false;
        }
        return cached.getChangedTextColors().equals(stAb.getChangedTextColors()) && cached.getChangedTextTypes().equals(stAb.getChangedTextTypes());
    }

    public final Table<Long, Long, CardTraitChanges> getChangedCardTraitsByText() {
        return changedCardTraitsByText();
    }
    public final void setChangedCardTraitsByText(Table<Long, Long, CardTraitChanges> changes) {
        changedCardTraitsByText().clear();
        for (Table.Cell<Long, Long, CardTraitChanges> e : changes.cellSet()) {
            changedCardTraitsByText().put(e.getRowKey(), e.getColumnKey(), e.getValue().copy(this, true));
        }
    }
    public final void addChangedCardTraitsByText(Collection<SpellAbility> spells,
            Collection<Trigger> trigger, Collection<ReplacementEffect> replacements, Collection<StaticAbility> statics, long timestamp, long staticId) {
        changedCardTraitsByText().put(timestamp, staticId, new CardTraitChanges(
            spells, trigger, replacements, statics, e -> true
        ));

        // setting card traits via text, does overwrite any other word change effects?
        this.changedTextColors.addEmpty(timestamp, staticId);
        this.changedTextTypes.addEmpty(timestamp, staticId);
        updateChangedText();
    }

    public final ICardTraitChanges addChangedCardTraits(Collection<SpellAbility> spells,
            Collection<Trigger> trigger, Collection<ReplacementEffect> replacements, Collection<StaticAbility> statics,
            Predicate<CardTraitBase> remove, long timestamp, long staticId) {
        return addChangedCardTraits(spells, trigger, replacements, statics, remove, timestamp, staticId, true);
    }
    public final ICardTraitChanges addChangedCardTraits(Collection<SpellAbility> spells,
            Collection<Trigger> trigger, Collection<ReplacementEffect> replacements, Collection<StaticAbility> statics,
            Predicate<CardTraitBase> remove, long timestamp, long staticId, boolean updateView) {
        CardTraitChanges result = new CardTraitChanges(
            spells, trigger, replacements, statics, remove
        );
        return addChangedCardTraits(result, timestamp, staticId, updateView);
    }
    public final ICardTraitChanges addChangedCardTraits(ICardTraitChanges changes, long timestamp, long staticId, boolean updateView) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.KW);   // -Daz.incstatics
        // An effect (staticId 0: a resolved Animate's "loses all abilities", a granted ability) adds or removes this
        // card's statics in place, which the incremental sweep's walk must collect again; a static's own grant is
        // re-derived by the sweep that makes it, so marking those would force a walk after every sweep
        if (staticId == 0) {
            forge.azbridge.Deltas.noteStaticSet(this);
        }
        changedCardTraits().put(timestamp, staticId, changes);
        if (updateView) {
            updateAbilityTextForView();
        }
        return changes;
    }

    public final boolean removeChangedCardTraits(long timestamp, long staticId) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.KW);   // -Daz.incstatics
        if (staticId == 0) {
            forge.azbridge.Deltas.noteStaticSet(this);   // see addChangedCardTraits
        }
        return changedCardTraits().remove(timestamp, staticId) != null;
    }
    public final boolean removeChangedCardTraitsByText(long timestamp, long staticId) {
        return changedCardTraitsByText().remove(timestamp, staticId) != null;
    }

    public Iterable<? extends ICardTraitChanges> getChangedCardTraitsList(CardState state) {
        if (changedCardTraitsByText().isEmpty() && changedCardTraits().isEmpty()) {
            return state.getLandTraitChanges();
        }
        return Iterables.<ICardTraitChanges>concat(
            changedCardTraitsByText().values(), // Layer 3
            state.getLandTraitChanges(), // Layer 4
            changedCardTraits().values() // Layer 6
        );
    }

    public final Table<Long, Long, ICardTraitChanges> getChangedCardTraits() {
        return changedCardTraits();
    }

    public final void setChangedCardTraits(Table<Long, Long, ICardTraitChanges> changes) {
        changedCardTraits().clear();
        for (Table.Cell<Long, Long, ICardTraitChanges> e : changes.cellSet()) {
            changedCardTraits().put(e.getRowKey(), e.getColumnKey(), e.getValue().copy(this, true));
        }
    }

    public boolean clearChangedCardTraits() {
        boolean changed = false;
        if (!changedCardTraitsByText().isEmpty()) {
            changed = true;
        }
        changedCardTraitsByText().clear();
        if (!changedCardTraits().isEmpty()) {
            changed = true;
        }
        changedCardTraits().clear();
        return changed;
    }

    // keywords are like flying, fear, first strike, etc...
    public final List<KeywordInterface> getKeywords() {
        return getKeywords(currentState);
    }
    public final List<KeywordInterface> getKeywords(CardState state) {
        ListKeywordVisitor visitor = new ListKeywordVisitor();
        visitKeywords(state, visitor);
        return visitor.getKeywords();
    }
    // Allows traversing the card's keywords without needing to concat a bunch
    // of lists. Optimizes common operations such as hasKeyword().
    public final void visitKeywords(CardState state, Visitor<KeywordInterface> visitor) {
        visitUnhiddenKeywords(state, visitor);
    }

    @Override
    public final boolean hasKeyword(Keyword keyword) {
        return hasKeyword(keyword, currentState);
    }
    public final boolean hasKeyword(Keyword key, CardState state) {
        return state.hasKeyword(key);
    }

    @Override
    public final boolean hasKeyword(String keyword) {
        return hasKeyword(keyword, currentState);
    }
    // AZ BRIDGE PATCH: the keyword memo. ----------------------------------------------------------------------------
    /**
     * String keyword queries (hasKeyword, getAmountOfKeyword) walked the hidden keyword table and every unhidden keyword
     * with a fresh visitor on every call, and the combat solver, the encoder, CombatUtil and state-based checks ask them
     * constantly. On the card's CURRENT state the answer depends only on its keywords: the granted and hidden keyword
     * tables are version-wrapped (azTraitsKey moves when they change) and the state is part of that key. So answers are
     * memoised per card until the key moves. -Daz.kwmemoaudit recomputes every hit.
     */
    private static final boolean AZ_KW_AUDIT = forge.azbridge.AzFlags.on("kwmemoaudit");
    public static final java.util.concurrent.atomic.AtomicLong AZ_KW_HITS = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_KW_STALE = new java.util.concurrent.atomic.AtomicLong();
    private long azKwKey = Long.MIN_VALUE;
    private java.util.HashMap<String, Boolean> azHasKw;
    private java.util.HashMap<String, Integer> azAmountKw;

    /**
     * A game copy's card takes its source's keyword and switched-P/T answers, once the copy is assembled
     * (GameSnapshot), under the copy's own key -- the copy holds the same keywords as its source then, and any later change
     * to the copy moves its key and drops them as for any card. Only answers valid at the source's current key move, and
     * only between cards with no hidden extrinsic keywords (the memos' own condition). kwmemoaudit / switchmemoaudit
     * recompute every hit, these included.
     */
    public void azPullForward(final Card src) {
        if (src.currentStateName != currentStateName || !src.azHiddenKwEmpty() || !azHiddenKwEmpty()
                || !azSameKeywordText(src.currentState.getCachedKeywords(), currentState.getCachedKeywords())) {
            return;
        }
        final long sk = src.azTraitsKey();
        final long k = azTraitsKey();
        if (src.azKwKey == sk) {
            azKwKey = k;
            azHasKw = src.azHasKw == null ? null : new java.util.HashMap<>(src.azHasKw);
            azAmountKw = src.azAmountKw == null ? null : new java.util.HashMap<>(src.azAmountKw);
        }
        if (src.azSwitchKey == sk) {
            azSwitchKey = k;
            azSwitchVal = src.azSwitchVal;
        }
    }

    /**
     * The keys are change counters, valid only on the object that counted, so an answer moves only if the copy holds the
     * keywords it was computed from: its layer-built keyword cache need not have been rebuilt like the source's.
     */
    private static boolean azSameKeywordText(final KeywordCollection a, final KeywordCollection b) {
        if (a.size() != b.size()) {
            return false;
        }
        final java.util.Iterator<KeywordInterface> j = b.iterator();
        for (final KeywordInterface k : a) {
            if (!j.hasNext() || !k.getOriginal().equals(j.next().getOriginal())) {
                return false;
            }
        }
        return !j.hasNext();
    }

    /** each of this copy's states takes the same-named state's cached lists of {@code src}. */
    public void azPullLists(final Card src, final java.util.IdentityHashMap<Object, Object> map) {
        for (final CardStateName n : src.getStates()) {
            if (hasState(n)) {
                getState(n).azPullForward(src.getState(n), map);
            }
        }
    }

    /** The memo maps for the current key, emptied when the key has moved. */
    private boolean azKwFresh() {
        final long k = azTraitsKey();
        if (k != azKwKey) {
            azKwKey = k;
            if (azHasKw != null) {
                azHasKw.clear();
            }
            if (azAmountKw != null) {
                azAmountKw.clear();
            }
            return false;
        }
        return true;
    }

    private static void azKwAudit(final Object cached, final Object fresh, final Card c, final String k) {
        final long h = AZ_KW_HITS.incrementAndGet();
        if (!cached.equals(fresh) && AZ_KW_STALE.incrementAndGet() <= 10) {
            System.out.println("[kwmemoaudit] STALE " + c + " keyword=" + k + " cached=" + cached + " fresh=" + fresh);
        }
        if ((h & ((1 << 22) - 1)) == 0) {
            System.out.println("[kwmemoaudit] " + h + " hits audited, " + AZ_KW_STALE.get() + " stale");
        }
    }

    /**
     * True when this card has no hidden extrinsic keywords. The memos are used only then: those keywords live in lists
     * INSIDE the table's cells, and removeHiddenExtrinsicKeyword edits a list in place (no table write, so no version
     * bump), and copyFrom shares the same list objects between two cards -- so a card holding any may change keywords
     * without its key moving. Nearly every card holds none.
     */
    private boolean azHiddenKwEmpty() {
        return hiddenExtrinsicKeywords == null || hiddenExtrinsicKeywords.isEmpty();
    }

    public final boolean hasKeyword(String keyword, CardState state) {
        if (state == currentState && azHiddenKwEmpty()) {
            azKwFresh();
            final Boolean hit = azHasKw == null ? null : azHasKw.get(keyword);
            if (hit != null) {
                if (AZ_KW_AUDIT) {
                    azKwAudit(hit, azHasKeywordFresh(keyword, state), this, keyword);
                }
                return hit;
            }
            final boolean v = azHasKeywordFresh(keyword, state);
            if (azHasKw == null) {
                azHasKw = new java.util.HashMap<>();
            }
            azHasKw.put(keyword, v);
            return v;
        }
        return azHasKeywordFresh(keyword, state);
    }

    private boolean azHasKeywordFresh(String keyword, CardState state) {
        if (keyword.startsWith("HIDDEN")) {
            keyword = keyword.substring(7);
        }
        // Read the field, not the accessor: the accessor CREATES the table, and a query must not allocate one.
        if (hiddenExtrinsicKeywords == null) {
            HasKeywordVisitor visitor = new HasKeywordVisitor(keyword, false);
            visitKeywords(state, visitor);
            return visitor.getResult();
        }

        // shortcut for hidden keywords
        for (List<String> kw : this.hiddenExtrinsicKeywords().values()) {
            if (kw.contains(keyword)) {
                return true;
            }
        }

        HasKeywordVisitor visitor = new HasKeywordVisitor(keyword, false);
        visitKeywords(state, visitor);
        return visitor.getResult();
    }

    public final void updateKeywords() {
        getCurrentState().getView().updateKeywords(this, getCurrentState());
        // for Zilortha
        getView().updateLethalDamage(this);
    }

    public final void addChangedCardKeywords(final List<String> keywords, final List<String> removeKeywords,
            final boolean removeAllKeywords, final long timestamp, final StaticAbility st) {
        addChangedCardKeywords(keywords, removeKeywords, removeAllKeywords, timestamp, st, true);
    }
    public final void addChangedCardKeywords(final List<String> keywords, final List<String> removeKeywords,
            final boolean removeAllKeywords, final long timestamp, final StaticAbility st, final boolean updateView) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.KW);   // -Daz.incstatics
        List<KeywordInterface> kws = Lists.newArrayList();
        if (keywords != null) {
            long idx = 1;
            for (String kw : keywords) {
                // CR 113.11
                boolean canHave = true;
                for (Keyword cantKW : getCantHaveKeyword()) {
                    if (kw.startsWith(cantKW.toString())) {
                        canHave = false;
                        break;
                    }
                }
                if (canHave) {
                    kws.add(getKeywordForStaticAbility(kw, st, idx));
                }
                idx++;
            }
        }

        final KeywordsChange newCks = new KeywordsChange(kws, removeKeywords, removeAllKeywords);
        changedCardKeywords().put(timestamp, st == null ? 0l : st.getId(), newCks);

        if (updateView) {
            updateKeywords();
        }
    }

    public final KeywordInterface getKeywordForStaticAbility(String kw, final StaticAbility st, final long idx) {
        KeywordInterface result;
        long staticId = st == null ? 0 : st.getId();
        Triple<String, Long, Long> triple = Triple.of(kw, staticId, idx);
        if (staticId < 1 || !storedKeywords().containsKey(triple)) {
            result = Keyword.getInstance(kw);
            result.setStatic(st);
            result.setIdx(idx);
            result.createTraits(this, false);
            if (staticId > 0) {
                storedKeywords().put(triple, result);
            }
        } else {
            result = storedKeywords().get(triple);
        }
        return result;
    }

    public final void addKeywordForStaticAbility(KeywordInterface kw) {
        if (kw.getStatic() != null) {
            storedKeywords().put(Triple.of(kw.getOriginal(), (long)kw.getStatic().getId(), kw.getIdx()), kw);
        }
    }

    public Map<Triple<String, Long, Long>, KeywordInterface> getStoredKeywords() {
        return storedKeywords();
    }

    public void setStoredKeywords(Map<Triple<String, Long, Long>, KeywordInterface> map, boolean lki) {
        storedKeywords().clear();
        for (Map.Entry<Triple<String, Long, Long>, KeywordInterface> e : map.entrySet()) {
            storedKeywords().put(e.getKey(), getCopyForStoredKeyword(e, lki));
        }
    }

    private KeywordInterface getCopyForStoredKeyword(Map.Entry<Triple<String, Long, Long>, KeywordInterface> e, boolean lki) {
        // for performance check if we already copied this
        if (lki) {
            for (KeywordsChange kc : changedCardKeywords().column(e.getKey().getMiddle()).values()) {
                // same static id
                for (KeywordInterface kw : kc.getKeywords()) {
                    if (kw.getOriginal().equals(e.getValue().getOriginal())) {
                        // same kw
                        return kw;
                    }
                }
            }
        }

        return e.getValue().copy(this, lki);
    }

    public final void addChangedCardKeywordsByText(final List<KeywordInterface> keywords, final long timestamp, final long staticId, final boolean updateView) {
        // keywords should already created for Card, so no addKeywordsToCard
        // this one is done for Volrath's Shapeshifter which replaces all the card text
        changedCardKeywordsByText().put(timestamp, staticId, new KeywordsChange(keywords, ImmutableList.<KeywordInterface>of(), true));

        if (updateView) {
            updateKeywords();
        }
    }

    public void setChangedCardKeywordsByText(Table<Long, Long, IKeywordsChange> azSrc) {
        this.changedCardKeywordsByText().clear();
        for (Table.Cell<Long, Long, IKeywordsChange> entry : azSrc.cellSet()) {
            this.changedCardKeywordsByText().put(entry.getRowKey(), entry.getColumnKey(), entry.getValue().copy(this, true));
        }
    }

    public final void addChangedCardKeywordsInternal(
        final Collection<KeywordInterface> keywords, final Collection<KeywordInterface> removeKeywords,
        final boolean removeAllKeywords,
        final long timestamp, final StaticAbility st, final boolean updateView) {
        final KeywordsChange newCks = new KeywordsChange(keywords, removeKeywords, removeAllKeywords);
        long staticId = st == null ? 0 : st.getId();
        changedCardKeywords().put(timestamp, staticId, newCks);

        if (updateView) {
            updateKeywords();
        }
    }

    public final boolean removeChangedCardKeywords(final long timestamp, final long staticId) {
        return removeChangedCardKeywords(timestamp, staticId, true);
    }
    public final boolean removeChangedCardKeywords(final long timestamp, final long staticId, final boolean updateView) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.KW);   // -Daz.incstatics
        boolean changed = false;
        changed |= changedCardKeywords().remove(timestamp, staticId) != null;
        changed |= changedCardKeywordsByText().remove(timestamp, staticId) != null;
        if (updateView) {
            updateKeywords();
        }
        return changed;
    }
    public final boolean removeChangedCardKeywordsByText(final long timestamp, final long staticId) {
        return changedCardKeywordsByText().remove(timestamp, staticId) != null;
    }

    public boolean clearChangedCardKeywords() {
        return clearChangedCardKeywords(false);
    }
    public final boolean clearChangedCardKeywords(final boolean updateView) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.KW);   // -Daz.incstatics
        boolean changed = false;
        if (!changedCardKeywordsByText().isEmpty()) {
            changed = true;
        }
        changedCardKeywordsByText().clear();
        if (!changedCardKeywords().isEmpty()) {
            changed = true;
        }
        changedCardKeywords().clear();
        if (changed && updateView) {
            updateKeywords();
        }
        return changed;
    }

    public boolean clearStaticChangedCardKeywords(final boolean updateView) {
        // remove all keywords which are done by static ability, where the staticId isn't 0 (these are currently pump or animate effects)
        boolean changed = changedCardKeywords().columnKeySet().retainAll(ImmutableList.of((long)0));
        if (changed && updateView) {
            updateKeywords();
        }
        return changed;
    }

    // Hidden keywords will be left out
    public final KeywordCollection getUnhiddenKeywords() {
        return getUnhiddenKeywords(currentState);
    }
    public final KeywordCollection getUnhiddenKeywords(CardState state) {
        return state.getCachedKeywords();
    }

    public final void updateKeywordsCache() {
        updateKeywordsCache(getCurrentState());
    }
    public final void updateKeywordsCache(final CardState state) {
        KeywordCollection keywords = new KeywordCollection();

        // Layer 1
        keywords.insertAll(state.getIntrinsicKeywords());
        if (state.getStateName().equals(CardStateName.Original)) {
            if (hasState(CardStateName.LeftSplit)) {
                keywords.insertAll(getState(CardStateName.LeftSplit).getIntrinsicKeywords());
            }
            if (hasState(CardStateName.RightSplit)) {
                keywords.insertAll(getState(CardStateName.RightSplit).getIntrinsicKeywords());
            }
        }

        keywords.applyChanges(getChangedCardKeywordsList(state));

        // remove Can't have keywords
        for (Keyword k : getCantHaveKeyword()) {
            keywords.removeAll(k);
        }

        state.setCachedKeywords(keywords);
    }
    private void visitUnhiddenKeywords(CardState state, Visitor<KeywordInterface> visitor) {
        for (KeywordInterface kw : getUnhiddenKeywords(state)) {
            if (!visitor.visit(kw)) {
                return;
            }
        }
    }

    public final KeywordInterface addIntrinsicKeyword(final String s) {
        KeywordInterface inst = currentState.addIntrinsicKeyword(s, true);
        if (inst != null) {
            updateKeywords();
        }
        return inst;
    }

    public final void addIntrinsicKeywords(final Iterable<String> s) {
        addIntrinsicKeywords(s, true);
    }
    public final void addIntrinsicKeywords(final Iterable<String> s, boolean initTraits) {
        if (currentState.addIntrinsicKeywords(s, initTraits)) {
            updateKeywords();
        }
    }

    public final void removeIntrinsicKeyword(final Keyword k) {
        if (currentState.removeIntrinsicKeyword(k)) {
            updateKeywords();
        }
    }

    // Hidden Keywords will be returned without the indicator HIDDEN
    public final Iterable<String> getHiddenExtrinsicKeywords() {
        return Iterables.concat(this.hiddenExtrinsicKeywords().values());
    }

    public final void addHiddenExtrinsicKeywords(long timestamp, long staticId, Iterable<String> keywords) {
        // TODO if some keywords aren't removed anymore, then no need for extra Array List
        hiddenExtrinsicKeywords().put(timestamp, staticId, Lists.newArrayList(keywords));

        updateNonAbilityTextForView();
        updateKeywords();
    }

    public final void removeHiddenExtrinsicKeywords(long timestamp, long staticId) {
        if (hiddenExtrinsicKeywords().remove(timestamp, staticId) != null) {
            updateNonAbilityTextForView();
            updateKeywords();
        }
    }

    public final void removeHiddenExtrinsicKeyword(String s) {
        boolean updated = false;
        for (List<String> list : hiddenExtrinsicKeywords().values()) {
            if (list.remove(s)) {
                updated = true;
            }
        }
        if (updated) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.KEYWORDS);   // the in-place edit, too
            forge.azbridge.Deltas.noteVersion(this);   // an in-place list edit the table wrapper cannot see
            forge.azbridge.Deltas.noteTraits(this);
            updateNonAbilityTextForView();
            updateKeywords();
        }
    }

    public final boolean hasStartOfKeyword(final String keyword) {
        return hasStartOfKeyword(keyword, currentState);
    }
    public final boolean hasStartOfKeyword(String keyword, CardState state) {
        for (String s : this.getHiddenExtrinsicKeywords()) {
            if (s.startsWith(keyword)) {
                return true;
            }
        }

        HasKeywordVisitor visitor = new HasKeywordVisitor(keyword, true);
        visitKeywords(state, visitor);
        return visitor.getResult();
    }

    public final boolean hasStartOfUnHiddenKeyword(String keyword) {
        return hasStartOfUnHiddenKeyword(keyword, currentState);
    }
    public final boolean hasStartOfUnHiddenKeyword(String keyword, CardState state) {
        HasKeywordVisitor visitor = new HasKeywordVisitor(keyword, true);
        visitUnhiddenKeywords(state, visitor);
        return visitor.getResult();
    }

    public final boolean hasAnyKeyword(final Iterable<String> keywords) {
        return hasAnyKeyword(keywords, currentState);
    }
    public final boolean hasAnyKeyword(final Iterable<String> keywords, CardState state) {
        for (final String keyword : keywords) {
            if (hasKeyword(keyword, state)) {
                return true;
            }
        }
        return false;
    }

    // This counts the number of instances of a keyword a card has
    public final int getAmountOfKeyword(final String k) {
        return getAmountOfKeyword(k, currentState);
    }
    public final int getAmountOfKeyword(final String k, CardState state) {
        if (state == currentState && azHiddenKwEmpty()) {
            azKwFresh();
            final Integer hit = azAmountKw == null ? null : azAmountKw.get(k);
            if (hit != null) {
                if (AZ_KW_AUDIT) {
                    azKwAudit(hit, azAmountOfKeywordFresh(k, state), this, k);
                }
                return hit;
            }
            final int v = azAmountOfKeywordFresh(k, state);
            if (azAmountKw == null) {
                azAmountKw = new java.util.HashMap<>();
            }
            azAmountKw.put(k, v);
            return v;
        }
        return azAmountOfKeywordFresh(k, state);
    }

    private int azAmountOfKeywordFresh(final String k, CardState state) {
        int count = Iterables.frequency(this.getHiddenExtrinsicKeywords(), k);
        CountKeywordVisitor visitor = new CountKeywordVisitor(k);
        visitKeywords(state, visitor);
        return count + visitor.getCount();
    }

    public final int getAmountOfKeyword(final Keyword k) {
        return getAmountOfKeyword(k, currentState);
    }
    public final int getAmountOfKeyword(final Keyword k, CardState state) {
        return getKeywords(k, state).size();
    }

    public final Collection<KeywordInterface> getKeywords(final Keyword k) {
        return getKeywords(k, currentState);
    }
    public final Collection<KeywordInterface> getKeywords(final Keyword k, CardState state) {
        return state.getCachedKeyword(k);
    }

    // This is for keywords with a number like Bushido, Annihilator and Rampage.
    // It returns the total.
    public final int getKeywordMagnitude(final Keyword k) {
        return getKeywordMagnitude(k, currentState);
    }

    /**
     * use it only for real keywords and not with hidden ones
     *
     * @return Int
     */
    public final int getKeywordMagnitude(final Keyword k, CardState state) {
        int count = 0;
        for (final KeywordInterface inst : getKeywords(k, state)) {
            String kw = inst.getOriginal();
            // this can't be used yet for everything because of X values in Bushido X
            // KeywordInterface#getAmount
            // KeywordCollection#getAmount

            final String[] parse = kw.contains(":") ? kw.split(":") : kw.split(" ");
            if (parse.length < 2) {
                count++;
                continue;
            }
            final String s = parse[1];
            if (StringUtils.isNumeric(s)) {
               count += Integer.parseInt(s);
            } else {
                // TODO make keywordinterface inherit from CardTrait somehow, or invent new interface
                if (inst.hasSVar(s)) {
                    count += AbilityUtils.calculateAmount(this, inst.getSVar(s), null);
                } else {
                    String svar = StringUtils.join(parse);
                    if (state.hasSVar(svar)) {
                        count += AbilityUtils.calculateAmount(this, state.getSVar(svar), null);
                    }
                }
            }
        }
        return count;
    }

    public void addCantHaveKeyword(Keyword keyword, Long timestamp) {
        cantHaveKeywords().put(timestamp, keyword);
        getView().updateCantHaveKeyword(this);
    }

    public void addCantHaveKeyword(Long timestamp, Iterable<Keyword> keywords) {
        cantHaveKeywords().putAll(timestamp, keywords);
        getView().updateCantHaveKeyword(this);
    }

    public boolean removeCantHaveKeyword(Long timestamp) {
        return removeCantHaveKeyword(timestamp, true);
    }
    public boolean removeCantHaveKeyword(Long timestamp, boolean updateView) {
        boolean change = !cantHaveKeywords().removeAll(timestamp).isEmpty();
        if (change && updateView) {
            getView().updateCantHaveKeyword(this);
            updateKeywords();
        }
        return change;
    }

    public Collection<Keyword> getCantHaveKeyword() {
        return cantHaveKeywords().values();
    }

    /**
     * Replace all instances of one color word in this card's text by another.
     * @param originalWord the original color word.
     * @param newWord the new color word.
     * @throws RuntimeException if either of the strings is not a valid Magic
     *  color.
     */
    public final void addChangedTextColorWord(final String originalWord, final String newWord, final Long timestamp, final long staticId) {
        if (MagicColor.fromName(newWord) == 0) {
            throw new RuntimeException("Not a color: " + newWord);
        }
        changedTextColors.add(timestamp, staticId, StringUtils.capitalize(originalWord), StringUtils.capitalize(newWord));

        updateChangedText();
    }

    public final void removeChangedTextColorWord(final Long timestamp, final long staticId) {
        if (changedTextColors.remove(timestamp, staticId)) {
            updateChangedText();
        }
    }

    /**
     * Replace all instances of one type in this card's text by another.
     * @param originalWord the original type word.
     * @param newWord the new type word.
     */
    public final void addChangedTextTypeWord(final String originalWord, final String newWord, final Long timestamp, final long staticId) {
        changedTextTypes.add(timestamp, staticId, originalWord, newWord);
        changedCardTypesByText().put(timestamp, staticId, new WordChangedType(originalWord, newWord));
        updateChangedText();
    }

    public final void removeChangedTextTypeWord(final Long timestamp, final long staticId) {
        if (changedCardTypesByText().remove(timestamp, staticId) != null) {
            updateTypeCache();
        }
        if (changedTextTypes.remove(timestamp, staticId)) {
            updateChangedText();
        }
    }

    /**
     * Update the changed text of the intrinsic spell abilities and keywords.
     */
    public void updateChangedText() {
        currentState.updateChangedText();

        // update changed text in the layer, for Volrath's Shapeshifter
        for (CardTraitChanges change : this.changedCardTraitsByText().values()) {
            change.changeText();
        }

        // need to get keywords before text change
        KeywordCollection beforeKeywords = new KeywordCollection();
        beforeKeywords.insertAll(currentState.getIntrinsicKeywords());
        beforeKeywords.applyChanges(this.changedCardKeywordsByText().values());

        final List<KeywordInterface> addKeywords = Lists.newArrayList();
        final List<KeywordInterface> removeKeywords = Lists.newArrayList();
        // Text Change for intrinsic keywords
        for (KeywordInterface kw : beforeKeywords) {
            String oldtxt = kw.getOriginal();
            if (oldtxt.startsWith("Class")) {
                for (StaticAbility trait : kw.getStaticAbilities()) {
                    trait.changeText();
                }
            } else if (oldtxt.startsWith("Chapter")) {
                for (Trigger trait : kw.getTriggers()) {
                    trait.changeText();
                }
            } else {
                final String newtxt = AbilityUtils.applyKeywordTextChangeEffects(oldtxt, getChangedTextColorWords(), getChangedTextTypeWords());
                if (!newtxt.equals(oldtxt)) {
                    KeywordInterface newKw = Keyword.getInstance(newtxt);
                    newKw.createTraits(this, true);
                    addKeywords.add(newKw);
                    removeKeywords.add(kw);
                }
            }
        }

        changedCardKeywordsByWord = new KeywordsChange(addKeywords, removeKeywords, false);
        forge.azbridge.Deltas.noteTraits(this);   // keywords by word change

        text = AbilityUtils.applyDescriptionTextChangeEffects(originalText, this);

        getView().updateChangedColorWords(this);
        getView().updateChangedTypes(this);
        updateManaCostForView();

        updateTypeCache();
        updateTypesForView();

        updateAbilityTextForView();
        view.updateNonAbilityText(this);
    }

    public final ImmutableMap<String, String> getChangedTextColorWords() {
        return ImmutableMap.copyOf(changedTextColors);
    }

    public final ImmutableMap<String, String> getChangedTextTypeWords() {
        return ImmutableMap.copyOf(changedTextTypes);
    }

    /**
     * Copy the color and type text changes from another {@link Card} to this
     * one. The original changes of this Card are removed.
     */
    public final void copyChangedTextFrom(final Card other) {
        changedTextColors.copyFrom(other.changedTextColors);
        changedTextTypes.copyFrom(other.changedTextTypes);
    }

    public final boolean isPermanent() {
        return !isImmutable() && (isInPlay() || getType().isPermanent());
    }

    public final boolean isSpell() {
        return isInstant() || isSorcery() || (isAura() && !isInZone(ZoneType.Battlefield));
    }

    public final boolean hasPlayableLandFace() { return isLand() || (isModal() && getState(CardStateName.Backside).getType().isLand()); }

    public final boolean isLand()       { return getType().isLand(); }
    public final boolean isBasicLand()  { return getType().isBasicLand(); }
    public final boolean isSnow()       { return getType().isSnow(); }

    public final boolean isKindred()     { return getType().isKindred(); }
    public final boolean isSorcery()    { return getType().isSorcery(); }
    public final boolean isInstant()    { return getType().isInstant(); }
    public final boolean isInstantOrSorcery() {return getType().isInstant() || getType().isSorcery();}

    public final boolean isCreature()   { return getType().isCreature(); }
    public final boolean isArtifact()   { return getType().isArtifact(); }
    public final boolean isPlaneswalker()   { return getType().isPlaneswalker(); }
    public final boolean isBattle()      { return getType().isBattle(); }
    public final boolean isEnchantment()    { return getType().isEnchantment(); }

    public final boolean isEquipment()  { return getType().isEquipment(); }
    public final boolean isFortification()  { return getType().isFortification(); }
    public final boolean isAttraction()     { return getType().isAttraction(); }
    public final boolean isContraption()    { return getType().isContraption(); }
    public final boolean isCurse()          { return getType().hasSubtype("Curse"); }
    public final boolean isAura()           { return getType().isAura(); }
    public final boolean isShrine()           { return getType().hasSubtype("Shrine"); }
    public final boolean isSaga()           { return getType().isSaga(); }

    public final boolean isAttachment() { return getType().isAttachment(); }
    public final boolean isHistoric()   { return getType().isHistoric(); }

    public final boolean isScheme()     { return getType().isScheme(); }
    public final boolean isPhenomenon() { return getType().isPhenomenon(); }
    public final boolean isPlane()      { return getType().isPlane(); }

    public final boolean isOutlaw()     { return getType().isOutlaw(); }

    public final boolean isRoom()       { return getType().hasSubtype("Room"); }

    /** {@inheritDoc} */
    @Override
    public final int compareTo(final Card that) {
        if (that == null) {
            /*
             * "Here we can arbitrarily decide that all non-null Cards are
             * `greater than' null Cards. It doesn't really matter what we
             * return in this case, as long as it is consistent. I rather think
             * of null as being lowly." --Braids
             */
            return 1;
        }
        return Integer.compare(id, that.id);
    }

    /** {@inheritDoc} */
    @Override
    public final String toString() {
        if (getView() == null) {
            return getPaperCard().getName();
        }
        return getView().toString();
    }

    public final boolean isUnearthed() {
        return unearthed;
    }
    public final void setUnearthed(final boolean b) {
        unearthed = b;
    }

    public final boolean isPhasedOut() {
        return phasedOut != null;
    }
    public final boolean isPhasedOut(Player turn) {
        return turn.equals(phasedOut);
    }
    public final Player getPhasedOut() {
        return phasedOut;
    }
    public final void setPhasedOut(final Player phasedOut0) {
        forge.azbridge.Deltas.noteSba(this);
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.ALL);
        if (phasedOut == phasedOut0) { return; }
        phasedOut = phasedOut0;
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.PHASED);
        forge.azbridge.BfLog.phased(this);   // the battlefield's last state leaves phased-out cards out
        if (getZone() != null) {
            getZone().azMod++;   // the zone views' change counter: the battlefield's phased-out filter changed
        }
        view.updatePhasedOut(this);
    }

    public final void phase(final boolean fromUntapStep) {
        phase(fromUntapStep, true);
    }
    public final void phase(final boolean fromUntapStep, final boolean direct) {
        final boolean phasingIn = isPhasedOut();

        if (!switchPhaseState(fromUntapStep)) {
            // Switch Phase State bails early if the Permanent can't Phase Out
            return;
        }

        if (!phasingIn) {
            setDirectlyPhasedOut(direct);
        }

        // CR 702.26g
        if (!getAllAttachedCards().isEmpty()) {
            for (final Card eq : getAllAttachedCards()) {
                if (!eq.isPhasedOut() && StaticAbilityCantPhase.cantPhaseOut(eq)) {
                    continue;
                }
                if (eq.isPhasedOut() == phasingIn) {
                    eq.phase(fromUntapStep, false);
                }
            }
        }

        // update the game entity it was attached to
        GameEntity ge = this.getEntityAttachedTo();
        if (ge != null) {
            ge.updateAttachedCards();
        }

        getGame().fireEvent(new GameEventCardPhased(CardView.get(this), isPhasedOut()));
    }

    private boolean switchPhaseState(final boolean fromUntapStep) {
        if (isPhasedOut() && fromUntapStep && wontPhaseInNormal) {
            return false;
        }

        final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);

        if (!isPhasedOut()) {
            // If this is currently PhasedIn, it's about to phase out.
            // Run trigger before it does because triggers don't work with phased out objects
            getGame().getTriggerHandler().runTrigger(TriggerType.PhaseOut, runParams, true);
            // CR 702.26f
            runPhaseOutCommands();

            // these links also break
            clearEncodedCards();
            if (isPaired()) {
                getPairedWith().setPairedWith(null);
                setPairedWith(null);
            }
        }

        setPhasedOut(isPhasedOut() ? null : getController());
        final Combat combat = getGame().getCombat();
        if (combat != null && isPhasedOut()) {
            combat.saveLKI(this);
            combat.removeFromCombat(this);
        }

        if (!isPhasedOut()) {
            // CR 702.26g phases in unattached if that object is still in the same zone or that player is still in the game
            if (isAttachedToEntity()) {
                final GameEntity ge = getEntityAttachedTo();
                boolean unattach = false;
                if (ge instanceof Player) {
                    unattach = !((Player) ge).isInGame();
                } else {
                    unattach = !((Card) ge).isInPlay();
                }
                if (unattach) {
                    unattachFromEntity(ge);
                }
            }

            // Just phased in, time to run the phased in trigger
            getGame().getTriggerHandler().registerActiveTrigger(this, false);
            getGame().getTriggerHandler().runTrigger(TriggerType.PhaseIn, runParams, true);
        }

        game.updateLastStateForCard(this);

        return true;
    }

    public final boolean isDirectlyPhasedOut() {
        return directlyPhasedOut;
    }
    public final void setDirectlyPhasedOut(final boolean direct) {
        directlyPhasedOut = direct;
    }

    public final boolean isWontPhaseInNormal() {
        return wontPhaseInNormal;
    }
    public final void setWontPhaseInNormal(final boolean phaseFlag) {
        wontPhaseInNormal = phaseFlag;
    }

    public final boolean isReflectedLand() {
        for (final SpellAbility a : currentState.getManaAbilities()) {
            if (a.getApi() == ApiType.ManaReflected) {
                return true;
            }
        }
        return false;
    }

    // Takes one argument like Permanent.Blue+withFlying
    @Override
    public final boolean isValid(final String restriction, final Player sourceController, final Card source, CardTraitBase spellAbility) {
        // Inclusive restrictions are Card types
        // AZ BRIDGE PATCH: the restriction's parse is cached per string (ValidParse); same pieces
        final forge.azbridge.ValidParse.Parsed azV = forge.azbridge.ValidParse.of(restriction);
        final String incR0 = azV.type();
        boolean testFailed = azV.negated();

        // need to filter out prepared spells for other cards
        if (getCurrentStateName() == CardStateName.PreparedSpell && isInZone(ZoneType.Exile)) {
            return testFailed;
        }

        if (incR0.equals("Spell")) {
            if (!isSpell()) {
                return testFailed;
            }
        } else if (incR0.equals("Permanent")) {
            if (!isPermanent()) {
                return testFailed;
            }
        } else if (incR0.equals("Effect")) {
            if (!isImmutable()) {
                return testFailed;
            }
        } else if (incR0.equals("Emblem")) {
            if (!isEmblem()) {
                return testFailed;
            }
        } else if (incR0.equals("Boon")) {
            if (!isBoon()) {
                return testFailed;
            }
        } else if (incR0.equals("card") || incR0.equals("Card")) {
            if (isImmutable()) {
                return testFailed;
            }
        } else if (incR0.equals("Any")) {
            if (!(isCreature() || isPlaneswalker() || isBattle())) {
                return false;
            }
            //todo further check for Effect API and other replacement Effect
            /*if (spellAbility == null)
                return false;
            ApiType apiType = ((SpellAbility) spellAbility).getApi();
            if (!(ApiType.DealDamage.equals(apiType) || ApiType.PreventDamage.equals(apiType)))
                return false;*/
        } else if (!getType().hasStringType(incR0)) {
            return testFailed; // Check for wrong type
        }

        if (azV.props() != null) {
            final String[] exRs = azV.props(); // Exclusive Restrictions are ... (shared: read only)
            for (String exR : exRs) {
                if (!hasProperty(exR, sourceController, source, spellAbility)) {
                    return testFailed;
                }
            }
        }
        return !testFailed;
    }

    // Takes arguments like Blue or withFlying
    @Override
    public boolean hasProperty(final String property, final Player sourceController, final Card source, CardTraitBase spellAbility) {
        if (forge.azbridge.PropStats.ON) {
            forge.azbridge.PropStats.count(property);
        }
        if (property.startsWith("!")) {
            return !CardProperty.cardHasProperty(this, property.substring(1), sourceController, source, spellAbility);
        }
        return CardProperty.cardHasProperty(this, property, sourceController, source, spellAbility);
    }

    public final boolean isEmblem() {
        return isEmblem;
    }
    public final void setEmblem(final boolean isEmblem0) {
        isEmblem = isEmblem0;
        view.updateEmblem(this);
    }

    public final boolean isBoon() {
        return isBoon;
    }
    public final void setBoon(final boolean isBoon0) {
        isBoon = isBoon0;
        view.updateBoon(this);
    }

    /*
     * there are easy checkers for Color. The CardUtil functions should be made
     * part of the Card class, so calling out is not necessary
     */
    public final boolean isOfColor(final String col) { return getColor().hasAnyColor(MagicColor.fromName(col)); }
    public final boolean isBlack() { return getColor().hasBlack(); }
    public final boolean isBlue() { return getColor().hasBlue(); }
    public final boolean isRed() { return getColor().hasRed(); }
    public final boolean isGreen() { return getColor().hasGreen(); }
    public final boolean isWhite() { return getColor().hasWhite(); }
    public final boolean isColorless() { return getColor().isColorless(); }
    public final boolean associatedWithColor(final String col) {
        final Set<String> color = new HashSet<>();
        if (col != null) {
            color.add(col);
        }
        return isOfColor(col) || canProduceColorMana(color);
    }

    public final boolean hasNoName() {
        return !hasNonLegendaryCreatureNames() && getName().isEmpty();
    }

    public final boolean sharesNameWith(final Card c1) {
        // in a corner case where c1 is null, there is no name to share with.
        if (c1 == null) {
            return false;
        }

        // Special Logic for SpyKit
        if (c1.hasNonLegendaryCreatureNames()) {
            if (hasNonLegendaryCreatureNames()) {
                // with both does have this, then they share any name
                return true;
            } else if (getName().isEmpty()) {
                // if this does not have a name, then there is no name to share
                return false;
            } else if (StaticData.instance().getCommonCards().isNonLegendaryCreatureName(getName())) {
                // check if this card has a name from a face
                // in general token creatures does not have this
                return true;
            }
        }
        return sharesNameWith(c1.getName());
    }

    public final boolean sharesNameWith(final String name) {
        // the name is null or empty
        if (name == null || name.isEmpty()) {
            return false;
        }

        boolean shares = getName().equals(name);

        // Split cards has extra logic to check if it does share a name with
        if (!shares && !hasNameOverwrite()) {
            if (isInPlay()) {
               // split cards in play are only rooms
               for (String door : getUnlockedRoomNames()) {
                   shares |= name.equals(door);
               }
            } else { // not on the battlefield
                if (hasState(CardStateName.LeftSplit)) {
                    shares |= name.equals(getState(CardStateName.LeftSplit).getName());
                }
                if (hasState(CardStateName.RightSplit)) {
                    shares |= name.equals(getState(CardStateName.RightSplit).getName());
                }
            }
            // TODO does it need extra check for stack?
        }

        if (!shares && hasNonLegendaryCreatureNames()) {
            // check if the name is from a face
            // in general token creatures does not have this
            return StaticData.instance().getCommonCards().isNonLegendaryCreatureName(name);
        }
        return shares;
    }

    public final boolean sharesColorWith(final Card c1) {
        if (isColorless() || c1.isColorless()) {
            return false;
        }
        boolean shares;
        shares = (isBlack() && c1.isBlack());
        shares |= (isBlue() && c1.isBlue());
        shares |= (isGreen() && c1.isGreen());
        shares |= (isRed() && c1.isRed());
        shares |= (isWhite() && c1.isWhite());
        return shares;
    }

    public final boolean sharesCMCWith(final int n) {
        //need to get GameState for Discarded Cards
        final Card host = game.getCardState(this);

        //do not check for SplitCard anymore
        return host.getCMC() == n;
    }

    public final boolean sharesCMCWith(final Card c1) {
        //need to get GameState for Discarded Cards
        final Card host = game.getCardState(this);
        final Card other = game.getCardState(c1);

        //do not check for SplitCard anymore
        return host.getCMC() == other.getCMC();
    }

    public final boolean sharesCreatureTypeWith(final Card c1) {
        if (c1 == null) {
            return false;
        }
        return getType().sharesCreaturetypeWith(c1.getType());
    }

    public final boolean sharesLandTypeWith(final Card c1) {
        if (c1 == null) {
            return false;
        }
        return getType().sharesLandTypeWith(c1.getType());
    }

    public final boolean sharesPermanentTypeWith(final Card c1) {
        if (c1 == null) {
            return false;
        }
        return getType().sharesPermanentTypeWith(c1.getType());
    }

    public final boolean sharesCardTypeWith(final Card c1) {
        if (c1 == null) {
            return false;
        }
        return getType().sharesCardTypeWith(c1.getType());
    }

    public final boolean sharesAllCardTypesWith(final Card c1) {
        if (c1 == null) {
            return false;
        }
        return getType().sharesAllCardTypesWith(c1.getType());
    }

    public final boolean sharesControllerWith(final Card c1) {
        return c1 != null && getController().equals(c1.getController());
    }

    public final boolean hasABasicLandType() {
        return getType().hasABasicLandType();
    }
    public final boolean hasANonBasicLandType() {
        return getType().hasANonBasicLandType();
    }

    public final boolean isUsedToPay() {
        return usedToPayCost;
    }
    public final void setUsedToPay(final boolean b) {
        usedToPayCost = b;
    }

    public CardDamageHistory getDamageHistory() {
        return damageHistory;
    }
    public void setDamageHistory(CardDamageHistory history) {
        damageHistory = history;
    }

    public final boolean hasDealtDamageToOpponentThisTurn() {
        return getDamageHistory().getDamageDoneThisTurn(null, true, null, "Player.Opponent", this, getController(), null) > 0;
    }

    /**
     * Gets the total damage done by card this turn (after prevention and redirects).
     *
     * @return the damage done by the card this turn
     */
    public final int getTotalDamageDoneBy() {
        return getDamageHistory().getDamageDoneThisTurn(null, false, null, null, this, getController(), null);
    }

    // this is the amount of damage a creature needs to receive before it dies
    public final int getLethal() {
        if (hasKeyword("Lethal damage dealt to CARDNAME is determined by its power rather than its toughness.")) {
            return getNetPower();
        }
        return getNetToughness();
    }

    // this is the minimal damage a trampling creature has to assign to a blocker
    public final int getLethalDamage() {
        // CR 702.2c
        for (Card c : getAssignedDamageMap().keySet()) {
            if (c.hasKeyword(Keyword.DEATHTOUCH)) {
                return 0;
            }
        }
        return getLethal() - getDamage() - getTotalAssignedDamage();
    }

    public final int getExcessDamageValue(boolean withDeathtouch) {
        ArrayList<Integer> excessCharacteristics = new ArrayList<>();

        // CR 120.10
        if (this.isCreature()) {
            int lethal = this.getLethalDamage();
            if (withDeathtouch && lethal > 0) {
                excessCharacteristics.add(1);
            } else {
                excessCharacteristics.add(max(0, lethal));
            }
        }
        if (this.isPlaneswalker()) {
            excessCharacteristics.add(this.getCurrentLoyalty());
        }
        if (this.isBattle()) {
            excessCharacteristics.add(this.getCurrentDefense());
        }

        if (excessCharacteristics.isEmpty()) {
            return 0;
        }

        return Collections.min(excessCharacteristics);
    }

    public final int getDamage() {
        int sum = 0;
        for (int i : damage.values()) {
            sum += i;
        }
        return sum;
    }
    public final void setDamage(int damage0) {
        forge.azbridge.Deltas.noteSba(this);
        if (getDamage() == damage0) { return; }
        damage.clear();
        if (damage0 != 0) {
            damage.put(0, damage0);
        }
        forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.DAMAGE);
        view.updateDamage(this);
        getGame().fireEvent(new GameEventCardStatsChanged(this));
    }

    public int getMaxDamageFromSource() {
        return damage.isEmpty() ? 0 : Collections.max(damage.values());
    }

    public final boolean hasBeenDealtDeathtouchDamage() {
        return hasBeenDealtDeathtouchDamage;
    }
    public final void setHasBeenDealtDeathtouchDamage(final boolean hasBeenDealtDeatchtouchDamage) {
        forge.azbridge.Deltas.noteSba(this);
        if (this.hasBeenDealtDeathtouchDamage != hasBeenDealtDeatchtouchDamage) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.DEATHTOUCH);
        }
        this.hasBeenDealtDeathtouchDamage = hasBeenDealtDeatchtouchDamage;
    }

    public final void healDamage() {
        setDamage(0);
        setHasBeenDealtDeathtouchDamage(false);
        clearAssignedDamage();
    }

    public final boolean hasBeenDealtExcessDamageThisTurn() {
        return hasBeenDealtExcessDamageThisTurn;
    }
    public final void setHasBeenDealtExcessDamageThisTurn(final boolean bool) {
        this.hasBeenDealtExcessDamageThisTurn = bool;
    }
    public final void logExcessDamage(final int n) {
        excessDamageThisTurnAmount += n;
    }
    public final int getExcessDamageThisTurn() {
        return excessDamageThisTurnAmount;
    }
    public final void setExcessDamageReceivedThisTurn(final int n) {
        excessDamageThisTurnAmount = n;
    }
    private void resetExcessDamage() {
        hasBeenDealtExcessDamageThisTurn = false;
        excessDamageThisTurnAmount = 0;
    }

    public final Map<Card, Integer> getAssignedDamageMap() {
        return assignedDamageMap();
    }

    public final void addAssignedDamage(int assignedDamage0, final Card sourceCard) {
        // 510.1a Creatures that would assign 0 or less damage don't assign combat damage at all.
        if (assignedDamage0 <= 0) {
            return;
        }
        Logger.debug("{} was assigned {} damage by {}", this, assignedDamage0, sourceCard);
        assignedDamageMap().merge(sourceCard, assignedDamage0, Integer::sum);
        view.updateAssignedDamage(this);
    }
    public final void clearAssignedDamage() {
        if (assignedDamageMap().isEmpty()) { return; }
        assignedDamageMap().clear();
        view.updateAssignedDamage(this);
    }

    public final int getTotalAssignedDamage() {
        int total = 0;
        for (Integer assignedDamage : assignedDamageMap().values()) {
            total += assignedDamage;
        }
        return total;
    }

    public final boolean canDamagePrevented(final boolean isCombat) {
        return !StaticAbilityCantPreventDamage.cantPreventDamage(this, isCombat);
    }

    // This is used by the AI to forecast an effect (so it must not change the game state)
    @Override
    public final int staticReplaceDamage(final int damage, final Card source, final boolean isCombat) {
        int restDamage = damage;
        for (Card c : getGame().getCardsIn(ZoneType.Battlefield)) {
            if (c.getName().equals("Sulfuric Vapors")) {
                if (source.isSpell() && source.isRed()) {
                    restDamage += 1;
                }
            } else if (c.getName().equals("Pyromancer's Swath")) {
                if (c.getController().equals(source.getController()) && (source.isInstant() || source.isSorcery())
                        && isCreature()) {
                    restDamage += 2;
                }
            } else if (c.getName().equals("Furnace of Rath")) {
                if (isCreature()) {
                    restDamage *= 2;
                }
            } else if (c.getName().equals("Dictate of the Twin Gods")) {
                restDamage += restDamage;
            } else if (c.getName().equals("Gratuitous Violence")) {
                if (c.getController().equals(source.getController()) && source.isCreature() && isCreature()) {
                    restDamage *= 2;
                }
            } else if (c.getName().equals("Fire Servant")) {
                if (c.getController().equals(source.getController()) && source.isRed()
                        && (source.isInstant() || source.isSorcery())) {
                    restDamage *= 2;
                }
            } else if (c.getName().equals("Gisela, Blade of Goldnight")) {
                if (!c.getController().equals(getController())) {
                    restDamage *= 2;
                }
            } else if (c.getName().equals("Inquisitor's Flail")) {
                if (isCombat && c.getEquipping() != null
                        && (c.getEquipping().equals(this) || c.getEquipping().equals(source))) {
                    restDamage *= 2;
                }
            } else if (c.getName().equals("Ghosts of the Innocent")) {
                if (isCreature()) {
                    restDamage = restDamage / 2;
                }
            } else if (c.getName().equals("Benevolent Unicorn")) {
                if (source.isSpell() && isCreature()) {
                   restDamage -= 1;
                }
            } else if (c.getName().equals("Divine Presence")) {
                if (restDamage > 3 && isCreature()) {
                    restDamage = 3;
                }
            } else if (c.getName().equals("Lashknife Barrier")) {
                if (c.getController().equals(getController()) && isCreature()) {
                    restDamage -= 1;
                }
            }
        }

        // TODO: improve such that this can be predicted from the replacement effect itself
        // (+ move this function out into ComputerUtilCombat?)
        for (Card c : getGame().getCardsIn(ZoneType.Command)) {
            if (c.getName().equals("Insult Effect")) {
                if (c.getController().equals(source.getController())) {
                    restDamage *= 2;
                }
            } else if (c.getName().equals("Mishra")) {
                if (c.isCreature() && c.getController().equals(source.getController())) {
                    restDamage *= 2;
                }
            }
        }

        if (getName().equals("Phytohydra")) {
            return 0;
        }
        return restDamage;
    }

    /**
     * This function handles damage after replacement and prevention effects are applied.
     */
    @Override
    public final int addDamageAfterPrevention(final int damageIn, final Card source, final SpellAbility cause, final boolean isCombat, GameEntityCounterTable counterTable) {
        if (AZ_WATCH_ON) {
            azWatched("dealt " + damageIn + " by " + source + (cause == null ? "" : " (" + cause + ")"));
        }
        if (damageIn <= 0) {
            return 0; // 120.8
        }

        // 120.1a Damage can't be dealt to an object that’s neither a creature nor a planeswalker nor a battle.
        if (!isPlaneswalker() && !isCreature() && !isBattle()) {
            return 0;
        }

        if (!isInPlay()) { // if target is not in play it can't receive any damage
            return 0;
        }

        getGame().getReplacementHandler().run(ReplacementType.DealtDamage, AbilityKey.mapFromAffected(this));

        Map<AbilityKey, Object> runParams = AbilityKey.newMap();
        runParams.put(AbilityKey.DamageSource, source);
        runParams.put(AbilityKey.DamageTarget, this);
        runParams.put(AbilityKey.Cause, cause);
        runParams.put(AbilityKey.DamageAmount, damageIn);
        runParams.put(AbilityKey.IsCombatDamage, isCombat);
        // Defending player at the time the damage was dealt
        runParams.put(AbilityKey.DefendingPlayer, game.getCombat() != null ? game.getCombat().getDefendingPlayerRelatedTo(source) : null);
        getGame().getTriggerHandler().runTrigger(TriggerType.DamageDone, runParams, true);

        DamageType damageType = DamageType.Normal;
        if (isPlaneswalker()) { // 120.3c
            subtractCounter(CounterEnumType.LOYALTY, damageIn, null, true);
        }
        if (isBattle()) {
            subtractCounter(CounterEnumType.DEFENSE, damageIn, null, true);
        }
        if (isCreature()) {
            if (source.isWitherDamage()) { // 120.3d
                addCounter(CounterEnumType.M1M1, damageIn, source.getController(), counterTable);
                damageType = DamageType.M1M1Counters;
            }
            else { // 120.3e
                forge.azbridge.Deltas.notePreserve(this);   // no last-state snapshot: before the damage lands
                damage.merge(Objects.hash(source.getId(), source.getGameTimestamp()), damageIn, Integer::sum);
                forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.DAMAGE);
                forge.azbridge.Deltas.noteSba(this);   // marked damage
                view.updateDamage(this);
            }

            if (source.hasKeyword(Keyword.DEATHTOUCH)) {
                setHasBeenDealtDeathtouchDamage(true);
                damageType = DamageType.Deathtouch;
            }

            // Play the Damage sound
            game.fireEvent(new GameEventCardDamaged(CardView.get(this), CardView.get(source), damageIn, damageType));
        }

        return damageIn;
    }

    /**
     * Assign a random foil finish depending on the card edition.
     */
    public final void setRandomFoil() {
        setFoil(CardEdition.getRandomFoil(getSetCode()));
    }
    public final void setFoil(final int f) {
        currentState.setSVar("Foil", Integer.toString(f));
    }

    public CardEdition.BorderColor borderColor() {
        CardEdition edition = StaticData.instance().getEditions().get(getSetCode());
        if (edition == null || isBasicLand()) {
            return CardEdition.BorderColor.BLACK;
        }
        return edition.getBorderColor();
    }

    public final String getMostRecentSet() {
        return StaticData.instance().getCommonCards().getCard(getPaperCard().getName()).getEdition();
    }

    public final String getSetCode() {
        return currentState.getSetCode();
    }
    public final void setSetCode(final String setCode) {
        currentState.setSetCode(setCode);
    }

    public final CardRarity getRarity() {
        return currentState.getRarity();
    }
    public final void setRarity(CardRarity r) {
        currentState.setRarity(r);
    }

    public final String getImageKey() {
        if (!getRenderForUI()) {
            return "";
        }
        Card uiCard = getCardForUi();
        if(uiCard == null)
            return "";
        return uiCard.currentState.getImageKey();
    }
    public final void setImageKey(final String iFN) {
        if (!getRenderForUI()) {
            return;
        }
        Card uiCard = getCardForUi();
        if(uiCard != null)
            uiCard.currentState.setImageKey(iFN);
    }

    public String getImageKey(CardStateName state) {
        if (!getRenderForUI()) {
            return "";
        }
        Card uiCard = getCardForUi();
        if(uiCard == null)
            return "";
        CardState c = uiCard.states.get(state);
        return (c != null ? c.getImageKey() : "");
    }

    public final String getFacedownImageKey() {
        if (isInZone(ZoneType.Exile)) {
            if (isForetold()) {
                return StaticData.instance().getOtherImageKey(ImageKeys.FORETELL_IMAGE, null);
            }
            return ImageKeys.getTokenKey(ImageKeys.HIDDEN_CARD);
        }

        if (isManifested()) {
            String set = getManifestedSA().getCardState().getSetCode();
            return StaticData.instance().getOtherImageKey(ImageKeys.MANIFEST_IMAGE, set);
        }
        if (isCloaked()) {
            String set = getCloakedSA().getCardState().getSetCode();
            return StaticData.instance().getOtherImageKey(ImageKeys.CLOAKED_IMAGE, set);
        }
        if (getCastSA() != null) {
            String set = getCastSA().getCardState().getSetCode();
            if (getCastSA().isKeyword(Keyword.DISGUISE)) {
                return StaticData.instance().getOtherImageKey(ImageKeys.CLOAKED_IMAGE, set);
            } else if (getCastSA().isKeyword(Keyword.MORPH) || getCastSA().isKeyword(Keyword.MEGAMORPH)) {
                return StaticData.instance().getOtherImageKey(ImageKeys.MORPH_IMAGE, set);
            }
        }
        // TODO add face-down SA to key

        return ImageKeys.getTokenKey(ImageKeys.HIDDEN_CARD);
    }

    public final boolean isTributed() { return tributed; }
    public final void setTributed(final boolean b) {
        tributed = b;
    }

    public final SpellAbility getTokenSpawningAbility() {
        return tokenSpawningAbility;
    }
    public void setTokenSpawningAbility(SpellAbility sa) {
        tokenSpawningAbility = sa;
    }

    public final boolean isEmbalmed() {
        SpellAbility sa = getTokenSpawningAbility();
        return sa != null && sa.isEmbalm();
    }

    public final boolean isEternalized() {
        SpellAbility sa = getTokenSpawningAbility();
        return sa != null && sa.isEternalize();
    }

    public final int getExertedThisTurn() {
        return exertThisTurn;
    }

    public void exert() {
        exert(getController());
    }
    public void exert(Player p) {
        exertedByPlayer.add(p);
        exertThisTurn++;
        view.updateExertedThisTurn(this, true);
        final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);
        runParams.put(AbilityKey.Player, p);
        game.getTriggerHandler().runTrigger(TriggerType.Exerted, runParams, false);
    }

    public boolean isExertedBy(final Player player) {
        return exertedByPlayer.contains(player);
    }

    public void removeExertedBy(final Player player) {
        exertedByPlayer.remove(player);
        // removeExertedBy is called on Untap phase, where it can't be exerted yet
    }

    protected void resetExertedThisTurn() {
        exertThisTurn = 0;
        view.updateExertedThisTurn(this, false);
    }

    public boolean isDetained() { return !detainedByPlayer.isEmpty(); }
    public void detain(final Player player) {
        detainedByPlayer.add(player);
        view.updateDetained(this);
    }
    public void removeDetainedBy(final Player player) {
        detainedByPlayer.remove(player);
        view.updateDetained(this);
    }

    public boolean isMadness() {
        if (this.getCastSA() == null) {
            return false;
        }
        return getCastSA().isMadness();
    }

    public final boolean getDrawnThisTurn() {
        return drawnThisTurn;
    }
    public final void setDrawnThisTurn(final boolean b) {
        drawnThisTurn = b;
    }

    public final boolean getFoughtThisTurn() {
        return foughtThisTurn;
    }
    public final void setFoughtThisTurn(final boolean b) {
        foughtThisTurn = b;
    }

    public final boolean getEnlistedThisCombat()  {
        return enlistedThisCombat;
    }
    public final void setEnlistedThisCombat(final boolean b) {
        enlistedThisCombat = b;
    }

    public boolean wasDiscarded() { return discarded; }
    public void setDiscarded(boolean state) { discarded = state; }
    public boolean wasSurveilled() {
        return this.surveilled;
    }
    public void setSurveilled(boolean value) {
        this.surveilled = value;
    }
    public boolean wasMilled() {
        return milled;
    }
    public void setMilled(boolean value) {
        milled = value;
    }

    public final boolean isRingBearer() {
        return ringbearer;
    }
    public final void setRingBearer(final boolean ringbearer0) {
        ringbearer = ringbearer0;
        view.updateRingBearer(this);
    }
    public final void clearRingBearer() {
        setRingBearer(false);
    }

    public final boolean isHarnessed() {
        return harnessed;
    }
    public final boolean setHarnessed(final boolean harnessed0) {
        harnessed = harnessed0;
        return true;
    }

    public final boolean isMonstrous() {
        return monstrous;
    }
    public final void setMonstrous(final boolean monstrous0) {
        if (monstrous != monstrous0) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.MONSTROUS);
        }
        monstrous = monstrous0;
    }

    public final boolean isRenowned() {
        return renowned;
    }
    public final void setRenowned(final boolean renowned0) {
        if (renowned != renowned0) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.MONSTROUS);
        }
        renowned = renowned0;
    }

    public final boolean isSolved() {
        return solved;
    }
    public final boolean setSolved(final boolean solved) {
        this.solved = solved;
        return true;
    }

    public final int getTimesSaddledThisTurn() {
        return timesSaddledThisTurn;
    }
    public final CardCollection getSaddledByThisTurn() {
        return saddledByThisTurn;
    }
    public final void addSaddledByThisTurn(final CardCollection saddlers) {
        if (saddledByThisTurn != null) saddledByThisTurn.addAll(saddlers);
        else saddledByThisTurn = saddlers;
    }
    public final void setSaddledByThisTurn(final CardCollection saddlers) {
        saddledByThisTurn = saddlers;
    }
    public void resetSaddled() {
        final boolean changed = isSaddled();
        setSaddled(false);
        if (saddledByThisTurn != null) saddledByThisTurn = null;
        timesSaddledThisTurn = 0;
        if (changed) updateAbilityTextForView();
    }
    public final boolean isSaddled() {
        return saddled;
    }
    public final boolean setSaddled(final boolean saddled) {
        this.saddled = saddled;
        if (saddled) timesSaddledThisTurn++;
        return true;
    }

    public StaticAbility getSuspectedStatic() {
        return this.suspectedStatic;
    }
    public void setSuspectedStatic(StaticAbility stAb) {
        this.suspectedStatic = stAb;
    }

    public final boolean isSuspected() {
        return suspectedStatic != null;
    }

    public final boolean setSuspected(final boolean suspected) {
        forge.azbridge.Deltas.noteTraits(this);   // a suspected card in play has a hidden static
        if (suspected && StaticAbilityCantBeSuspected.cantBeSuspected(this)) {
            return false;
        }
        if (suspected) {
            if (isSuspected()) {
                // 701.58d A suspected permanent can’t become suspected again.
                return true;
            }

            String s = "Mode$ Continuous | AffectedDefined$ Self | AddKeyword$ Menace | AddStaticAbility$ SuspectedCantBlockBy";
            suspectedStatic = StaticAbility.create(s, this, currentState, true);
            suspectedStatic.putParam("Timestamp", String.valueOf(getGame().getNextTimestamp()));

            String effect = "Mode$ CantBlock | ValidCard$ Creature.Self | Description$ CARDNAME can't block.";
            suspectedStatic.setSVar("SuspectedCantBlockBy", effect);
        } else {
            suspectedStatic = null;
        }
        return true;
    }

    public boolean isPrepared() {
        return preparedEffect != null;
    }
    public Card getPrepared() {
        return preparedEffect;
    }
    public Card getPreparedSpell() {
        return preparedEffect == null ? null : (Card) preparedEffect.getFirstRemembered();
    }
    public void setPrepared(final Card eff) {
        if (eff == null && preparedEffect != null) {
            Card prepared = (Card) preparedEffect.getFirstRemembered();
            if (prepared.isInZone(ZoneType.Exile)) {
                game.getAction().ceaseToExist(prepared, true);
            }
            game.getAction().exileEffect(preparedEffect);
        }
        preparedEffect = eff;
        view.updatePreparedSpell(this);
        updateAbilityTextForView();
    }

    public final boolean isManifested() {
        return manifestedSA != null;
    }
    public final SpellAbility getManifestedSA() {
        return manifestedSA;
    }
    public final void setManifested(final SpellAbility sa) {
        this.manifestedSA = sa;
    }

    public final boolean isCloaked() {
        return cloakedSA != null;
    }
    public final SpellAbility getCloakedSA() {
        return cloakedSA;
    }
    public final void setCloaked(final SpellAbility sa) {
        this.cloakedSA = sa;
    }

    public final boolean isForetold() {
        // in exile and foretold
        if (this.isInZone(ZoneType.Exile)) {
            return this.foretold;
        }
        // cast as foretold, currently only spells
        if (this.getCastSA() != null) {
            return this.getCastSA().isForetold();
        }
        return false;
    }
    public final void setForetold(final boolean foretold) {
        if (this.foretold != foretold) {
            forge.azbridge.Deltas.emit(this, forge.azbridge.Deltas.MONSTROUS);
        }
        this.foretold = foretold;
        forge.azbridge.Deltas.noteCarriers(this, forge.azbridge.ZoneCarriers.CASTABLE_KIND);   // the castable carriers
    }

    public final boolean isPlotted() {
        return this.plotted;
    }
    public final boolean setPlotted(final boolean plotted) {
        this.plotted = plotted;
        if (plotted == true && !isLKI()) {
            final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);
            game.getTriggerHandler().runTrigger(TriggerType.BecomesPlotted, runParams, false);
        }
        return true;
    }

    public boolean isForetoldCostByEffect() {
        return foretoldCostByEffect;
    }
    public void setForetoldCostByEffect(final boolean val) {
        this.foretoldCostByEffect = val;
    }

    public boolean isWarped() {
        if (!isInZone(ZoneType.Exile)) {
            return false;
        }
        if (exiledSA == null) {
            return false;
        }
        return exiledSA.isKeyword(Keyword.WARP);
    }

    public boolean isWebSlinged() {
        return getCastSA() != null && getCastSA().isAlternativeCost(AlternativeCost.WebSlinging);
    }

    public boolean isSpecialized() {
        return specialized;
    }
    public final void setSpecialized(final boolean bool) {
        specialized = bool;
    }
    public final boolean canSpecialize() {
        return getRules() != null && getRules().getSplitType() == CardSplitType.Specialize;
    }

    public boolean canCrew() {
        return canTap() && !StaticAbilityCantCrew.cantCrew(this);
    }

    public int getTimesCrewedThisTurn() {
        return timesCrewedThisTurn;
    }
    public final void setTimesCrewedThisTurn(final int t) {
        this.timesCrewedThisTurn = t;
    }
    public void resetTimesCrewedThisTurn() {
        timesCrewedThisTurn = 0;
    }

    public void becomesCrewed(SpellAbility sa) {
        timesCrewedThisTurn++;
        CardCollection crew = sa.getPaidList("Tapped", true);
        addCrewedByThisTurn(crew);
        Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);
        runParams.put(AbilityKey.Crew, crew);
        game.getTriggerHandler().runTrigger(TriggerType.BecomesCrewed, runParams, false);
    }
    public void resetCrewed() {
        resetTimesCrewedThisTurn();
        if (crewedByThisTurn != null) crewedByThisTurn = null;
    }

    public final void addCrewedByThisTurn(final CardCollection crew) {
        if (crewedByThisTurn != null) crewedByThisTurn.addAll(crew);
        else crewedByThisTurn = crew;
    }
    public final CardCollectionView getCrewedByThisTurn() {
        if (crewedByThisTurn == null) {
            return CardCollection.EMPTY;
        }
        return crewedByThisTurn;
    }
    public final void setCrewedByThisTurn(final CardCollectionView crew) {
        crewedByThisTurn = new CardCollection(crew);
    }

    public final void visitAttraction(Player visitor) {
        this.visitedThisTurn = true;

        final Map<AbilityKey, Object> runParams = AbilityKey.mapFromCard(this);
        runParams.put(AbilityKey.Player, visitor);
        game.getTriggerHandler().runTrigger(TriggerType.VisitAttraction, runParams, false);
    }
    public final boolean wasVisitedThisTurn() {
        return this.visitedThisTurn;
    }

    public final int getClassLevel() {
        return classLevel;
    }
    public void setClassLevel(int level) {
        classLevel = level;
        view.updateClassLevel(this);
        updateAbilityTextForView();
    }
    public boolean isClassCard() {
        return getType().hasStringType("Class");
    }

    /**
     * Displays a string as an overlay on top of this card (similar to the way counter text is shown).
     */
    public void setOverlayText(String overlayText) {
        this.overlayText = overlayText;
        view.updateMarkerText(this);
    }
    public String getOverlayText() {
        return this.overlayText;
    }

    public final void animateBestow() {
        animateBestow(true);
    }
    public final void animateBestow(final boolean updateView) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE | forge.azbridge.EventKinds.KW | forge.azbridge.EventKinds.COLOR | forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        if (isBestowed()) {
            return;
        }

        bestowTimestamp = getGame().getNextTimestamp();
        addChangedCardTypes(new CardType(Collections.singletonList("Aura"), true),
                new CardType(Collections.singletonList("Creature"), true),
                false, EnumSet.of(RemoveType.EnchantmentTypes), bestowTimestamp, 0, updateView, false);
        addChangedCardKeywords(Collections.singletonList("Enchant:Creature"), Lists.newArrayList(),
                false, bestowTimestamp, null, updateView);
    }

    public final void unanimateBestow() {
        unanimateBestow(true);
    }
    public final void unanimateBestow(final boolean updateView) {
        forge.azbridge.Deltas.noteChars(this, forge.azbridge.EventKinds.TYPE | forge.azbridge.EventKinds.KW | forge.azbridge.EventKinds.COLOR | forge.azbridge.EventKinds.PT);   // -Daz.incstatics
        if (!isBestowed()) {
            return;
        }

        removeChangedCardKeywords(bestowTimestamp, 0, updateView);
        removeChangedCardTypes(bestowTimestamp, 0, updateView);
        bestowTimestamp = -1;
    }

    public final boolean isBestowed() {
        return bestowTimestamp != -1;
    }

    public final long getBestowTimestamp() {
        return bestowTimestamp;
    }
    public final void setBestowTimestamp(final long t) {
        bestowTimestamp = t;
    }

    public final long getGameTimestamp() {
        return gameTimestamp;
    }
    public final void setGameTimestamp(final long t) {
        gameTimestamp = t;
        // 613.7d An object receives a timestamp at the time it enters a zone.
        layerTimestamp = t;
    }

    public final long getLayerTimestamp() {
        return layerTimestamp;
    }
    public final void setLayerTimestamp(final long t) {
        layerTimestamp = t;
    }

    public boolean equalsWithGameTimestamp(Card c) {
        return equals(c) && c.getGameTimestamp() == gameTimestamp;
    }

    public long getWorldTimestamp() {
        return worldTimestamp;
    }
    public void updateWorldTimestamp(long ts) {
        if (!getType().hasSupertype(Supertype.World)) {
            worldTimestamp = -1;
        } else if (worldTimestamp == -1) {
            worldTimestamp = ts;
        }
    }

    public Zone getZone() {
        return currentZone;
    }
    public void setZone(Zone zone) {
        if (currentZone == zone) { return; }
        if (AZ_WATCH_ON && currentZone != null && currentZone.is(forge.game.zone.ZoneType.Battlefield)) {
            azWatched("left the battlefield for " + zone + " [damage " + getDamage() + ", toughness " + getNetToughness()
                    + ", counters " + getCounters() + "]");
        }
        currentZone = zone;
        forge.azbridge.Deltas.noteVersion(this);
        forge.azbridge.Deltas.noteTraits(this, 0);   // entering a zone files the card into its lists (ZoneCarriers.added)
        view.updateZone(this);
    }

    public boolean isInZone(final ZoneType zone) {
        Zone z = this.getLastKnownZone();
        return z != null && z.is(zone);
    }

    public boolean isInZones(final List<ZoneType> zones) {
        Zone z = this.getLastKnownZone();
        return z != null && zones.contains(z.getZoneType());
    }

    public boolean canBeDiscardedBy(SpellAbility sa, final boolean effect) {
        if (!isInZone(ZoneType.Hand)) {
            return false;
        }

        return getOwner().canDiscardBy(sa, effect);
    }

    public final boolean canBeDestroyed() {
        return isInPlay() && !isPhasedOut() && (!hasKeyword(Keyword.INDESTRUCTIBLE) || (isCreature() && getNetToughness() <= 0));
    }

    @Override
    public final boolean canBeTargetedBy(final SpellAbility sa) {
        if (!getOwner().isInGame()) {
            return false;
        }

        if (sa == null) {
            return true;
        }

        if (isPhasedOut()) {
            return false;
        }

        if (StaticAbilityCantTarget.cantTarget(this, sa) != null) {
            return false;
        }

        return true;
    }

    public final boolean canBeControlledBy(final Player newController) {
        return newController.isInGame() && !(hasKeyword("Other players can't gain control of CARDNAME.") && !getController().equals(newController));
    }

    @Override
    protected final String cantBeEnchantedByMsg(final Card aura) {
        if (!aura.hasKeyword(Keyword.ENCHANT)) {
            return "No Enchant Keyword";
        }
        for (KeywordInterface ki : aura.getKeywords(Keyword.ENCHANT)) {
            if (ki instanceof KeywordWithType kwt) {
                String v = kwt.getValidType();
                String desc = kwt.getTypeDescription();
                if (!isValid(v.split(","), aura.getController(), aura, null) || (!v.contains("inZone") && !isInPlay())) {
                    return getDisplayName() + " is not " + Lang.nounWithAmount(1, desc);
                }
            }
        }
        return null;
    }


    @Override
    protected String cantBeEquippedByMsg(final Card equip, SpellAbility sa) {
        if (!isInPlay()) {
            return getDisplayName() + " is not in play";
        }
        if (sa != null && sa.isEquip()) {
            if (!isValid(sa.getTargetRestrictions().getValidTgts(), sa.getActivatingPlayer(), equip, sa)) {
                Equip eq = (Equip) sa.getKeyword();
                return getDisplayName() + " is not " + Lang.nounWithAmount(1, eq.getValidDescription());
            }
            return null;
        }
        if (!isCreature()) {
            return getDisplayName() + " is not a creature";
        }
        return null;
    }

    @Override
    protected String cantBeFortifiedByMsg(final Card fort) {
        if (!isLand()) {
            return getDisplayName() + " is not a Land";
        }
        if (!isInPlay()) {
            return getDisplayName() + " is not in play";
        }
        if (fort.isLand()) {
            return fort.getDisplayName() + " is a Land";
        }

        return null;
    }

    @Override
    public String cantBeAttachedMsg(final Card attach, SpellAbility sa, boolean checkSBA) {
        if (isPhasedOut() && !attach.isPhasedOut()) {
            return getDisplayName() + " is phased out";
        }
        return super.cantBeAttachedMsg(attach, sa, checkSBA);
    }

    public final boolean canBeSacrificedBy(final SpellAbility source, final boolean effect) {
        if (isImmutable()) {
            System.out.println("Trying to sacrifice immutables: " + this);
            return false;
        }

        if (!isInPlay() || isPhasedOut()) {
            return false;
        }

        // can't sacrifice it for mana ability if it is already marked as sacrifice
        if (source != null && source.isManaAbility() && isUsedToPay()) {
            return false;
        }

        final Card gameCard = game.getCardState(this, null);
        // gameCard is LKI in that case, the card is not in game anymore
        // or the timestamp did change
        // this should check Self too
        if (gameCard == null || !this.equalsWithGameTimestamp(gameCard)) {
            return false;
        }

        return !StaticAbilityCantSacrifice.cantSacrifice(this, source, effect);
    }

    public final boolean canExiledBy(final SpellAbility source, final boolean effect) {
        return !StaticAbilityCantExile.cantExile(this, source, effect);
    }

    public final FCollectionView<StaticAbility> getStaticAbilities() {
        return currentState.getStaticAbilities();
    }
    public final StaticAbility addStaticAbility(final String s) {
        if (!s.trim().isEmpty()) {
            final StaticAbility stAb = StaticAbility.create(s, this, currentState, true);
            currentState.addStaticAbility(stAb);
            return stAb;
        }
        return null;
    }
    public final StaticAbility addStaticAbility(final StaticAbility stAb) {
        currentState.addStaticAbility(stAb);
        return stAb;
    }

    public void updateStaticAbilities(List<StaticAbility> list, CardState state) {
        for (final ICardTraitChanges ck : getChangedCardTraitsList(state)) {
            ck.applyStaticAbility(list);
        }

        // keywords are already sorted by Layer
        getUnhiddenKeywords(state).applyStaticAbility(list);
    }

    public final FCollectionView<StaticAbility> getHiddenStaticAbilities() {
        FCollection<StaticAbility> result = new FCollection<>();
        if (this.isInPlay() && this.isSuspected()) {
            result.add(suspectedStatic);
        }
        for (Map.Entry<CounterType, StaticAbility> e : this.counterTypeKeywordStatic().entrySet()) {
            if (this.getCounters(e.getKey()) > 0) {
                result.add(e.getValue());
            }
        }
        return result;
    }

    public final FCollectionView<Trigger> getTriggers() {
        return currentState.getTriggers();
    }
    public final Trigger addTrigger(final Trigger t) {
        currentState.addTrigger(t);
        return t;
    }

    public final boolean hasTrigger(final Trigger t) {
       return currentState.hasTrigger(t);
    }
    public final boolean hasTrigger(final int id) {
        return currentState.hasTrigger(id);
    }

    public void updateTriggers(List<Trigger> list, CardState state) {
        for (final ICardTraitChanges ck : getChangedCardTraitsList(state)) {
            ck.applyTrigger(list);
        }

        // Keywords are already sorted by Layer
        getUnhiddenKeywords(state).applyTrigger(list);
    }

    public FCollectionView<ReplacementEffect> getReplacementEffects() {
        return currentState.getReplacementEffects();
    }

    public ReplacementEffect addReplacementEffect(final ReplacementEffect replacementEffect) {
        currentState.addReplacementEffect(replacementEffect);
        return replacementEffect;
    }

    public void updateReplacementEffects(List<ReplacementEffect> list, CardState state, boolean rulesHost) {
        for (final ICardTraitChanges ck : getChangedCardTraitsList(state)) {
            ck.applyReplacementEffect(list);
        }

        // Keywords are already sorted by Layer
        getUnhiddenKeywords(state).applyReplacementEffect(list);

        if (!rulesHost) {
            return;
        }

        // Shield Counter aren't affected by Changed Card Traits
        if (getCounters(CounterEnumType.SHIELD) > 0) {
            String sa = "DB$ RemoveCounter | Defined$ Self | CounterType$ Shield | CounterNum$ 1";
            if (shieldCounterReplaceDamage == null) {
                String reStr = "Event$ DamageDone | ActiveZones$ Battlefield | ValidTarget$ Card.Self | PreventionEffect$ True | AlwaysReplace$ True | Secondary$ True "
            + "| Description$ If damage would be dealt to this permanent, prevent that damage and remove a shield counter from it.";
                shieldCounterReplaceDamage = ReplacementHandler.parseReplacement(reStr, this, false, null);
                shieldCounterReplaceDamage.setOverridingAbility(AbilityFactory.getAbility(sa, this));
            }
            if (shieldCounterReplaceDestroy == null) {
                String reStr = "Event$ Destroy | ActiveZones$ Battlefield | ValidCard$ Card.Self | ValidCause$ SpellAbility | Secondary$ True | ShieldCounter$ True "
            + "| Description$ If this permanent would be destroyed as the result of an effect, instead remove a shield counter from it.";
                shieldCounterReplaceDestroy = ReplacementHandler.parseReplacement(reStr, this, false, null);
                shieldCounterReplaceDestroy.setOverridingAbility(AbilityFactory.getAbility(sa, this));
            }

            list.add(shieldCounterReplaceDamage);
            list.add(shieldCounterReplaceDestroy);
        }
        if (getCounters(CounterEnumType.STUN) > 0) {
            String sa = "DB$ RemoveCounter | Defined$ Self | CounterType$ Stun | CounterNum$ 1";
            if (stunCounterReplaceUntap == null) {
                String reStr = "Event$ Untap | ActiveZones$ Battlefield | ValidCard$ Card.Self | Secondary$ True "
            + "| Description$ If this permanent would become untapped, instead remove a stun counter from it.";

                stunCounterReplaceUntap = ReplacementHandler.parseReplacement(reStr, this, false, null);
                stunCounterReplaceUntap.setOverridingAbility(AbilityFactory.getAbility(sa, this));
            }
            list.add(stunCounterReplaceUntap);
        }
        if (getCounters(CounterEnumType.FINALITY) > 0) {
            if (finalityCounterReplaceDying == null) {
                String reStr = "Event$ Moved | ActiveZones$ Battlefield | Origin$ Battlefield | Destination$ Graveyard | ValidCard$ Card.Self | Secondary$ True "
            + " | Description$ If CARDNAME would die, exile it instead.";
                String sa = "DB$ ChangeZone | Origin$ Battlefield | Destination$ Exile | Defined$ ReplacedCard";

                finalityCounterReplaceDying = ReplacementHandler.parseReplacement(reStr, this, false, null);
                finalityCounterReplaceDying.setOverridingAbility(AbilityFactory.getAbility(sa, this));
            }
            list.add(finalityCounterReplaceDying);
        }
    }

    public boolean hasReplacementEffect(final ReplacementEffect re) {
        return currentState.hasReplacementEffect(re);
    }
    public boolean hasReplacementEffect(final int id) {
        return currentState.hasReplacementEffect(id);
    }

    public ReplacementEffect getReplacementEffect(final int id) {
        return currentState.getReplacementEffect(id);
    }

    /**
     * Returns what zone this card was cast from (from what zone it was moved to the stack).
     */
    public Zone getCastFrom() {
        return castFrom;
    }
    public void setCastFrom(final Zone castFrom0) {
        castFrom = castFrom0;
    }
    public boolean wasCast() {
        if (hasMergedCard()) {
            boolean wasCast = false;
            for (Card c : getMergedCards()) {
                if (null != c.getCastFrom()) {
                    wasCast = true;
                    break;
                }
            }
            return wasCast;
        }
        return getCastFrom() != null;
    }

    public SpellAbility getCastSA() {
        return castSA;
    }
    public void setCastSA(SpellAbility castSA) {
        this.castSA = castSA;
    }

    public Card getEffectSource() {
        if (effectSourceAbility != null) {
            return effectSourceAbility.getHostCard();
        }
        return effectSource;
    }
    public SpellAbility getEffectSourceAbility() {
        return effectSourceAbility;
    }
    public void setEffectSource(Card src) {
        effectSource = src;
    }
    public void setEffectSource(SpellAbility sa) {
        effectSourceAbility = sa;
    }

    public boolean isStartsGameInPlay() {
        return startsGameInPlay;
    }
    public void setStartsGameInPlay(boolean startsGameInPlay0) {
        startsGameInPlay = startsGameInPlay0;
    }

    public boolean isInPlay() {
        return isInZone(ZoneType.Battlefield);
    }

    public void onEndOfCombat(final Player active) {
        setEnlistedThisCombat(false);
        if (this.getController().equals(active)) {
            chosenModesYourLastCombat().clear();
            chosenModesYourLastCombatStatic().clear();
            chosenModesYourLastCombat().putAll(chosenModesYourCombat());
            chosenModesYourLastCombatStatic().putAll(chosenModesYourCombatStatic());
            chosenModesYourCombat().clear();
            chosenModesYourCombatStatic().clear();
            updateAbilityTextForView();
        }
    }

    public void onCleanupPhase(final Player turn) {
        tappedThisTurn = 0;
        setRegeneratedThisTurn(0);
        resetShieldCount();
        targetedFromThisTurn.clear();
        setFoughtThisTurn(false);
        turnedFaceUpThisTurn = false;
        clearMustBlockCards();
        getDamageHistory().setCreatureAttackedLastTurnOf(turn, getDamageHistory().getCreatureAttacksThisTurn() > 0);
        getDamageHistory().newTurn();
        damageReceivedThisTurn.clear();
        resetExcessDamage();
        clearBlockedByThisTurn();
        clearBlockedThisTurn();
        resetExertedThisTurn();
        resetCrewed();
        resetSaddled();
        visitedThisTurn = false;
        resetMayPlayTurn();
        resetChosenModeTurn();
        resetAbilityResolvedThisTurn();
    }

    public boolean hasETBTrigger(final boolean drawbackOnly) {
        for (final Trigger tr : getTriggers()) {
            if (tr.getMode() != TriggerType.ChangesZone) {
                continue;
            }

            if (!ZoneType.Battlefield.toString().equals(tr.getParam("Destination"))) {
                continue;
            }

            if (tr.hasParam("ValidCard") && !tr.getParam("ValidCard").contains("Self")) {
                continue;
            }
            if (drawbackOnly) {
                SpellAbility sa = tr.ensureAbility();
                if (sa == null || sa.isActivatedAbility()) {
                    continue;
                }
            }
            return true;
        }
        return false;
    }

    public boolean hasETBReplacement() {
        for (final ReplacementEffect re : getReplacementEffects()) {
            final Map<String, String> params = re.getMapParams();
            if (!(re instanceof ReplaceMoved)) {
                continue;
            }

            if (!ZoneType.Battlefield.toString().equals(params.get("Destination"))) {
                continue;
            }

            if (params.containsKey("ValidCard") && !params.get("ValidCard").contains("Self")) {
                continue;
            }
            return true;
        }
        return false;
    }

    public int getCMC() {
        return getCMC(SplitCMCMode.CurrentSideCMC);
    }
    public int getCMC(SplitCMCMode mode) {
        if (lkiCMC >= 0) {
            return lkiCMC; // a workaround used by getLKICopy
        }

        int xPaid = 0;

        // If a card is on the stack, count the xManaCost in with it's CMC
        if (isInZone(ZoneType.Stack) && getManaCost() != null) {
            xPaid = getXManaCostPaid() * getManaCost().countX();
        }

        int requestedCMC = 0;

        if (isSplitCard()) {
            switch(mode) {
                case CurrentSideCMC:
                    requestedCMC = getManaCost().getCMC() + xPaid;
                    break;
                case LeftSplitCMC:
                    requestedCMC = getState(CardStateName.LeftSplit).getManaCost().getCMC() + xPaid;
                    break;
                case RightSplitCMC:
                    requestedCMC = getState(CardStateName.RightSplit).getManaCost().getCMC() + xPaid;
                    break;
                default:
                    System.out.println(TextUtil.concatWithSpace("Illegal Split Card CMC mode", mode.toString(),"passed to getCMC!"));
                    break;
            }
        } else if (currentStateName == CardStateName.Backside && !isModal()) {
            // Except in the cases were we clone the back-side of a DFC.
            if (getCopiedPermanent() != null) {
                return 0;
            }
            requestedCMC = getState(CardStateName.Original).getManaCost().getCMC();
        } else if (currentStateName == CardStateName.Meld) {
            // to follow the rules (but we shouldn't get here while cloned)
            if (getCopiedPermanent() != null) {
                return 0;
            }
            // Melded creatures have a combined CMC of each of their parts
            requestedCMC = getState(CardStateName.Original).getManaCost().getCMC() + this.getMeldedWith().getManaCost().getCMC();
        } else {
            requestedCMC = getManaCost().getCMC() + xPaid;
        }
        return requestedCMC;
    }

    public final void setLKICMC(final int cmc) {
        this.lkiCMC = cmc;
    }

    public final boolean isLKI() {
        return this.lkiCMC >= 0;
    }

    public CardRules getRules() {
        return getPaperCard() == null ? null : getPaperCard().getRules();
    }
    public void updateRulesView() {
        currentState.getView().updateRulesText(getRules());
    }

    @Override
    public Game getGame() {
        return game;
    }

    public void dangerouslySetGame(Game newGame) {
        game = newGame;
    }

    public boolean isCommander() {
        if (this.getMeldedWith() != null && this.getMeldedWith().isCommander())
            return true;
        if (isInPlay() && hasMergedCard()) {
            for (final Card c : getMergedCards())
                if (c.isCommander) return true;
        }
        return isCommander;
    }
    public boolean isRealCommander() {
        return isCommander;
    }
    public void setCommander(boolean b) {
        if (isCommander == b) { return; }
        isCommander = b;
        view.updateCommander(this);
    }
    public void updateCommanderView() {
        view.updateCommander(this);
    }
    public Card getRealCommander() {
        if (isCommander)
            return this;
        if (this.getMeldedWith() != null && this.getMeldedWith().isCommander())
            return this.getMeldedWith();
        if (isInPlay() && hasMergedCard()) {
            for (final Card c : getMergedCards())
                if (c.isCommander) return c;
        }
        return null;
    }

    public boolean canMoveToCommandZone() {
        return canMoveToCommandZone;
    }
    public void setMoveToCommandZone(boolean b) {
        canMoveToCommandZone = b;
    }

    public void setSplitStateToPlayAbility(final SpellAbility sa) {
        if (isInPlay()) {
            return;
        }
        if (sa.isBestow()) {
            animateBestow();
        }
        if (sa.hasParam("Prototype") && prototypeTimestamp == -1) {
            long next = game.getNextTimestamp();
            addCloneState(CardFactory.getCloneStates(this, this, sa), next);
            prototypeTimestamp = next;
        }
        CardStateName stateName = sa.getCardStateName();
        if (stateName != null && hasState(stateName) && this.getCurrentStateName() != stateName) {
            setState(stateName, true);
            // need to set backSide value according to the SplitType
            if (isDoubleFaced()) {
                setBackSide(getRules().getSplitType().getChangedStateName().equals(stateName));
            }
        }

        if (sa.isCastFaceDown()) {
            turnFaceDown(true);
            CardFactoryUtil.setFaceDownState(this, sa);
        }
    }

    public boolean isOptionalCostPaid(OptionalCost cost) { return getCastSA() == null ? false : getCastSA().isOptionalCostPaid(cost); }

    public final int getKickerMagnitude() {
        if (this.getCastSA() != null && getCastSA().hasOptionalKeywordAmount(Keyword.MULTIKICKER)) {
            return getCastSA().getOptionalKeywordAmount(Keyword.MULTIKICKER);
        }
        boolean hasK1 = isOptionalCostPaid(OptionalCost.Kicker1);
        return hasK1 == isOptionalCostPaid(OptionalCost.Kicker2) ? (hasK1 ? 2 : 0) : 1;
    }

    public List<SpellAbility> getAllPossibleAbilities(final Player player, final boolean removeUnplayable) {
        return getAllPossibleAbilities(player, removeUnplayable, null);
    }
    public List<SpellAbility> getAllPossibleAbilities(final Player player, final boolean removeUnplayable, final Multimap<SpellAbility, SpellAbility> unhiddenAltCost) {
        // AZ BRIDGE PATCH: split into its two halves, bodies unchanged -- see azAbilityCandidates.
        final List<SpellAbility> abilities = azAbilityCandidates(player, unhiddenAltCost);
        azFilterPlayable(abilities, player, removeUnplayable);
        return abilities;
    }

    /**
     * AZ BRIDGE PATCH: the BUILD half of getAllPossibleAbilities, body unchanged.
     *
     * <p>*** THE EXPENSIVE HALF DOES NOT DEPEND ON TIMING; THE CHEAP HALF DOES. *** This half
     * assembles every candidate -- intrinsic, granted, keyword-derived abilities, alternative
     * costs, face-down and split extras -- and depends only on the card and its layer tables
     * (azAbilityListKey). The final canPlay/isPossible filter (azFilterPlayable) is what changes
     * with the phase: a creature spell in hand is filtered out in upkeep and kept in main 1. A cache
     * of the WHOLE result keyed without the phase went stale on some hits for exactly that reason;
     * caching this half and re-running the filter every decision is the correct cut.
     */
    public List<SpellAbility> azAbilityCandidates(final Player player, final Multimap<SpellAbility, SpellAbility> unhiddenAltCost) {
        CardState oState = getState(CardStateName.Original);
        final List<SpellAbility> abilities = Lists.newArrayList();
        for (SpellAbility sa : getSpellAbilities()) {
            if (sa.isAdventure() && isOnAdventure()) {
                continue; // skip since it's already on adventure
            }
            abilities.add(sa);
            //add alternative costs as additional spell abilities
            List<SpellAbility> altCost = GameActionUtil.getAlternativeCosts(sa, player, false);
            abilities.addAll(altCost);
            if (unhiddenAltCost != null) {
                unhiddenAltCost.putAll(sa, altCost);
            }
        }

        if (isFaceDown() && isInZone(ZoneType.Exile)) {
            for (final SpellAbility sa : oState.getSpellAbilities()) {
                abilities.addAll(GameActionUtil.getAlternativeCosts(sa, player, false));
            }
        }
        if (isFaceDown() && isInZone(ZoneType.Command)) {
            for (KeywordInterface k : oState.getCachedKeyword(Keyword.HIDDEN_AGENDA)) {
                abilities.addAll(k.getAbilities());
            }
            for (KeywordInterface k : oState.getCachedKeyword(Keyword.DOUBLE_AGENDA)) {
                abilities.addAll(k.getAbilities());
            }
        }
        // Add Modal Spells
        if (isModal() && hasState(CardStateName.Backside)) {
            for (SpellAbility sa : getState(CardStateName.Backside).getSpellAbilities()) {
                // only add Spells there
                if (sa.isSpell() || sa.isLandAbility()) {
                    abilities.add(sa);
                    List<SpellAbility> altCost = GameActionUtil.getAlternativeCosts(sa, player, false);
                    abilities.addAll(altCost);
                    if (unhiddenAltCost != null) {
                        unhiddenAltCost.putAll(sa, altCost);
                    }
                }
            }
        }

        if (isInPlay() && !isPhasedOut() && player.canCastSorcery()) {
            if (getCurrentStateName() == CardStateName.RightSplit || getCurrentStateName() == CardStateName.EmptyRoom) {
                abilities.add(getUnlockAbility(CardStateName.LeftSplit));
            }
            if (getCurrentStateName() == CardStateName.LeftSplit || getCurrentStateName() == CardStateName.EmptyRoom) {
                abilities.add(getUnlockAbility(CardStateName.RightSplit));
            }
        }

        if (isInPlay() && isFaceDown() && oState.getType().isCreature() && oState.getManaCost() != null && !oState.getManaCost().isNoCost())
        {
            if (isManifested()) {
                abilities.add(oState.getManifestUp());
            }
            if (isCloaked()) {
                abilities.add(oState.getCloakUp());
            }
        }

        return abilities;
    }

    /** AZ BRIDGE PATCH: the FILTER half of getAllPossibleAbilities, body unchanged but for the spell filter below. */
    public static void azFilterPlayable(final List<SpellAbility> abilities, final Player player, final boolean removeUnplayable) {
        final Collection<SpellAbility> toRemove = Lists.newArrayListWithCapacity(abilities.size());
        for (final SpellAbility sa : abilities) {
            sa.setActivatingPlayer(player);
            // AZ BRIDGE PATCH: a spell whose card is on the battlefield can never be cast, and another
            // player's card can be cast only with a permission to play it; Spell.canPlay answers both "no" only after
            // copying the card as if the asker controlled it.
            if (sa.isSpell() && player != null) {
                final Card azHost = sa.getHostCard();
                if (azHost.isInPlay() || !player.equals(azHost.getController()) && azHost.mayPlay(player).isEmpty()) {
                    toRemove.add(sa);
                    continue;
                }
            }
            // fix things like retrace
            // check only if SA can't be cast normally
            if (!sa.canPlay(true) && (removeUnplayable || !sa.isPossible())) {
                toRemove.add(sa);
            }
        }
        abilities.removeAll(toRemove);
    }

    public static Card fromPaperCard(IPaperCard pc, Player owner) {
        return CardFactory.getCard(pc, owner, owner == null ? null : owner.getGame());
    }

    private static final Map<PaperCard, Card> cp2card = Maps.newHashMap();
    public static Card getCardForUi(IPaperCard pc) {
        if (pc instanceof PaperCard) {
            Card res = cp2card.get(pc);
            if (res == null) {
                res = fromPaperCard(pc, null);
                cp2card.put((PaperCard) pc, res);
            }
            return res;
        }
        return fromPaperCard(pc, null);
    }

    //safe way to get card for ui if card may be null
    public static Card getCardForUi(Card c) {
        if (c == null) { return null; }
        return c.getCardForUi();
    }

    //allow special cards to override this function to return another card for the sake of UI logic
    public Card getCardForUi() {
        return this;
    }

    public boolean getRenderForUI() {
        return this.renderForUi;
    }
    public void setRenderForUI(boolean value) {
        renderForUi = value;
    }

    // AZ BRIDGE PATCH: a token a game copy rebuilt (GameCopier: TokenInfo.makeOneToken) has no paper card of its own,
    // and the name lookup below finds none for a token, so a copy effect aimed at it on the copy (Phantasmal Image,
    // Kiki-Jiki) failed on a null; the copier hands it the live token's.
    private IPaperCard azPaperCardOfLive;

    public void azSetPaperCardOfLive(IPaperCard cp) {
        azPaperCardOfLive = cp;
    }

    public IPaperCard getPaperCard() {
        IPaperCard cp = paperCard;
        if (cp != null) {
            return cp;
        }
        if (azPaperCardOfLive != null) {
            return azPaperCardOfLive;
        }

        final String name = getName();
        final String set = getSetCode();

        if (StringUtils.isNotBlank(set)) {
            cp = StaticData.instance().getVariantCards().getCard(name, set);
            if (cp != null) {
                return cp;
            }
            cp = StaticData.instance().getCommonCards().getCard(name, set);
            if (cp != null) {
                return cp;
            }
        }
        //no specific set for variant
        cp = StaticData.instance().getVariantCards().getCard(name);
        if (cp != null) {
            return cp;
        }
        //try to get from user preference if available
        CardDb.CardArtPreference cardArtPreference = StaticData.instance().getCardArtPreference();
        if (cardArtPreference == null) //fallback
            cardArtPreference = CardArtPreference.ORIGINAL_ART_CORE_EXPANSIONS_REPRINT_ONLY;
        cp = StaticData.instance().getCommonCards().getCardFromEditions(name, cardArtPreference);
        if (cp != null) {
            return cp;
        }
        //lastoption
        return StaticData.instance().getCommonCards().getCard(name);
    }

    /**
     * Update Card instance for the given PaperCard if any
     */
    public static void updateCard(PaperCard pc) {
        Card res = cp2card.get(pc);
        if (res != null) {
            cp2card.put(pc, fromPaperCard(pc, null));
        }
    }

    public String getOracleText() {
        return currentState.getOracleText();
    }
    public void setOracleText(final String oracleText) {
        currentState.setOracleText(oracleText);
    }

    @Override
    public String getTranslationKey() {
        return currentState.getTranslationKey();
    }
    @Override
    public String getUntranslatedName() {
        return this.getDisplayName();
    }
    @Override
    public String getUntranslatedType() {
        return currentState.getUntranslatedType();
    }
    @Override
    public String getTranslatedName() {
        return CardTranslation.getTranslatedName(this);
    }

    @Override
    public CardView getView() {
        return view;
    }

    // Counts number of instances of a given keyword.
    private static final class CountKeywordVisitor implements Visitor<KeywordInterface> {
        private String keyword;
        private int count;

        private CountKeywordVisitor(String keyword) {
            this.keyword = keyword;
            this.count = 0;
        }

        @Override
        public boolean visit(KeywordInterface inst) {
            final String kw = inst.getOriginal();
            if (kw.equals(keyword)) {
                count++;
            }
            return true;
        }

        public int getCount() {
            return count;
        }
    }

    private static final class HasKeywordVisitor implements Visitor<KeywordInterface> {
        private String keyword;
        private final MutableBoolean result = new MutableBoolean(false);

        private boolean startOf;
        private HasKeywordVisitor(String keyword, boolean startOf) {
            this.keyword = keyword;
            this.startOf = startOf;
        }

        @Override
        public boolean visit(KeywordInterface inst) {
            final String kw = inst.getOriginal();
            if ((startOf && kw.startsWith(keyword)) || kw.equals(keyword)) {
                result.setTrue();
            }
            return result.isFalse();
        }
        public boolean getResult() {
            return result.isTrue();
        }
    }

    // Collects all the keywords into a list.
    private static final class ListKeywordVisitor implements Visitor<KeywordInterface> {
        private List<KeywordInterface> keywords = Lists.newArrayList();

        @Override
        public boolean visit(KeywordInterface kw) {
            keywords.add(kw);
            return true;
        }

        public List<KeywordInterface> getKeywords() {
            return keywords;
        }
    }

    public void cleanupCopiedChangesFrom(Card c) {
        for (StaticAbility stAb : c.getStaticAbilities()) {
            this.removeChangedCardTypes(c.getLayerTimestamp(), stAb.getId(), false);
            this.removeColor(c.getLayerTimestamp(), stAb.getId());
            this.removeChangedCardKeywords(c.getLayerTimestamp(), stAb.getId(), false);
            this.removeChangedCardTraits(c.getLayerTimestamp(), stAb.getId());
        }
    }

    public final void addGoad(Long timestamp, final Player p) {
        goad.put(timestamp, p);
        updateAbilityTextForView();
    }

    public final void removeGoad(Long timestamp) {
        if (goad.remove(timestamp) != null) {
            updateAbilityTextForView();
        }
    }

    public final boolean isGoaded() {
        return !goad.isEmpty();
    }

    public final void unGoad() {
        goad = Maps.newTreeMap();
        updateAbilityTextForView();
    }

    public final boolean isGoadedBy(final Player p) {
        return goad.containsValue(p);
    }

    public final PlayerCollection getGoaded() {
        return new PlayerCollection(goad.values()); // 701.38d
    }

    public final Map<Long, Player> getGoadMap() {
        return goad;
    }

    /**
     * Returns the last known zone information for the card. If the card is a LKI copy of another card,
     * then it stores the relevant information in savedLastKnownZone, which is returned. If the card is
     * not a LKI copy (e.g. an ordinary card in the game), it does not have this information and then
     * the last known zone is assumed to be the current zone the card is currently in.
     * @return last known zone of the card (either LKI, if present, or the current zone).
     */
    public final Zone getLastKnownZone() {
        return this.savedLastKnownZone != null ? this.savedLastKnownZone : getZone();
    }

    /**
     * Sets the last known zone information for the card. Should only be used by LKI copies of cards
     * obtained via CardUtil::getLKICopy. Otherwise should be null, which means that current zone the
     * card is in is the last known zone.
     * @param zone last known zone information for the card.
     */
    public final void setLastKnownZone(Zone zone) {
        this.savedLastKnownZone = zone;
    }

    public final boolean hasChapter() {
        return getCurrentState().hasChapter();
    }

    public final int getFinalChapterNr() {
        return getCurrentState().getFinalChapterNr();
    }

    public boolean activatedThisTurn() {
        return !numberTurnActivations.isEmpty();
    }

    public void addAbilityActivated(SpellAbility ability) {
        numberTurnActivations.add(ability);
        if (game != null) {
            game.azNoteActivated(this);   // cleanup's activation set: cleanup resets only the cards that activated
        }
        numberGameActivations.add(ability);

        if (ability.isPwAbility()) {
            addPlaneswalkerAbilityActivated();
        }
    }

    public ActivationTable getAbilityActivatedThisTurn() {
        return numberTurnActivations;
    }
    public ActivationTable getAbilityActivatedThisGame() {
        return numberGameActivations;
    }
    public ActivationTable getAbilityResolvedThisTurn() {
        return numberAbilityResolved;
    }

    public int getAbilityActivatedThisTurn(SpellAbility ability) {
        return numberTurnActivations.get(ability);
    }
    public int getAbilityActivatedThisGame(SpellAbility ability) {
        return numberGameActivations.get(ability);
    }
    public int getAbilityResolvedThisTurn(SpellAbility ability) {
        return numberAbilityResolved.get(ability);
    }

    public void addAbilityResolved(SpellAbility ability) {
        numberAbilityResolved.add(ability);
    }
    public Multiset<Player> getAbilityResolvedThisTurnActivators(SpellAbility ability) {
        return numberAbilityResolved.getActivators(ability);
    }

    public void resetAbilityResolvedThisTurn() {
        numberAbilityResolved.clear();
    }

    public List<String> getChosenModes(SpellAbility ability, String type) {
        SpellAbility original = null;
        SpellAbility root = ability.getRootAbility();

        // because trigger spell abilities are copied, try to get original one
        if (root.isTrigger()) {
            original = root.getTrigger().getOverridingAbility();
        } else {
            original = ability.getOriginalAbility();
            if (original == null) {
                original = ability;
            }
        }

        if (type.equals("ThisTurn")) {
            if (ability.getGrantorStatic() != null) {
                return chosenModesTurnStatic().get(original, ability.getGrantorStatic());
            }
            return chosenModesTurn().get(original);
        } else if (type.equals("ThisGame")) {
            if (ability.getGrantorStatic() != null) {
                return chosenModesGameStatic().get(original, ability.getGrantorStatic());
            }
            return chosenModesGame().get(original);
        } else if (type.equals("YourLastCombat")) {
            if (ability.getGrantorStatic() != null) {
                return chosenModesYourLastCombatStatic().get(original, ability.getGrantorStatic());
            }
            return chosenModesYourLastCombat().get(original);
        }
        return null;
    }

    public void addChosenModes(SpellAbility ability, String mode, boolean yourCombat) {
        SpellAbility original = null;
        SpellAbility root = ability.getRootAbility();

        // because trigger spell abilities are copied, try to get original one
        if (root.isTrigger()) {
            original = root.getTrigger().getOverridingAbility();
        } else {
            original = ability.getOriginalAbility();
            if (original == null) {
                original = ability;
            }
        }

        if (ability.getGrantorStatic() != null) {
            List<String> result = chosenModesTurnStatic().get(original, ability.getGrantorStatic());
            if (result == null) {
                result = Lists.newArrayList();
                chosenModesTurnStatic().put(original, ability.getGrantorStatic(), result);
            }
            result.add(mode);
            result = chosenModesGameStatic().get(original, ability.getGrantorStatic());
            if (result == null) {
                result = Lists.newArrayList();
                chosenModesGameStatic().put(original, ability.getGrantorStatic(), result);
            }
            result.add(mode);
            if (yourCombat) {
                result = chosenModesYourCombatStatic().get(original, ability.getGrantorStatic());
                if (result == null) {
                    result = Lists.newArrayList();
                    chosenModesYourCombatStatic().put(original, ability.getGrantorStatic(), result);
                }
            }
        } else {
            List<String> result = chosenModesTurn().computeIfAbsent(original, k -> Lists.newArrayList());
            result.add(mode);

            result = chosenModesGame().computeIfAbsent(original, k -> Lists.newArrayList());
            result.add(mode);

            if (yourCombat) {
                result = chosenModesYourCombat().computeIfAbsent(original, k -> Lists.newArrayList());
                result.add(mode);
            }
        }
    }

    public void resetChosenModeTurn() {
        boolean updateView = !chosenModesTurn().isEmpty() || !chosenModesTurnStatic().isEmpty();
        chosenModesTurn().clear();
        chosenModesTurnStatic().clear();
        if (updateView) {
            updateAbilityTextForView();
        }
    }

    public int getPlaneswalkerAbilityActivated() {
        return planeswalkerAbilityActivated;
    }

    public void addPlaneswalkerAbilityActivated() {
        if (game != null) {
            game.azNoteActivated(this);   // cleanup's activation set
        }
        // track if increased limit was used for activation because if there are also additional ones they can count on top
        if (++planeswalkerAbilityActivated == 2 && StaticAbilityNumLoyaltyAct.limitIncrease(this)) {
            planeswalkerActivationLimitUsed = true;
        }
    }

    public boolean planeswalkerActivationLimitUsed() {
        return planeswalkerActivationLimitUsed;
    }

    /** Cleanup's activation set: does this card hold per-turn activation state that cleanup resets? */
    public boolean azHasTurnActivations() {
        return !numberTurnActivations.isEmpty() || planeswalkerAbilityActivated != 0 || planeswalkerActivationLimitUsed;
    }

    public void resetActivationsPerTurn() {
        forge.azbridge.LegalMoves.azLegalCardChanged(game, this);   // the counts reset
        planeswalkerAbilityActivated = 0;
        planeswalkerActivationLimitUsed = false;
        numberTurnActivations.clear();
    }

    public void addCanBlockAdditional(int n, long timestamp) {
        if (n <= 0) {
            return;
        }
        canBlockAdditional.put(timestamp, n);
        getView().updateBlockAdditional(this);
    }
    public boolean removeCanBlockAdditional(long timestamp) {
        boolean result = canBlockAdditional.remove(timestamp) != null;
        if (result) {
            getView().updateBlockAdditional(this);
        }
        return result;
    }
    public int canBlockAdditional() {
        int result = 0;
        for (Integer v : canBlockAdditional.values()) {
            result += v;
        }
        return result;
    }

    public void addCanBlockAny(long timestamp) {
        canBlockAny.add(timestamp);
        getView().updateBlockAdditional(this);
    }
    public boolean removeCanBlockAny(long timestamp) {
        boolean result = canBlockAny.remove(timestamp);
        if (result) {
            getView().updateBlockAdditional(this);
        }
        return result;
    }
    public boolean canBlockAny() {
        return !canBlockAny.isEmpty();
    }

    public boolean removeChangedState() {
        boolean updateState = false;
        updateState |= removeCloneStates();

        updateState |= clearChangedCardTypes();
        updateState |= clearChangedCardKeywords();
        updateState |= clearChangedCardColors();
        updateState |= clearChangedCardTraits();

        updateState |= clearNewPT();
        updateState |= clearChangedName();

        return updateState;
    }

    public CombatLki getCombatLKI() {
        return combatLKI;
    }
    public void setCombatLKI(CombatLki combatLKI) {
        this.combatLKI = combatLKI;
    }

    public boolean isAttacking() {
        if (getCombatLKI() != null) {
            return getCombatLKI().isAttacker;
        }
        return getGame().getCombat().isAttacking(this);
    }

    public boolean ignoreLegendRule() {
        // not legendary
        if (!getType().isLegendary()) {
            return true;
        }
        // empty name and no "has non legendary creature names"
        if (this.getName().isEmpty() && !hasNonLegendaryCreatureNames()) {
            return true;
        }
        return StaticAbilityIgnoreLegendRule.ignoreLegendRule(this);
    }

    public boolean attackVigilance() {
        return StaticAbilityCantAttackBlock.attackVigilance(this);
    }

    public boolean isAbilitySick() {
        if (!isSick()) {
            return false;
        }
        return !StaticAbilityActivateAbilityAsIfHaste.canActivate(this);
    }

    public boolean isWitherDamage() {
        if (hasKeyword(Keyword.WITHER) || hasKeyword(Keyword.INFECT)) {
            return true;
        }
        return StaticAbilityWitherDamage.isWitherDamage(this);
    }

    public boolean isInfectDamage(Player target) {
        return hasKeyword(Keyword.INFECT) || StaticAbilityInfectDamage.isInfectDamage(target);
    }

    public Set<CardStateName> getUnlockedRooms() {
        return this.unlockedRooms;
    }
    public void setUnlockedRooms(Set<CardStateName> set) {
        this.unlockedRooms = set;
    }

    public List<String> getUnlockedRoomNames() {
        List<String> result = Lists.newArrayList();
        for (CardStateName stateName : unlockedRooms) {
            if (this.hasState(stateName)) {
                result.add(this.getState(stateName).getName());
            }
        }
        return result;
    }

    public Set<CardStateName> getLockedRooms() {
        Set<CardStateName> result = Sets.newHashSet(CardStateName.LeftSplit, CardStateName.RightSplit);
        result.removeAll(this.unlockedRooms);
        return result;
    }

    public List<String> getLockedRoomNames() {
        List<String> result = Lists.newArrayList();
        for (CardStateName stateName : getLockedRooms()) {
            if (this.hasState(stateName)) {
                result.add(this.getState(stateName).getName());
            }
        }
        return result;
    }

    public boolean unlockRoom(Player p, CardStateName stateName) {
        if (unlockedRooms.contains(stateName) || (stateName != CardStateName.LeftSplit && stateName != CardStateName.RightSplit)) {
            return false;
        }
        unlockedRooms.add(stateName);

        updateRooms();

        getGame().fireEvent(new GameEventDoorChanged(p, this, stateName, true));

        Map<AbilityKey, Object> unlockParams =  AbilityKey.mapFromPlayer(p);
        unlockParams.put(AbilityKey.Card, this);
        unlockParams.put(AbilityKey.CardState, getState(stateName));
        getGame().getTriggerHandler().runTrigger(TriggerType.UnlockDoor, unlockParams, true);

        // fully unlock
        if (unlockedRooms.size() > 1) {
            Map<AbilityKey, Object> fullyUnlockParams = AbilityKey.mapFromPlayer(p);
            fullyUnlockParams.put(AbilityKey.Card, this);

            getGame().getTriggerHandler().runTrigger(TriggerType.FullyUnlock, fullyUnlockParams, true);
        }

        return true;
    }

    public boolean lockRoom(Player p, CardStateName stateName) {
        if (!unlockedRooms.contains(stateName) || (stateName != CardStateName.LeftSplit && stateName != CardStateName.RightSplit)) {
            return false;
        }
        unlockedRooms.remove(stateName);

        updateRooms();

        getGame().fireEvent(new GameEventDoorChanged(p, this, stateName, false));

        return true;
    }

    public void updateRooms() {
        if (!isRoom()) {
            return;
        }
        if (isFaceDown()) {
            return;
        }
        if (unlockedRooms.isEmpty()) {
            this.setState(CardStateName.EmptyRoom, true);
        } else if (unlockedRooms.size() > 1) {
            this.setState(CardStateName.Original, true);
        } else { // we already know the set is only one
            for (CardStateName name : unlockedRooms) {
                this.setState(name, true);
            }
        }
        // update trigger after state change
        getGame().getTriggerHandler().clearActiveTriggers(this, null);
        getGame().getTriggerHandler().registerActiveTrigger(this, false);
    }

    public CardState getEmptyRoomState() {
        if (!states.containsKey(CardStateName.EmptyRoom)) {
            states.put(CardStateName.EmptyRoom, CardUtil.getEmptyRoomCharacteristic(this));
        }
        return states.get(CardStateName.EmptyRoom);
    }

    public SpellAbility getUnlockAbility(CardStateName state) {
        if (!unlockAbilities.containsKey(state)) {
            unlockAbilities.put(state, CardFactoryUtil.abilityUnlockRoom(getState(state)));
        }
        return unlockAbilities.get(state);
    }

    // ---- AZ BRIDGE PATCH: a game copy's card takes its original's state ----
    /**
     * This card, a game copy's card just built from the original's states, takes the rest of the
     * original's state, every entry with its keys: all effect layers (a static's columns are keyed by its id, which the
     * copy's static keeps), the may-play and may-look grants, the can't-have keywords, counters, damage and
     * deathtouch damage. Values that hold their card are rebound to this one; a reference to another object (a granted
     * ability's granting static, a grant's player) is translated through the copier's maps ({@code cards}, {@code
     * players}) as it is copied. Then the type and keyword caches are built from the copied tables.
     */
    public void azCopyStateFrom(final Card from, final java.util.function.Function<Card, Card> cards,
                                final java.util.function.Function<Player, Player> players) {
        if (from.newPT != null && !from.newPT.isEmpty()) {
            newPT = azPtW(newPT);
            newPT.putAll(from.newPT);
        }
        if (from.newPTCharacterDefining != null && !from.newPTCharacterDefining.isEmpty()) {
            newPTCharacterDefining = azPtW(newPTCharacterDefining);
            newPTCharacterDefining.putAll(from.newPTCharacterDefining);
        }
        if (from.boostPT != null && !from.boostPT.isEmpty()) {
            boostPT = azPtW(boostPT);
            boostPT.putAll(from.boostPT);
        }
        azCopyAll(from.changedCardTypesByText, this::changedCardTypesByText, null);
        azCopyAll(from.changedCardTypes, this::changedCardTypes, null);
        azCopyAll(from.changedCardTypesCharacterDefining, this::changedCardTypesCharacterDefining, null);
        azCopyAll(from.changedCardNames, this::changedCardNames, null);
        azCopyAll(from.changedCardColors, this::changedCardColors, null);
        azCopyAll(from.changedCardColorsCharacterDefining, this::changedCardColorsCharacterDefining, null);
        azCopyAll(from.hiddenExtrinsicKeywords, this::hiddenExtrinsicKeywords, v -> new ArrayList<>(v));
        azCopyAll(from.changedCardKeywordsByText, this::changedCardKeywordsByText, v -> v.copy(this, true));
        azCopyAll(from.changedCardKeywords, this::changedCardKeywords, v -> v.copy(this, true));
        azCopyAll(from.changedCardTraitsByText, this::changedCardTraitsByText, v -> azGrantors(v.copy(this, true), cards));
        azCopyAll(from.changedCardTraits, this::changedCardTraits, v -> azGrantors(v.copy(this, true), cards));
        azCopyAll(from.changedSVars, this::changedSVars, v -> new HashMap<>(v));
        if (from.cantHaveKeywords != null && !from.cantHaveKeywords.isEmpty()) {
            cantHaveKeywords().putAll(from.cantHaveKeywords);
        }
        azCopyBlockCounts(from);
        for (final Map.Entry<StaticAbility, CardPlayOption> e : from.mayPlay.entrySet()) {
            final StaticAbility st = azTranslateStatic(e.getKey(), cards);
            final CardPlayOption o = e.getValue();
            final Player p = o.getPlayer() == null ? null : players.apply(o.getPlayer());
            if (st == null || o.getPlayer() != null && p == null) {
                forge.azbridge.CopyAudit.unresolved("may-play grant");
                continue;
            }
            setMayPlay(p, o.getPayManaCost() == CardPlayOption.PayManaCost.NO, o.getAltManaCost(), o.isWithFlash(),
                    o.grantsZonePermissions(), st);
        }
        if (from.mayLook != null) {
            for (final Map.Entry<Long, PlayerCollection> e : from.mayLook.entrySet()) {
                final PlayerCollection mapped = new PlayerCollection();
                for (final Player p : e.getValue()) {
                    mapped.add(players.apply(p));
                }
                addMayLookAt(e.getKey(), mapped);
            }
        }
        if (!from.getCounters().isEmpty()) {
            setCounters(com.google.common.collect.HashMultiset.create(from.getCounters()));
        }
        if (from.getDamage() != 0) {
            setDamage(from.getDamage());
        }
        if (from.hasBeenDealtDeathtouchDamage()) {
            setHasBeenDealtDeathtouchDamage(true);
        }
        updateTypeCache();
        updateKeywordsCache();
        azCdaDirty = true;
    }

    private static <V> void azCopyAll(final Table<Long, Long, V> from, final java.util.function.Supplier<Table<Long, Long, V>> to,
                                      final java.util.function.UnaryOperator<V> rebind) {
        if (from == null || from.isEmpty()) {
            return;
        }
        final Table<Long, Long, V> t = to.get();
        for (final Table.Cell<Long, Long, V> c : from.cellSet()) {
            t.put(c.getRowKey(), c.getColumnKey(), rebind == null ? c.getValue() : rebind.apply(c.getValue()));
        }
    }

    /** A copied trait change's granted abilities name their granting static: the copy's, found through the copier. */
    private static <V> V azGrantors(final V v, final java.util.function.Function<Card, Card> cards) {
        if (v instanceof CardTraitChanges ctc) {
            for (final SpellAbility sa : ctc.getAbilities()) {
                final StaticAbility g = sa.getGrantorStatic();
                if (g != null) {
                    final StaticAbility c = azTranslateStatic(g, cards);
                    if (c == null) {
                        forge.azbridge.CopyAudit.unresolved("granting static");
                    } else {
                        sa.setGrantorStatic(c);
                    }
                }
            }
        }
        return v;
    }

    /** The copy's static that is {@code st}: on its host's copy, by its (kept) id; null when the host has no copy. */
    public static StaticAbility azTranslateStatic(final StaticAbility st, final java.util.function.Function<Card, Card> cards) {
        if (st == null) {
            return null;
        }
        final Card host = st.getHostCard() == null ? null : cards.apply(st.getHostCard());
        if (host == null) {
            return null;
        }
        for (final CardState state : host.getStates().stream().map(host::getState).toList()) {
            for (final StaticAbility c : state.getStaticAbilities()) {
                if (c.getId() == st.getId()) {
                    return c;
                }
            }
        }
        for (final StaticAbility c : host.getStaticAbilities()) {
            if (c.getId() == st.getId()) {
                return c;
            }
        }
        return null;
    }

    // ---- END AZ BRIDGE PATCH ----

    public void copyFrom(Card in) {
        // clean is not needed?
        this.changedCardColors().putAll(in.changedCardColors());
        this.changedCardColorsCharacterDefining().putAll(in.changedCardColorsCharacterDefining());

        setChangedCardKeywords(in.getChangedCardKeywords());
        for (Table.Cell<Long, Long, List<String>> kw : in.hiddenExtrinsicKeywords().cellSet()) {
            hiddenExtrinsicKeywords().put(kw.getRowKey(), kw.getColumnKey(), kw.getValue());
        }

        this.changedCardTypes().putAll(in.changedCardTypes());
        this.changedCardTypesCharacterDefining().putAll(in.changedCardTypesCharacterDefining());
        azCdaDirty = true;
        forge.azbridge.Deltas.noteTraits(this);
        updateTypeCache();

        this.changedCardNames().putAll(in.changedCardNames());
        setChangedCardTraits(in.getChangedCardTraits());

        setChangedCardTraitsByText(in.getChangedCardTraitsByText());
        setChangedCardKeywordsByText(in.getChangedCardKeywordsByText());

        for (Map.Entry<CounterType, StaticAbility> e : in.counterTypeKeywordStatic().entrySet()) {
            this.counterTypeKeywordStatic().put(e.getKey(), e.getValue().copy(this, true));
        }
        azCopyBlockCounts(in);
    }

    /**
     * AZ BRIDGE PATCH: what the block-count statics wrote on {@code from} ("can block any number of creatures", "can
     * block an additional creature"), each under its effect's timestamp. A copy keeps such an effect instead of undoing
     * and re-applying it (MStatics.carry), so the copy's card must hold what the effect wrote, as it holds every other
     * table a static writes; an effect the copy does undo removes these entries by the same timestamp.
     */
    private void azCopyBlockCounts(final Card from) {
        for (final Map.Entry<Long, Integer> e : from.canBlockAdditional.entrySet()) {
            addCanBlockAdditional(e.getValue(), e.getKey());
        }
        for (final Long ts : from.canBlockAny) {
            addCanBlockAny(ts);
        }
    }
}
