package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;

import java.nio.file.Path;
import java.util.List;

/**
 * Does the judge prefer attacking with a creature over keeping it home to use its {T} ability? (-Daz.trace=tapprobe, a
 * diagnostic.)
 *
 * <p>At each of our attack declarations the combat solver settles (CombatSolver.finishAttack), for every attacker of the
 * chosen attack that has a non-mana activated ability with {T} in its cost, one row: the solver's value of the chosen
 * attack, its value of the best attack WITHOUT that creature and of the chosen attack minus that creature (both NaN when
 * the search did not keep such an option), and the judge on game copies of the board as it stands: unchanged, with the
 * creature only tapped, and with its ability played and resolved. The activation's worth to the judge is
 * activated - unchanged, and its tap's cost tapped - unchanged; the judge's implied choice is attack (v_attack) against
 * hold-then-activate (v_without + activated - unchanged), an additive reading, since the copy is the pre-combat board.
 *
 * <p>A targeted ability is logged with its activation columns NaN (no target is chosen for it here), as is one the copy
 * could not play (unpayable, a restriction) -- the reason is in the row.
 *
 * <p>*** THE LIVE GAME MUST NOT NOTICE A PROBE. *** Copies are made and read under a saved, seeded generator that is put
 * back after (CopyProbe.save / seed / restore), beside the solver's search (besideBegin / besideEnd), and nothing is
 * played on the live game.
 *
 * <p>One flushed line per row, the header first: a stopped run leaves every line it read.
 */
final class TapEngineProbe {
    private TapEngineProbe() {
    }

    static final String PATH = AzFlags.tracePath("tapprobe");
    static final String HEADER = "game\tturn\tseat\tmy_life\topp_life\tcreature\tpower\ttoughness\tability\tattackers"
            + "\tmy_creatures\topp_creatures\tv_attack\tv_without\tv_minus\tj_base\tj_tapped\tj_activated\tstatus"
            + "\to_base\to_activated\to_boards\twhy\n";
    private static final AppendLog OUT = PATH.isEmpty() ? null
            : AppendLog.at(Path.of(PATH)).header(HEADER).createParent().onFail(AppendLog.loud(PATH)).lazy();
    static final java.util.concurrent.atomic.AtomicLong ROWS = new java.util.concurrent.atomic.AtomicLong();

    static boolean on() {
        return OUT != null;
    }

    /** The first non-mana activated ability of {@code c} with {T} in its cost, or null. */
    static SpellAbility tapAbility(Card c) {
        for (SpellAbility sa : c.getAllSpellAbilities()) {
            if (sa.isActivatedAbility() && !sa.isManaAbility() && sa.getPayCosts() != null
                    && sa.getPayCosts().hasTapCost()) {
                return sa;
            }
        }
        return null;
    }

    /**
     * One row per tap-ability attacker of the chosen attack {@code legal.get(best)}; {@code conf} is the solver's value
     * of each option of {@code legal}.
     */
    static void probe(ExternalController ctl, NetAgent agent, Game live, Player me, Player opp, List<List<Card>> legal,
                      float[] conf, int best, String why) {
        if (OUT == null || agent == null || ExternalController.isSimulating() || conf == null || best >= conf.length) {
            return;
        }
        final List<Card> chosen = legal.get(best);
        final int seat = live.getRegisteredPlayers().indexOf(me);
        final int turn = live.getPhaseHandler().getTurn();
        for (Card x : chosen) {
            final SpellAbility sa = tapAbility(x);
            if (sa == null || x.hasKeyword(forge.game.keyword.Keyword.VIGILANCE)) {
                continue;
            }
            float vWithout = Float.NaN;
            float vMinus = Float.NaN;
            for (int i = 0; i < legal.size() && i < conf.length; i++) {
                final List<Card> o = legal.get(i);
                if (o.contains(x) || Float.isInfinite(conf[i]) || Float.isNaN(conf[i])) {
                    continue;
                }
                if (Float.isNaN(vWithout) || conf[i] > vWithout) {
                    vWithout = conf[i];
                }
                if (o.size() == chosen.size() - 1 && chosen.containsAll(o)) {
                    vMinus = conf[i];
                }
            }
            float jBase = Float.NaN;
            float jTapped = Float.NaN;
            float jAct = Float.NaN;
            String status = "ok";
            final long key = agent.gameId() * 1_000_003L + turn * 131L + x.getId();
            final CopyProbe.Saved saved = CopyProbe.save();
            try {
                CopyProbe.simulate();
                CopyProbe.seed(key);
                final CopyProbe.Copy base = CopyProbe.copy(live, me);
                final int s = base.game.getRegisteredPlayers().indexOf(base.me);
                jBase = agent.valuer().probeCopyJudgeValue(base.game, s);
                final CopyProbe.Copy tc = CopyProbe.copy(live, me);
                final Card tx = (Card) tc.find(x);
                if (tx != null) {
                    tx.setTapped(true);
                    jTapped = agent.valuer().probeCopyJudgeValue(tc.game, s);
                }
                if (sa.usesTargeting()) {
                    status = "targeted";
                } else {
                    final CopyProbe.Copy ac = CopyProbe.copy(live, me);
                    final Card ax = (Card) ac.find(x);
                    final int k = x.getAllSpellAbilities().indexOf(sa);
                    SpellAbility csa = null;
                    if (ax != null && k >= 0) {
                        int j = 0;
                        for (SpellAbility q : ax.getAllSpellAbilities()) {
                            if (j++ == k) {
                                csa = q;
                            }
                        }
                    }
                    if (csa == null) {
                        status = "no ability on the copy";
                    } else {
                        csa.setActivatingPlayer(ac.me);
                        final SpellAbility play = csa;
                        final boolean[] ok = {false};
                        RolloutController.runAsOurs(ac.game, true, () -> {
                            ok[0] = forge.ai.ComputerUtil.playNoStack(ac.me, play, ac.game, false);
                            RolloutController.resolveAll(ac.game);
                        });
                        if (!ok[0] || !ax.isTapped()) {
                            status = "not played on the copy";
                        } else {
                            jAct = agent.valuer().probeCopyJudgeValue(ac.game, s);
                        }
                    }
                }
            } catch (RuntimeException e) {
                status = "failed: " + e.getClass().getSimpleName();
                Failures.expected("TapEngineProbe.probe", e);
            } finally {
                saved.restore();
            }
            // the combat solver's own reading (TapEngine.probe): the judge on the second-main-phase board without the
            // activation and on its best modelled activation board (a discard the judge picks, a draw as the mean over
            // our library), and how many boards it valued
            float[] ov = {Float.NaN, Float.NaN, 0f};
            try {
                ov = TapEngine.probe(agent.valuer(), ctl, live, me, x);
            } catch (RuntimeException e) {
                Failures.expected("TapEngineProbe.overlay", e);
            }
            int mine = 0;
            int theirs = 0;
            for (Card c : me.getCreaturesInPlay()) {
                mine++;
            }
            for (Card c : opp.getCreaturesInPlay()) {
                theirs++;
            }
            OUT.line(agent.gameId() + "\t" + turn + "\t" + seat + "\t" + me.getLife() + "\t" + opp.getLife() + "\t"
                    + x.getName() + "\t" + x.getNetPower() + "\t" + x.getNetToughness() + "\t"
                    + sa.getDescription().replace('\t', ' ').replace('\n', ' ') + "\t" + chosen.size() + "\t" + mine
                    + "\t" + theirs + "\t"
                    + String.format("%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f", conf[best], vWithout, vMinus, jBase, jTapped,
                    jAct) + "\t" + status + String.format("\t%.5f\t%.5f\t%d", ov[0], ov[1], (int) ov[2]) + "\t" + why);
            ROWS.incrementAndGet();
        }
    }
}
