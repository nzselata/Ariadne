package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.phase.PhaseHandler;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.List;

/**
 * -Daz.trace=conftrace (diagnostic): how sure is the policy at each live decision? One flushed row per decision of a net
 * seat with at least two options: its kind and timing, the top two probabilities and the entropy, the top two options,
 * the policy's pick and what was played (and by whom), and a summary of the board. Answers where a search could be
 * skipped and what kinds of decisions those are; it changes nothing that is played.
 */
final class ConfTrace {
    private ConfTrace() {
    }

    static final String FILE = AzFlags.tracePath("conftrace");
    static final boolean ON = !FILE.isEmpty();
    private static java.io.PrintWriter out;

    private static String clean(String s) {
        return s == null ? "" : s.replace('\t', ' ').replace('\n', ' ');
    }

    /** Permanents with a mana ability that are untapped (a count of sources, not of mana). */
    private static int untappedManaSources(Player p) {
        int n = 0;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (!c.getManaAbilities().isEmpty() && !c.isTapped()) {
                n++;
            }
        }
        return n;
    }

    static synchronized void row(NetAgent agent, ExternalController ctl, Game g, int seat, String type,
                                 List<ExternalDecisionOption> options, float[] logits, int played, String by) {
        if (options.size() < 2 || logits.length < options.size()) {
            return;
        }
        try {
            if (out == null) {
                // appended: an eval runs each leg in its own JVM, and a fresh writer must not erase the leg before it
                final java.io.File f = new java.io.File(FILE);
                final boolean fresh = !f.exists() || f.length() == 0;
                out = new java.io.PrintWriter(new java.io.FileWriter(f, true));
                if (fresh) {
                    out.println("game\tseat\tturn\twhose\tphase\ttype\tn_options\tn_nonpass\tp1\tp2\tp_pass\tentropy_norm"
                            + "\tpolicy_pick\tplayed\tplayed_by\tsecond\tstack\tmy_life\topp_life\tmy_untapped_mana"
                            + "\tmy_hand\topp_hand_size\tmy_creatures\topp_creatures");
                }
            }
            final float[] p = logits.clone();
            Linalg.softmax(p);
            int i1 = 0;
            for (int i = 1; i < options.size(); i++) {
                if (p[i] > p[i1]) {
                    i1 = i;
                }
            }
            int i2 = -1;
            double ent = 0;
            double pPass = 0;
            int nonPass = 0;
            for (int i = 0; i < options.size(); i++) {
                if (i != i1 && (i2 < 0 || p[i] > p[i2])) {
                    i2 = i;
                }
                if (p[i] > 0) {
                    ent -= p[i] * Math.log(p[i]);
                }
                if (options.get(i).isPass) {
                    pPass += p[i];
                } else {
                    nonPass++;
                }
            }
            final PhaseHandler ph = g.getPhaseHandler();
            final Player me = ctl.getPlayer();
            final Player opp = me.getOpponents().isEmpty() ? null : me.getOpponents().get(0);
            final StringBuilder hand = new StringBuilder();
            for (Card c : me.getCardsIn(ZoneType.Hand)) {
                hand.append(hand.length() == 0 ? "" : ", ").append(c.getName());
            }
            out.println(agent.gameId() + "\t" + seat + "\t" + ph.getTurn() + "\t" + (ph.getPlayerTurn() == me ? "ours" : "theirs")
                    + "\t" + ph.getPhase() + "\t" + type + "\t" + options.size() + "\t" + nonPass
                    + "\t" + String.format("%.5f\t%.5f\t%.5f\t%.4f", p[i1], i2 < 0 ? 0f : p[i2], pPass,
                    ent / Math.log(options.size()))
                    + "\t" + clean(options.get(i1).description) + "\t" + clean(played >= 0 && played < options.size()
                    ? options.get(played).description : "?") + "\t" + (by == null ? "policy" : by)
                    + "\t" + clean(i2 < 0 ? "" : options.get(i2).description) + "\t" + g.getStack().size()
                    + "\t" + me.getLife() + "\t" + (opp == null ? "" : opp.getLife()) + "\t" + untappedManaSources(me)
                    + "\t" + clean(hand.toString()) + "\t" + (opp == null ? "" : opp.getCardsIn(ZoneType.Hand).size())
                    + "\t" + me.getCreaturesInPlay().size() + "\t" + (opp == null ? "" : opp.getCreaturesInPlay().size()));
            out.flush();
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }
}
