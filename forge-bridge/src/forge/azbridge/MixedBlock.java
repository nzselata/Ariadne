package forge.azbridge;

/**
 * *** THE BLOCKS THAT NO ATTACKER'S HIDDEN HAND CAN EXPLOIT, AND THE ATTACKS THAT GO WITH THEM (the reading equilibrium).
 * *** The attacker holds one of several types t (a hidden trick, or none) with prior weights w_t and chooses one attack.
 * At each READING SPOT r (an attack the defender reads) the defender, seeing only the attack, blocks with a mix y_r over
 * its plans b, worth D[r][t][b] to the defender against type t (zero-sum). Every other attack o is worth d[t] to the
 * defender at best for the attacker: the attacker's best other option, by type. Each type takes the attack best for it,
 * so against the defender's mixes a type is worth min(d[t], min_r sum_b y_{r,b} D[r][t][b]) to the defender. The
 * defender picks the mixes to maximise sum_t w_t of that: by the minimax theorem the attacker's best type-by-type answer
 * cannot do better, which is what makes the mixes unexploitable. The attacker's side of the same equilibrium is the
 * program's dual: the weight of type t's constraint at spot r is w_t times the chance type t makes that attack (the bluff
 * rate, for the no-trick type).
 *
 * <p>One reading spot with d the attacker's alternative is the single-attack game trick reading solved first; that case
 * builds exactly the same tableau as before, so its answer is unchanged.
 *
 * <p>Solved exactly as a linear program by a dense simplex with Bland's rule (no cycling, deterministic): maximise
 * sum w_t z_t subject to z_t - sum_b D[r][t][b] y_{r,b} <= 0, z_t <= d[t], sum_b y_{r,b} <= 1, all variables >= 0, with
 * every value shifted to be positive so the origin is feasible (no first phase). With positive values, spending less
 * than all of y_r never helps, so a slack left in sum y_r is put on that spot's {@code fallback} (its plain plan): the
 * objective is unchanged.
 */
final class MixedBlock {
    private MixedBlock() {
    }

    /** The weight of the average-value tie-break in the objective: small enough never to trade real value for it. */
    static final double TIE = 1e-6;

    /**
     * The single-attack solution: y over plans, each type's value z (unshifted), the objective (unshifted), and the
     * attacker's side of the same equilibrium: for each type, the chance it makes this attack rather than take its
     * alternative.
     */
    record Mix(double[] y, double[] z, double value, double[] attack) {}

    /**
     * The joint solution: y[r] over spot r's plans, each type's value z (unshifted), the objective (unshifted), and the
     * attacker's strategy: choose[t][r] the chance type t makes reading spot r's attack, other[t] the chance it takes its
     * best other option. A type with no other option (d infinite) splits its whole chance over the spots.
     */
    record Joint(double[][] y, double[] z, double value, double[][] choose, double[] other) {}

    /**
     * One reading spot: {@code m[t][b]}, {@code alt[t]} (+infinity: no ceiling), {@code w[t]} >= 0; {@code fallback} the
     * plan any slack in sum y goes to. Null when the program cannot be solved (it always can for finite inputs: kept as
     * a guard).
     */
    static Mix solve(double[][] m, double[] alt, double[] w, int fallback) {
        final Joint j = solveJoint(new double[][][]{m}, alt, w, new int[]{fallback});
        if (j == null) {
            return null;
        }
        final double[] attack = new double[m.length];
        for (int t = 0; t < m.length; t++) {
            attack[t] = j.choose()[t][0];
        }
        return new Mix(j.y()[0], j.z(), j.value(), attack);
    }

    /**
     * Every reading spot of one declaration at once: {@code dd[r][t][b]} the defender's value of spot r's plan b against
     * type t, {@code d[t]} its value of type t's best other option (+infinity: none), {@code w[t]} >= 0,
     * {@code fallback[r]} the plan spot r's slack goes to. Null when the program cannot be solved.
     */
    static Joint solveJoint(double[][][] dd, double[] d, double[] w, int[] fallback) {
        final int nr = dd.length;
        final int nt = w.length;
        final int[] nb = new int[nr];
        final int[] y0 = new int[nr];                      // spot r's first y column
        int ny = 0;
        for (int r = 0; r < nr; r++) {
            nb[r] = dd[r][0].length;
            y0[r] = ny;
            ny += nb[r];
        }
        double lo = 0;
        for (double[][] spot : dd) {
            for (double[] row : spot) {
                for (double x : row) {
                    lo = Math.min(lo, x);
                }
            }
        }
        for (double a : d) {
            if (!Double.isInfinite(a)) {
                lo = Math.min(lo, a);
            }
        }
        final double shift = 1.0 - lo;                     // every value >= 1 after the shift
        int nAlt = 0;
        for (double a : d) {
            nAlt += Double.isInfinite(a) ? 0 : 1;
        }
        final int rows = nr * nt + nAlt + nr;
        final int vars = ny + nt;                          // y (spot by spot), then z_0..z_{nt-1}
        final int cols = vars + rows + 1;                  // + slacks + rhs
        final double[][] tab = new double[rows + 1][cols];
        int row = 0;
        for (int r = 0; r < nr; r++) {
            for (int t = 0; t < nt; t++, row++) {
                for (int b = 0; b < nb[r]; b++) {
                    tab[row][y0[r] + b] = -(dd[r][t][b] + shift);
                }
                tab[row][ny + t] = 1;
                tab[row][vars + row] = 1;
                tab[row][cols - 1] = 0;
            }
        }
        final int[] altRow = new int[nt];
        java.util.Arrays.fill(altRow, -1);
        for (int t = 0; t < nt; t++) {
            if (Double.isInfinite(d[t])) {
                continue;
            }
            tab[row][ny + t] = 1;
            tab[row][vars + row] = 1;
            tab[row][cols - 1] = d[t] + shift;
            altRow[t] = row;
            row++;
        }
        for (int r = 0; r < nr; r++, row++) {
            for (int b = 0; b < nb[r]; b++) {
                tab[row][y0[r] + b] = 1;
            }
            tab[row][vars + row] = 1;
            tab[row][cols - 1] = 1;
        }
        final int obj = rows;
        for (int t = 0; t < nt; t++) {
            tab[obj][ny + t] = -w[t];                      // maximise: reduced costs negative while improvable
        }
        // *** BETWEEN EQUALLY GOOD MIXES, THE ONE BEST ON AVERAGE. *** Where every type's ceiling binds the objective is
        // flat in y and any plan would do; a tie-break far below any value difference that matters (TIE times the
        // uncapped expected value) picks the plan best against the prior, the plain block when no trick changes it.
        for (int r = 0; r < nr; r++) {
            for (int b = 0; b < nb[r]; b++) {
                double ev = 0;
                for (int t = 0; t < nt; t++) {
                    ev += w[t] * (dd[r][t][b] + shift);
                }
                tab[obj][y0[r] + b] = -TIE * ev;
            }
        }
        final int[] basis = new int[rows];
        for (int i = 0; i < rows; i++) {
            basis[i] = vars + i;
        }
        final double eps = 1e-12;
        for (int iter = 0; iter < 10_000; iter++) {
            int enter = -1;
            for (int j = 0; j < cols - 1; j++) {          // Bland: the lowest-index improving column
                if (tab[obj][j] < -eps) {
                    enter = j;
                    break;
                }
            }
            if (enter < 0) {
                break;
            }
            int leave = -1;
            double best = Double.POSITIVE_INFINITY;
            for (int i = 0; i < rows; i++) {
                if (tab[i][enter] > eps) {
                    final double ratio = tab[i][cols - 1] / tab[i][enter];
                    if (ratio < best - eps || (Math.abs(ratio - best) <= eps && basis[i] < basis[leave])) {
                        best = ratio;
                        leave = i;
                    }
                }
            }
            if (leave < 0) {
                return null;                               // unbounded: impossible with sum y <= 1 and finite values
            }
            final double piv = tab[leave][enter];
            for (int j = 0; j < cols; j++) {
                tab[leave][j] /= piv;
            }
            for (int i = 0; i <= rows; i++) {
                if (i != leave && tab[i][enter] != 0) {
                    final double f = tab[i][enter];
                    for (int j = 0; j < cols; j++) {
                        tab[i][j] -= f * tab[leave][j];
                    }
                }
            }
            basis[leave] = enter;
        }
        final double[] x = new double[vars];
        for (int i = 0; i < rows; i++) {
            if (basis[i] < vars) {
                x[basis[i]] = tab[i][cols - 1];
            }
        }
        final double[][] y = new double[nr][];
        for (int r = 0; r < nr; r++) {
            y[r] = new double[nb[r]];
            double sum = 0;
            for (int b = 0; b < nb[r]; b++) {
                y[r][b] = Math.max(0, x[y0[r] + b]);
                sum += y[r][b];
            }
            if (sum < 1) {
                y[r][fallback[r]] += 1 - sum;
            }
        }
        final double[] z = new double[nt];
        double value = 0;
        for (int t = 0; t < nt; t++) {
            double v = Double.isInfinite(d[t]) ? Double.POSITIVE_INFINITY : d[t];
            for (int r = 0; r < nr; r++) {
                double mix = 0;
                for (int b = 0; b < nb[r]; b++) {
                    mix += y[r][b] * dd[r][t][b];
                }
                v = Math.min(v, mix);
            }
            z[t] = v;
            value += w[t] * z[t];
        }
        // *** THE ATTACKER'S STRATEGY IS THIS PROGRAM'S DUAL. *** Type t's weight w_t splits over its ceilings: each spot's
        // (dual lambda_{r,t}) and its other option's (mu_t), summing to w_t; in the equilibrium type t takes each with
        // that share. The duals are the objective row's entries under the rows' slack columns; the tie-break term moves
        // them by TIE-sized amounts only, so the shares are renormalised to sum to one.
        final double[][] choose = new double[nt][nr];
        final double[] other = new double[nt];
        for (int t = 0; t < nt; t++) {
            double sum = 0;
            for (int r = 0; r < nr; r++) {
                choose[t][r] = Math.max(0.0, tab[obj][vars + r * nt + t]);
                sum += choose[t][r];
            }
            if (altRow[t] >= 0) {
                other[t] = Math.max(0.0, tab[obj][vars + altRow[t]]);
                sum += other[t];
            }
            if (sum <= 0) {
                // a type of zero weight: its best response to the mixes, ties to its other option
                if (altRow[t] >= 0 && z[t] >= d[t] - 1e-12) {
                    other[t] = 1.0;
                } else {
                    int at = 0;
                    for (int r = 1; r < nr; r++) {
                        double mr = 0;
                        double ma = 0;
                        for (int b = 0; b < nb[r]; b++) {
                            mr += y[r][b] * dd[r][t][b];
                        }
                        for (int b = 0; b < nb[at]; b++) {
                            ma += y[at][b] * dd[at][t][b];
                        }
                        if (mr < ma) {
                            at = r;
                        }
                    }
                    choose[t][at] = 1.0;
                }
                continue;
            }
            for (int r = 0; r < nr; r++) {
                choose[t][r] /= sum;
            }
            other[t] /= sum;
        }
        return new Joint(y, z, value, choose, other);
    }
}
