"""Impute the record a dropped 17lands run was heading for. Shared by the drafter and the builder.

*** THE PROBLEM: MOST RUNS DO NOT FINISH, AND QUITTING IS NOT RANDOM. ***
An Arena limited run terminates at 3 losses (Premier, or 7 wins) or after 3 rounds (Traditional).
Anything else means the player walked away mid-run, and 17lands records the record they walked away
WITH. A substantial fraction of runs in both events are censored this way, and many censored runs
played no match at all.

That is the whole issue. Raw `wins` is the drafter's return (percentile-ranked within a skill
bucket), and censored runs carry far fewer mean wins than finished ones -- so every quitter is
ranked as a loser. But many quitters were AHEAD when they left. They are being labelled by how far
they got, not by how well they played, and AWR then down-weights their picks.

*** WHY SYMMETRIC SHRINKAGE IS THE WRONG FIX. ***
The obvious repair -- pull every noisy record toward the mean by sample size (James-Stein, the
`shrink_k` knob in deckbuild_stream) -- assumes the censoring is uninformative. It is not, and it
is not even symmetric:

  - Stopping while LOSING is a forecast. A player who quits at 0-2 expected to finish 0-3 and saved
    themselves the last match; their record is nearly complete information, and shrinking it UP
    toward the mean invents a deck quality that was never there. This is the tail AWR exists to
    see, so biasing it upward is the single most damaging way to be wrong.
  - Stopping while WINNING is an absence of evidence. A 1-0 who quit has three losses still in hand
    and has demonstrated almost nothing; extrapolating their 100% run rate would rank them with the
    7-0s.

So the two arms need opposite treatment, which is what `impute_final_wins` does: below the base
rate you keep your own rate, at or above it you are continued at the base rate and nothing more.

*** THE WINNING ARM IS EMPIRICALLY VALIDATED; THE LOSING ARM IS A DELIBERATE CHOICE. ***
There is a way to check one arm against data with no free parameter. If the order of a run's wins
and losses is exchangeable, a terminal run finishing (W,L) passed through the intermediate record
(w,l) with probability C(W,w)C(L,l)/C(W+L,w+l), so averaging final wins over that weighting across
the terminal Premier runs gives E[final wins | reached (w,l)] -- what runs that reached this record
and CARRIED ON actually finished with.

The winning arm lands close to that anchor -- continuing at the base rate IS what winners who
carried on did. The losing arm sits far below it, and that gap is the entire informative-censoring
assumption: a player who reached 0-1 and kept playing went on to win a fair number of matches, but a
player who reached 0-1 and QUIT is not that player. The anchor cannot measure the quitter (it is the no-informative-censoring
counterfactual by construction), so do not "improve" the fit against it -- RMSE over the censored
population is minimised by `prior_matches` -> infinity, which is exactly the symmetric shrinkage
this module exists to replace.

`prior_matches` therefore only ever moves the losing arm. At 1.0 a 0-1 imputes to well under one
win, closer to the 0-3 it was heading for than to the players who stayed -- which is the
deliberate call. Raise it to weaken the assumption, lower it to sharpen it.

*** ZERO MATCHES IS NOT A ZERO. ***
Some drafts played no match at all. Under raw `wins` they score 0
and land at the BOTTOM of their skill bucket -- a draft that was never tested is currently the
strongest negative label in the corpus. They get NaN here and are dropped from the return, which is
what "no information" means.
"""
from __future__ import annotations

import numpy as np

# Event structure. Premier runs to 7 wins or 3 losses; Traditional is a flat 3 rounds.
EVENT_LIMITS = {"PremierDraft": (7, 3), "TradDraft": (3, 3)}


def event_limits(event: str) -> tuple[int, int]:
    """(max_wins, max_losses) for an event name, defaulting to the Premier structure."""
    for k, v in EVENT_LIMITS.items():
        if event.startswith(k) or k.startswith(event):
            return v
    return EVENT_LIMITS["PremierDraft"]


def is_terminal(wins, losses, max_wins: int, max_losses: int) -> np.ndarray:
    """Did the run reach a natural end, so its record is exact?

    Traditional has no early-out: three rounds are three rounds, so terminal means wins+losses>=3.
    Premier ends the moment either bound is hit.
    """
    wins = np.asarray(wins, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    if max_wins <= max_losses:                      # flat-round event (Traditional)
        return (wins + losses) >= max_losses
    return (losses >= max_losses) | (wins >= max_wins)


def posterior_win_rate(wins, losses, max_wins: int, max_losses: int,
                       prior_a: float = 2.0, prior_b: float = 2.0, grid: int = 201):
    """E[p | record], under the STOPPING RULE that produced it. Terminal records only.

    *** THIS IS A DIFFERENT CENSORING FROM THE ONE ABOVE, AND BOTH ARE REAL. ***
    `impute_final_wins` handles a player who WALKED AWAY -- behavioural, informative, a large
    share of runs. This handles the structural bias baked into the event itself: a run stops at 7
    wins or 3 losses, so a 7-2 player was cut off while ahead and their observed 0.778 understates them,
    while a 0-3 had no chance to recover. Rigaux & Kashima (arXiv:2607.04782) write the exact
    likelihood of the stopping rule:

        W = max_wins : L(p) = C(max_wins-1+L, max_wins-1) p^max_wins (1-p)^L
        L = max_loss : L(p) = C(W+max_loss-1, max_loss-1) p^W (1-p)^max_loss

    i.e. the last game is FORCED to be the one that ends the run, so only the preceding games are
    exchangeable. Using a plain binomial instead double-counts that final game and biases every
    terminal record toward its own extreme.

    Their formulation covers only terminal runs -- it has no term for someone who quit at 1-0 --
    which is exactly the gap the imputation above fills. Composed, the two cover the corpus.

    Returned as a posterior MEAN over a Beta(prior_a, prior_b) prior on a grid, not an MLE: the MLE
    of a 3-0 is p=1.0, and a return of 1.0 for a three-game sample is precisely the noise this
    module exists to damp.
    """
    import numpy as _np
    w = _np.asarray(wins, dtype=_np.float64)
    l = _np.asarray(losses, dtype=_np.float64)
    p = _np.linspace(1.0 / (2 * grid), 1.0 - 1.0 / (2 * grid), grid)
    logp, log1p_ = _np.log(p), _np.log1p(-p)
    prior = (prior_a - 1.0) * logp + (prior_b - 1.0) * log1p_
    # The binomial coefficient does not depend on p, so it drops out of the normalised posterior.
    ll = w[:, None] * logp[None, :] + l[:, None] * log1p_[None, :] + prior[None, :]
    ll -= ll.max(axis=1, keepdims=True)
    post = _np.exp(ll)
    post /= post.sum(axis=1, keepdims=True)
    return post @ p


DEFAULT_PRIOR_MATCHES = 1.0


def impute_final_wins(wins, losses, event: str = "PremierDraft",
                      base_rate: float | None = None,
                      prior_matches: float = DEFAULT_PRIOR_MATCHES,
                      valid=None) -> np.ndarray:
    """-> float array of imputed FINAL win counts; NaN where the run carries no information.

    Three regimes, in the order they are checked:

      no matches played  -> NaN. Absence of a result, not a bad result.
      terminal           -> `wins`, unchanged. Nothing to impute.
      censored           -> wins + (remaining losses) * p/(1-p), capped at `max_wins`, where p is
                            the per-match rate the run is continued at:

                                p_run = (wins + prior*base) / (matches + prior)     shrunk own rate
                                p     = min(p_run, base)                            THE ASYMMETRY

    `min` is the entire model. Below the base rate the run keeps its own, worse-than-average rate
    and is extrapolated down to the terminal record it was heading for; at or above the base rate it
    is continued at the base and gets no credit for the streak it abandoned. The (1-p) denominator
    is the expected wins per loss of a negative-binomial run, so `remaining * p/(1-p)` is the
    expected additional wins before the run would have ended.

    `prior_matches` shrinks the in-run rate toward the base before the comparison. Note it can only
    ever move the LOSING arm -- any record already at or above the base is clipped to the base, and
    shrinking toward the base cannot push it below. See the anchor table in the module docstring
    for why that arm is a judgement call and the other is not.

    `base_rate` defaults to the observed win rate over the runs the caller marked valid -- matches
    won over matches played, which is the rate a continuation should assume. Pass it explicitly to
    share one rate across shards.
    """
    w = np.asarray(wins, dtype=np.float64)
    l = np.asarray(losses, dtype=np.float64)
    max_wins, max_losses = event_limits(event)
    played = w + l
    ok = np.isfinite(w) & np.isfinite(l) & (played > 0)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)

    if base_rate is None:
        tot = float(played[ok].sum())
        base_rate = float(w[ok].sum() / tot) if tot > 0 else 0.5
    # A base of exactly 1 would divide by zero below, and neither bound is reachable in practice.
    base = float(min(max(base_rate, 1e-3), 1.0 - 1e-3))

    out = np.full(w.shape, np.nan, dtype=np.float64)
    term = is_terminal(w, l, max_wins, max_losses)
    out[ok & term] = w[ok & term]

    cen = ok & ~term
    if cen.any():
        p_run = (w[cen] + prior_matches * base) / (played[cen] + prior_matches)
        p = np.minimum(p_run, base)
        remaining = np.maximum(max_losses - l[cen], 0.0)
        out[cen] = np.minimum(w[cen] + remaining * p / (1.0 - p), float(max_wins))
    return out


def censored_return(wins, losses, event: str = "PremierDraft",
                    base_rate: float | None = None,
                    prior_matches: float = DEFAULT_PRIOR_MATCHES, valid=None):
    """The two corrections composed: impute the record, then price it under the stopping rule.

    Step 1 repairs BEHAVIOURAL censoring -- the player walked away -- giving the record they were
    heading for. Step 2 repairs STRUCTURAL censoring -- the event stops at 7 wins or 3 losses, so
    even a complete record is a biased view of p. Neither subsumes the other, and running only
    step 1 (as this did until now) leaves every terminal record scored by a raw win count, which
    treats 7-0 and 7-2 as equally far apart as 3-3 and 4-3.

    -> posterior mean win rate in (0,1), NaN where the run carries no information.
    """
    import numpy as _np
    max_wins, max_losses = event_limits(event)
    fin = impute_final_wins(wins, losses, event, base_rate=base_rate,
                            prior_matches=prior_matches, valid=valid)
    l = _np.asarray(losses, dtype=_np.float64)
    ok = _np.isfinite(fin)
    # A run that hit the win cap ended on a win, so it keeps its own loss count; everything else
    # ended by running out of losses -- which is what the imputation extrapolated it toward.
    imputed_losses = _np.where(fin >= max_wins, l, float(max_losses))
    out = _np.full(fin.shape, _np.nan, dtype=_np.float64)
    if ok.any():
        out[ok] = posterior_win_rate(fin[ok], imputed_losses[ok], max_wins, max_losses)
    return out
