"""ExaEpi's per-setting infections (agent.context_diag), rescaled to the infections that occurred.

With context_diag, ExaEpi credits each interaction context (setting) v with sum_i p_iv, where p_iv is
susceptible agent i's probability of being infected in v alone (AgentContainer::sumContextInfections:
1 - prob_after / prob_before around that context's interaction). An agent at risk in several settings
on the same day has only one chance of infection, P_i = 1 - prod_v (1 - p_iv), which is less than
sum_v p_iv, so the settings' credits overlap and add up to slightly more than the infections (0.6-0.9%
more in the paper's runs).

The principled split is by competing risks: each setting's share of an agent's infection is its share
of the agent's hazard, -ln(1 - p_iv), so setting v is credited with P_i * h_iv / sum_u h_iu, and the
credits add up to P_i exactly -- what Epicast does in effect, attributing each infection to a setting
in proportion to the exposure accumulated in it. That needs each agent's per-setting risks, which
ExaEpi doesn't output. Instead, each day's credits are scaled by one factor so that they add up to that
day's new infections (NewI): the same correction, applied to the day's totals rather than agent by
agent, which differs from it only in how the overlap -- under 1% of the infections -- is shared out
between the settings.

The factor comes from the run's statewide .dat file, whose row for day N matches its per-block-group
case file casesNNNNN, so the same factors rescale the case files' columns too. Day 0's infections are
the seeded ones, with no setting, so its factor is 0 (its credits are 0 anyway).
"""
import numpy as np
import pandas as pd

# The per-context columns, in the output file's order (InfectionContext in AgentDefinitions.H)
CONTEXT_COLS = ["EWork", "EHosp", "ESchool", "ENbhD", "ECommD", "EHH", "ENC", "ENbhN", "ECommN"]


def daily_factors(dat):
    """{day: factor} scaling each day's context columns of the .dat DataFrame dat to its NewI; 0 on a
    day with no credits (the seeding day)."""
    total = dat[CONTEXT_COLS].sum(axis=1)
    factor = np.where(total > 0, dat["NewI"] / total.where(total > 0, 1.0), 0.0)
    return pd.Series(factor, index=dat["Day"].to_numpy())


def rescale_dat(dat):
    """dat (a run's .dat as a DataFrame) with its context columns rescaled to each day's NewI. A run
    without the columns (context_diag off) is returned unchanged."""
    if not all(c in dat.columns for c in CONTEXT_COLS):
        return dat
    dat = dat.copy()
    dat[CONTEXT_COLS] = dat[CONTEXT_COLS].mul(daily_factors(dat).to_numpy(), axis=0)
    return dat


def rescale_cases(cases, factor):
    """A per-block-group case file's DataFrame with its context columns (those it has) scaled by
    factor, its day's entry of daily_factors."""
    cols = [c for c in CONTEXT_COLS if c in cases.columns]
    cases = cases.copy()
    cases[cols] = cases[cols] * factor
    return cases
