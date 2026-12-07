"""Evaluation contract: margin MAE, watchlist precision@50, interval coverage,
state-clustered bootstrap, and the state vs county error decomposition."""

import numpy as np
import pandas as pd

from . import config as C


def margin_mae(y, yhat):
    """Mean absolute error of the county two-party margin, in percentage points.
    margin = 2*share - 1, so 1 point of share = 2 points of margin."""
    return float(200 * np.mean(np.abs(np.asarray(yhat) - np.asarray(y))))


def event(df: pd.DataFrame, share_col="share", threshold=None) -> np.ndarray:
    """Counties the desk should have covered: the winner differs from the county's last
    presidential winner (flip), or the swing is in the top 10% of the test year. `threshold`
    (an absolute share swing) fixes the large-swing cut, e.g. when scoring a subset of states."""
    flip = (df[share_col] > 0.5) != (df["pres_prev"] > 0.5)
    sw = (df[share_col] - df["pres_prev"]).abs()
    large = sw >= (sw.quantile(C.LARGE_SWING_QUANTILE) if threshold is None else threshold)
    return (flip | large).to_numpy()


def event_probability(df, yhat, resid, tau):
    """P(event) per county from the empirical out-of-sample residual distribution
    (leave-one-year-out residuals of the same model): simulate share = yhat + r."""
    sims = np.asarray(yhat)[:, None] + np.asarray(resid)[None, :]
    prev = df["pres_prev"].to_numpy()[:, None]
    flip = (sims > 0.5) != (prev > 0.5)
    large = np.abs(sims - prev) >= tau
    return (flip | large).mean(axis=1)


def precision_at_k(score, ev, k=C.WATCHLIST_SIZE):
    idx = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(np.mean(np.asarray(ev)[idx])), idx


def wilson(p, n, z=1.96):
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h


def coverage(y, yhat, q):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat)) <= q))


def cluster_bootstrap_gain(df, yhat_model, yhat_base, n=C.N_BOOT, seed=C.SEED):
    """Relative MAE gain 1 - MAE_model/MAE_base, resampling whole states, because
    county errors within a state share the candidate effect and are not independent."""
    rng = np.random.default_rng(seed)
    e_m = np.abs(np.asarray(yhat_model) - df["share"].to_numpy())
    e_b = np.abs(np.asarray(yhat_base) - df["share"].to_numpy())
    states = df["state_po"].to_numpy()
    uniq = np.unique(states)
    idx_by = {s: np.where(states == s)[0] for s in uniq}
    gains, diffs = [], []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_by[s] for s in pick])
        gains.append(1 - e_m[ii].mean() / e_b[ii].mean())
        diffs.append(200 * (e_b[ii].mean() - e_m[ii].mean()))
    g, d = np.array(gains), np.array(diffs)
    return {
        "rel_gain": float(1 - e_m.mean() / e_b.mean()),
        "rel_gain_ci": [float(np.quantile(g, .025)), float(np.quantile(g, .975))],
        "mae_diff_pp": float(200 * (e_b.mean() - e_m.mean())),
        "mae_diff_ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
        "p_no_gain": float(np.mean(d <= 0)),
    }


def decompose(df, yhat):
    """Split county error into the statewide shift every county shared and the
    county-specific remainder. Oracle MAE = error if the statewide result were known."""
    e = np.asarray(yhat) - df["share"].to_numpy()
    state_mean = pd.Series(e).groupby(df["state_po"].to_numpy()).transform("mean").to_numpy()
    within = e - state_mean
    mse = np.mean(e**2)
    return {
        "mse_share_state": float(np.mean(state_mean**2) / mse),
        "mse_share_county": float(np.mean(within**2) / mse),
        "state_bias_by_state_pp": {s: float(200 * v) for s, v in
                                   pd.Series(e).groupby(df["state_po"].to_numpy()).mean().items()},
        # county-average shift: removes each state's mean county error (an oracle on county errors)
        "oracle_county_mean_shift_mae": float(200 * np.mean(np.abs(within))),
    }


def statewide_known(df, yhat):
    """Shift each state's forecasts so the vote-weighted statewide two-party share equals the
    actual statewide result (what a perfect statewide poll would give). Weights are the
    actual two-party votes; the county pattern of the forecast is kept."""
    w = (df["dem_votes"] + df["rep_votes"]).to_numpy(dtype=float)
    y = df["share"].to_numpy()
    yh = np.asarray(yhat, dtype=float)
    st = df["state_po"].to_numpy()
    out = yh.copy()
    for s_ in np.unique(st):
        k = st == s_
        out[k] = yh[k] + (np.average(y[k], weights=w[k]) - np.average(yh[k], weights=w[k]))
    return np.clip(out, 0.001, 0.999)


def anchor_to_states(df, yhat, state_share: dict, weights=None):
    """Shift each state's county forecasts so their weighted average equals a statewide
    two-party estimate (e.g. a polling average). Weights default to the county's last
    presidential vote, which is known at the decision moment. States without an estimate
    are left unchanged."""
    w = np.exp(df["log_pres_votes"].to_numpy()) if weights is None else np.asarray(weights, dtype=float)
    yh = np.asarray(yhat, dtype=float).copy()
    st = df["state_po"].to_numpy()
    for s_, target in state_share.items():
        k = st == s_
        if k.any():
            yh[k] = yh[k] + (target - np.average(yh[k], weights=w[k]))
    return np.clip(yh, 0.001, 0.999)
