"""Fit -> predict -> score, identically for every baseline and model, so every
comparison uses the same split, features and evaluation contract."""

import copy

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M
from .models import predict_share


def loyo_residuals(model, train: pd.DataFrame) -> np.ndarray:
    """Out-of-sample residuals: refit on all training years but one, predict the
    held-out year. A held-out year carries its own statewide shocks, so these
    residuals include the error a new election brings."""
    res = []
    years = sorted(train.year.unique())
    for y in years:
        tr, va = train[train.year != y], train[train.year == y]
        m = copy.deepcopy(model).fit(tr)
        res.append(va["share"].to_numpy() - predict_share(m, va))
    return np.concatenate(res)


def loyo_residuals_within_state(model, train: pd.DataFrame) -> np.ndarray:
    """Leave-one-year-out residuals with each held-out state's mean removed: the error that
    remains once the statewide level is known. Used for intervals and event probabilities
    when forecasts are anchored to a statewide estimate."""
    res = []
    for y in sorted(train.year.unique()):
        tr, va = train[train.year != y], train[train.year == y]
        m = copy.deepcopy(model).fit(tr)
        r = pd.Series(va["share"].to_numpy() - predict_share(m, va))
        res.append((r - r.groupby(va["state_po"].to_numpy()).transform("mean")).to_numpy())
    return np.concatenate(res)


def run(model, train: pd.DataFrame, target: pd.DataFrame) -> dict:
    m = copy.deepcopy(model).fit(train)
    yhat = predict_share(m, target)
    resid = loyo_residuals(model, train)
    q = float(np.quantile(np.abs(resid), C.INTERVAL_LEVEL))
    tau = float(np.quantile(np.abs(train["swing"]), C.LARGE_SWING_QUANTILE))
    p_event = M.event_probability(target, yhat, resid, tau)
    ev = M.event(target)
    prec, top = M.precision_at_k(p_event, ev)
    flip_true = (target.share > 0.5) != (target.pres_prev > 0.5)
    flip_pred = (yhat > 0.5) != (target.pres_prev > 0.5)
    tp = int((flip_true & flip_pred).sum())
    out = {
        "model": m.name,
        "params": getattr(m, "params_", {}),
        "cv_mae_swing_pp": 100 * getattr(m, "cv_mae_", np.nan),
        "margin_mae_pp": M.margin_mae(target.share, yhat),
        "bias_margin_pp": float(200 * np.mean(yhat - target.share)),
        "precision_at_50": prec,
        "watchlist_hits": int(np.asarray(ev)[top].sum()),
        "events_total": int(ev.sum()),
        "flip_recall": tp / max(int(flip_true.sum()), 1),
        "flips_total": int(flip_true.sum()),
        "interval_halfwidth_margin_pp": 200 * q,
        "coverage_80": M.coverage(target.share, yhat, q),
    }
    return {"summary": out, "fitted": m, "yhat": yhat, "p_event": p_event,
            "q": q, "resid": resid, "watchlist_idx": top, "event": ev}
