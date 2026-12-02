"""Baselines and candidate models. All models predict the swing
(Senate share - county's last presidential share); prediction = pres_prev + swing."""

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

warnings.filterwarnings("ignore", category=UserWarning)


def design(df: pd.DataFrame, feats: list[str], interact: bool = True) -> np.ndarray:
    """Features plus the president's-party sign and sign x feature interactions,
    so linear models can learn that a county's midterm swing depends on which
    party holds the White House."""
    X = df[feats].to_numpy(dtype=float)
    s = df["sign"].to_numpy(dtype=float)[:, None]
    if not interact:
        return np.hstack([X, s])
    return np.hstack([X, s, X * s])


# ------------------------------------------------------------------ baselines
class Persistence:
    """B1: the county votes exactly like its last presidential election."""
    name = "B1 persistence"

    def fit(self, df, feats=None):
        return self

    def predict_swing(self, df):
        return np.zeros(len(df))


class UniformMidtermSwing:
    """B2: last presidential share shifted by the average historical midterm
    swing against the president's party (estimated on training years only)."""
    name = "B2 uniform midterm swing"

    def fit(self, df, feats=None):
        self.m_ = float(np.mean(df["sign"] * df["swing"]))
        return self

    def predict_swing(self, df):
        return df["sign"].to_numpy() * self.m_


# ------------------------------------------------------------------ models
class SkWrapper:
    def __init__(self, name, make, grid, feats, interact=True):
        self.name, self.make, self.grid, self.feats, self.interact = name, make, grid, feats, interact

    def _cv_score(self, df, params):
        gkf = GroupKFold(n_splits=5)
        X, y, groups = design(df, self.feats, self.interact), df["swing"].to_numpy(), df["state_po"].to_numpy()
        errs = []
        for tr, va in gkf.split(X, y, groups):
            m = self.make(**params).fit(X[tr], y[tr])
            errs.append(np.mean(np.abs(m.predict(X[va]) - y[va])))
        return float(np.mean(errs))

    def fit(self, df, feats=None):
        # hyper-parameters chosen by 5-fold CV grouped by state, inside the training years only
        scores = [(self._cv_score(df, p), i) for i, p in enumerate(self.grid)]
        self.cv_mae_, best = min(scores)
        self.params_ = self.grid[best]
        self.model_ = self.make(**self.params_).fit(design(df, self.feats, self.interact), df["swing"].to_numpy())
        return self

    def predict_swing(self, df):
        return self.model_.predict(design(df, self.feats, self.interact))


def _make_ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _make_lasso(alpha):
    return make_pipeline(StandardScaler(), Lasso(alpha=alpha, max_iter=20000))


def _make_lgbm(n, leaves, mcs, seed=C.SEED):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(objective="l1", n_estimators=n, learning_rate=0.03,
                         num_leaves=leaves, min_child_samples=mcs,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                         random_state=seed, verbose=-1)


def ridge(feats):
    return SkWrapper("Ridge", _make_ridge, [{"alpha": a} for a in (0.1, 1, 10, 100, 1000)], feats)


def lasso(feats):
    return SkWrapper("Lasso", _make_lasso, [{"alpha": a} for a in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3)], feats)


def lgbm(feats, seed=C.SEED):
    grid = [{"n": n, "leaves": l, "mcs": m, "seed": seed}
            for n in (300, 600) for l in (7, 15) for m in (40, 100)]
    return SkWrapper("LightGBM", _make_lgbm, grid, feats, interact=False)


class GAM:
    """Additive model: a spline per continuous feature, linear sign term and
    sign x feature interactions for the strongest predictors."""
    name = "GAM"

    def __init__(self, feats, lams=(0.6, 6, 60)):
        self.feats, self.lams = feats, lams

    def _X(self, df):
        return design(df, self.feats, interact=True)

    def _make(self, lam):
        from pygam import LinearGAM, l, s
        k = len(self.feats)
        terms = s(0, n_splines=8, lam=lam)
        for j in range(1, k):
            terms += s(j, n_splines=8, lam=lam)
        for j in range(k, 2 * k + 1):           # sign and sign x feature: linear
            terms += l(j, lam=lam)
        return LinearGAM(terms)

    def fit(self, df, feats=None):
        X, y, groups = self._X(df), df["swing"].to_numpy(), df["state_po"].to_numpy()
        res = []
        for lam in self.lams:
            errs = []
            for tr, va in GroupKFold(n_splits=5).split(X, y, groups):
                m = self._make(lam).fit(X[tr], y[tr])
                errs.append(np.mean(np.abs(m.predict(X[va]) - y[va])))
            res.append((float(np.mean(errs)), lam))
        self.cv_mae_, self.params_ = min(res)[0], {"lam": min(res)[1]}
        self.model_ = self._make(self.params_["lam"]).fit(X, y)
        return self

    def predict_swing(self, df):
        return self.model_.predict(self._X(df))


def predict_share(model, df):
    return np.clip(df["pres_prev"].to_numpy() + model.predict_swing(df), 0.001, 0.999)
