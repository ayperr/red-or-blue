"""Version 2: president-aligned representation and course-based candidate models.
See docs/PREREGISTRATION_v2.md. All models predict the aligned swing t; the forecast is
share_hat = pres_prev - sign * t_hat."""

import copy

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import config as C
from . import ingest

SEAT_FEATURES = ["seat_prev_aligned"]
ALIGNED_PARTISAN = ["pres_prev_aligned", "state_pres_prev_aligned"]
BASE_FEATURES = ALIGNED_PARTISAN + ["log_pres_votes"] + C.ACS_FEATURES
ALL_FEATURES = BASE_FEATURES + SEAT_FEATURES
SPECIAL_SEAT_PREV = {(2026, "FL"): 2022, (2026, "OH"): 2022}   # class-3 specials: last race for that seat


def align(share, sign):
    return 0.5 - np.asarray(sign) * (np.asarray(share) - 0.5)


def add_v2_features(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    p["pres_prev_aligned"] = align(p.pres_prev, p.sign)
    p["state_pres_prev_aligned"] = align(p.state_pres_prev, p.sign)
    p["t"] = align(p.share, p.sign) - p.pres_prev_aligned          # aligned swing (target)
    # previous regular race for the same seat (E-6), statewide two-party D share, aligned
    h = ingest.load_heideman()
    s = h[h.office == "senate"]
    st = s.groupby(["year", "state_po"])[["dem_votes", "rep_votes"]].sum()
    st = (st.dem_votes / (st.dem_votes + st.rep_votes)).rename("d")
    prev = []
    for E, s_ in zip(p.year, p.state_po):
        y = SPECIAL_SEAT_PREV.get((E, s_), E - 6)
        v = st.get((y, s_), np.nan)
        prev.append(np.nan if (pd.isna(v) or v in (0.0, 1.0)) else v)   # unopposed races carry no information
    p["seat_prev_d"] = prev
    p["seat_prev_d"] = p.seat_prev_d.fillna(p.state_pres_prev)
    p["seat_prev_aligned"] = align(p.seat_prev_d, p.sign)
    return p


def predict_share(model, df):
    t_hat = model.predict_t(df)
    return np.clip(df["pres_prev"].to_numpy() - df["sign"].to_numpy() * t_hat, 0.001, 0.999)


# ------------------------------------------------------------------ candidates
class B2:
    name = "B2"

    def __init__(self, feats=None):
        self.feats = feats

    def fit(self, df):
        self.m_ = float(df["t"].mean())
        return self

    def predict_t(self, df):
        return np.full(len(df), self.m_)


def _grouped_cv(make, grid, X, y, groups):
    best = None
    for params in grid:
        errs = []
        for tr, va in GroupKFold(n_splits=5).split(X, y, groups):
            m = make(**params).fit(X[tr], y[tr])
            errs.append(np.mean(np.abs(m.predict(X[va]) - y[va])))
        score = float(np.mean(errs))
        if best is None or score < best[0]:
            best = (score, params)
    return best


class SkResidual:
    """B2 mean + a scikit-learn regressor on the deviation from it."""

    def __init__(self, name, make, grid, feats):
        self.name, self.make, self.grid, self.feats = name, make, grid, feats

    def fit(self, df):
        self.m_ = float(df["t"].mean())
        X, y = df[self.feats].to_numpy(float), df["t"].to_numpy() - self.m_
        self.cv_mae_, self.params_ = _grouped_cv(self.make, self.grid, X, y, df["state_po"].to_numpy())
        self.model_ = self.make(**self.params_).fit(X, y)
        return self

    def predict_t(self, df):
        return self.m_ + self.model_.predict(df[self.feats].to_numpy(float))


def _ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _svr(C_, eps):
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=C_, epsilon=eps, gamma="scale"))


def _lgbm(n, leaves, mcs):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(objective="l1", n_estimators=n, learning_rate=0.03, num_leaves=leaves,
                         min_child_samples=mcs, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                         random_state=C.SEED, verbose=-1)


def _mlp(alpha, width):
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(width,), alpha=alpha,
                                                        early_stopping=True, validation_fraction=0.15,
                                                        max_iter=2000, random_state=C.SEED))


def ridge(feats):
    return SkResidual("V2-R ridge", _ridge, [{"alpha": a} for a in (1, 10, 100, 1e3, 1e4, 1e5)], feats)


def svr(feats):
    return SkResidual("V2-S SVR", _svr, [{"C_": c, "eps": e} for c in (0.01, 0.1, 1.0) for e in (0.01, 0.03)], feats)


def lgbm(feats):
    return SkResidual("V2-G LightGBM", _lgbm, [{"n": n, "leaves": l, "mcs": m}
                                               for n in (150, 300) for l in (3, 7) for m in (100, 400)], feats)


def mlp(feats):
    return SkResidual("V2-N neural net", _mlp, [{"alpha": a, "width": w} for a in (1e-2, 1.0) for w in (8, 32)], feats)


class ClusterTypes:
    """B2 mean + shrunken mean deviation of k-means county types (Weeks 9-11).
    Clusters use standardized non-partisan county features only; K is chosen on the training
    counties by silhouette among K with mean bootstrap ARI >= 0.6 (stability); shrinkage
    lambda by grouped CV."""
    name = "V2-K county types"

    def __init__(self, feats, ks=(3, 4, 5, 6, 8), lambdas=(0, 50, 200, 1000)):
        self.cfeats = ["log_pres_votes"] + C.ACS_FEATURES
        self.ks, self.lambdas = ks, lambdas

    def _choose_k(self, Z):
        rng = np.random.default_rng(C.SEED)
        best = None
        sample = rng.choice(len(Z), size=min(3000, len(Z)), replace=False)
        for k in self.ks:
            km = KMeans(n_clusters=k, n_init=10, random_state=C.SEED).fit(Z)
            sil = silhouette_score(Z[sample], km.labels_[sample])
            aris = []
            for b in range(5):
                idx = rng.choice(len(Z), size=len(Z), replace=True)
                kb = KMeans(n_clusters=k, n_init=5, random_state=b).fit(Z[idx])
                aris.append(adjusted_rand_score(km.labels_, kb.predict(Z)))
            stab = float(np.mean(aris))
            if stab >= 0.6 and (best is None or sil > best[1]):
                best = (k, sil, stab)
        return best or (self.ks[0], np.nan, np.nan)

    def _effects(self, lab, dev, lam):
        s = pd.DataFrame({"c": lab, "d": dev}).groupby("c").d.agg(["sum", "count"])
        return (s["sum"] / (s["count"] + lam)).to_dict()

    def fit(self, df):
        self.m_ = float(df["t"].mean())
        self.scaler_ = StandardScaler().fit(df[self.cfeats])
        Z = self.scaler_.transform(df[self.cfeats])
        self.k_, self.silhouette_, self.stability_ = self._choose_k(Z)
        self.km_ = KMeans(n_clusters=self.k_, n_init=10, random_state=C.SEED).fit(Z)
        lab, dev, groups = self.km_.labels_, df["t"].to_numpy() - self.m_, df["state_po"].to_numpy()
        best = None
        for lam in self.lambdas:
            errs = []
            for tr, va in GroupKFold(n_splits=5).split(Z, dev, groups):
                eff = self._effects(lab[tr], dev[tr], lam)
                pred = np.array([eff.get(c, 0.0) for c in lab[va]])
                errs.append(np.mean(np.abs(pred - dev[va])))
            if best is None or np.mean(errs) < best[0]:
                best = (float(np.mean(errs)), lam)
        self.cv_mae_, self.lambda_ = best
        self.params_ = {"k": self.k_, "lambda": self.lambda_, "silhouette": self.silhouette_,
                        "stability_ari": self.stability_}
        self.eff_ = self._effects(lab, dev, self.lambda_)
        return self

    def predict_t(self, df):
        lab = self.km_.predict(self.scaler_.transform(df[self.cfeats]))
        return self.m_ + np.array([self.eff_.get(c, 0.0) for c in lab])


CANDIDATES = {
    "B2": lambda f: B2(f),
    "V2-R": ridge, "V2-K": lambda f: ClusterTypes(f), "V2-S": svr, "V2-G": lgbm, "V2-N": mlp,
}


def fit_copy(model, df):
    return copy.deepcopy(model).fit(df)
