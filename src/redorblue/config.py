"""Project-wide settings. Every number that defines the evaluation contract lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
PREDICTIONS = OUT / "predictions"
MODELS = OUT / "models"

SEED = 2026

# Midterm Senate elections in the panel. 2026 is the sealed test year.
MIDTERMS = [2010, 2014, 2018, 2022, 2026]
TEST_YEAR = 2026
BACKTEST_YEAR = 2022            # used only to choose between models
TRAIN_YEARS_BACKTEST = [2014, 2018]
TRAIN_YEARS_FINAL = [2014, 2018, 2022]
SENSITIVITY_YEAR = 2010         # ACS 2009 was released after the 2010 election -> leak flag

# Party of the sitting president at each midterm (+1 = Republican president,
# so the "midterm penalty" pushes counties toward Democrats; -1 = Democratic president).
PRESIDENT_SIGN = {2010: -1, 2014: -1, 2018: +1, 2022: -1, 2026: +1}

# 2026 test states: a 2026 Senate race with D and R nominees and full county coverage
# in the pinned Pushbuild snapshot. ID is excluded (no Democratic nominee: R vs independent).
TEST_STATES_2026 = ["AR", "CO", "FL", "GA", "IA", "LA", "MN", "NC", "OH", "SC", "TX", "VA"]
MAX_THIRD_PARTY_SHARE = 0.30   # audit correction: not a D-vs-R contest above this
SPECIAL_2026 = ["FL", "OH"]     # special elections in 2026; excluded in a sensitivity check

# Decision setting
WATCHLIST_SIZE = 50             # counties the election desk can cover
LARGE_SWING_QUANTILE = 0.90     # "large swing" = top 10% |swing vs last presidential result|
INTERVAL_LEVEL = 0.80

# Rejection evidence fixed in the proposal (Nov 11, 2026)
MIN_REL_MAE_GAIN = 0.10         # model must beat B2 by >= 10% in MAE
NONLINEAR_MIN_GAIN = 0.05       # nonlinear model kept only if >= 5% better than regularized linear (2022 backtest)
COVERAGE_OK = (0.70, 0.90)
N_BOOT = 2000

ACS_FEATURES = [
    "log_pop", "median_age", "log_income", "pct_ba_plus", "pct_nh_white",
    "pct_nh_black", "pct_hispanic", "pct_owner_occ", "pct_poverty", "pct_foreign_born",
]
ELECTORAL_FEATURES = [
    "pres_prev", "pres_trend", "log_pres_votes", "state_pres_prev",
    "sen_dev_rel", "has_sen_dev",
]
