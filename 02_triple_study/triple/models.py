"""City-level synthetic control (SC) and synthetic DiD (SDID) for three NO2 sources.

Treated: Warsaw (CTZ from 2025Q1), Kraków (CTZ from 2026Q1). Outcome: log of the quarterly mean, so effects are
relative changes (100 * (exp(ATT) - 1) %). Weather is partialled out first: the log outcome is regressed on the
weather covariates with unit and quarter fixed effects, using never-treated units only, and the residual enters
SC / SDID (the covariate step of Arkhangelsky et al. 2021).

Estimators per treated city
  SC   : synthetic control on pre-period-demeaned series (Ferman & Pinto 2021), simplex weights,
         ATT = mean post-period gap
  SDID : synthetic difference-in-differences (Arkhangelsky et al. 2021), unit + time weights
Pooled effect (sources with both cities): mean of the two city ATTs.

Inference (placebo in space)
  single city : every control unit takes the treated role (same start, other controls as donors)
  pooled      : every ordered pair (A, B) of control units plays (Warsaw, Kraków) with their start dates,
                pooled placebo = mean of the two, donors = the remaining controls
  p = (1 + #{|placebo| >= |ATT|}) / (1 + #placebos)
  95 % range of effects consistent with the data: ATT minus the 2.5 / 97.5 % quantiles of the placebo
  distribution (test inversion under a constant additive effect in logs)
Placebo in time: start moved 4 quarters earlier, data up to the quarter before the real start.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

START = {"Warszawa": "2025Q1", "Kraków": "2026Q1"}
FAKE = {"Warszawa": ("2024Q1", "2024Q4"), "Kraków": ("2025Q1", "2025Q4")}


# ------------------------------------------------------------------ weights
def simplex(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """min ||A w - b||², w >= 0, sum w = 1   (A: periods x donors)"""
    k = A.shape[1]
    r = minimize(lambda w: np.sum((A @ w - b) ** 2), np.full(k, 1 / k), jac=lambda w: 2 * A.T @ (A @ w - b),
                 bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP",
                 options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def simplex_ls(A, b, reg):
    """min ||c + A w - b||² + reg ||w||²  (SDID unit / time weights with intercept)"""
    k = A.shape[1]
    x0 = np.r_[np.mean(b - A.mean(1)), np.full(k, 1 / k)]
    f = lambda v: (v[0] + A @ v[1:] - b) @ (v[0] + A @ v[1:] - b) + reg * v[1:] @ v[1:]
    g = lambda v: np.r_[2 * (v[0] + A @ v[1:] - b).sum(), 2 * A.T @ (v[0] + A @ v[1:] - b) + 2 * reg * v[1:]]
    r = minimize(f, x0, jac=g, bounds=[(None, None)] + [(0, 1)] * k, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12},
                 constraints=[{"type": "eq", "fun": lambda v: v[1:].sum() - 1, "jac": lambda v: np.r_[0, np.ones(k)]}])
    w = np.clip(r.x[1:], 0, None)
    return w / w.sum()


def sc(y: np.ndarray, Y0: np.ndarray, g: int):
    """y: treated series (T), Y0: donors (J x T), g: first treated period -> gap path, weights"""
    yd, Yd = y - y[:g].mean(), Y0 - Y0[:, :g].mean(1, keepdims=True)
    w = simplex(Yd[:, :g].T, yd[:g])
    return yd - w @ Yd, w


def sdid(y: np.ndarray, Y0: np.ndarray, g: int):
    pre, post = np.arange(g), np.arange(g, len(y))
    sigma = np.std(np.diff(Y0[:, pre], axis=1), ddof=1)
    zeta = len(post) ** 0.25 * sigma
    om = simplex_ls(Y0[:, pre].T, y[pre], zeta ** 2 * len(pre))
    lam = simplex_ls(Y0[:, pre], Y0[:, post].mean(1), (1e-6 * sigma) ** 2 * len(Y0))
    d = y - om @ Y0
    return d - lam @ d[pre], om


EST = {"SC": sc, "SDID": sdid}


# ------------------------------------------------------------------ data helpers
def residualise(d: pd.DataFrame, X: list[str], treated: list[str]) -> pd.DataFrame:
    """log outcome net of weather (unit + period FE, coefficients from never-treated units)"""
    d = d.copy()
    d["y"] = np.log(d["value"])
    if not X:
        d["r"] = d["y"]
        return d
    c = d[~d.unit.isin(treated)]
    dm = lambda s, df: s - s.groupby(df.unit).transform("mean") - s.groupby(df.period).transform("mean") + s.mean()
    Z = np.column_stack([dm(c[x], c) for x in X])
    beta = np.linalg.lstsq(Z, dm(c["y"], c), rcond=None)[0]
    d["r"] = d["y"] - d[X].values @ beta
    return d


@dataclass
class Design:
    """one source: wide matrix of residualised log outcomes, treated rows and their donor pools"""
    R: pd.DataFrame                    # units x periods
    treated: dict                      # city -> row label of the treated unit
    donors: dict                       # city -> list of row labels of the donor units (same kind as the treated)
    controls: list                     # control "cities" (placebo units)
    donor_of: dict                     # city -> {control city -> row label} (to build placebos)


def att(path: np.ndarray, g: int) -> float:
    return float(path[g:].mean())


def estimate(D: Design, est: str, periods=None, start=START):
    """ATT per treated city + gap paths + donor weights"""
    per = list(D.R.columns) if periods is None else periods
    out = {}
    for city, row in D.treated.items():
        g = per.index(start[city])
        y = D.R.loc[row, per].values
        Y0 = D.R.loc[D.donors[city], per].values
        path, w = EST[est](y, Y0, g)
        out[city] = dict(att=att(path, g), path=path, weights=dict(zip(D.donors[city], w)), g=g)
    return out


def placebo_single(D: Design, est: str, city: str, periods=None, start=START) -> np.ndarray:
    per = list(D.R.columns) if periods is None else periods
    g = per.index(start[city])
    rows = D.donor_of[city]
    res = []
    for c, row in rows.items():
        donors = [r for cc, r in rows.items() if cc != c]
        path, _ = EST[est](D.R.loc[row, per].values, D.R.loc[donors, per].values, g)
        res.append(att(path, g))
    return np.array(res)


def placebo_pooled(D: Design, est: str, periods=None, start=START) -> np.ndarray:
    per = list(D.R.columns) if periods is None else periods
    cities = list(D.treated)
    res = []
    for a, b in itertools.permutations(D.controls, 2):
        vals = []
        for city, pc in zip(cities, (a, b)):
            rows = D.donor_of[city]
            g = per.index(start[city])
            donors = [r for cc, r in rows.items() if cc not in (a, b)]
            path, _ = EST[est](D.R.loc[rows[pc], per].values, D.R.loc[donors, per].values, g)
            vals.append(att(path, g))
        res.append(np.mean(vals))
    return np.array(res)


def summarise(value: float, placebos: np.ndarray) -> dict:
    p = (1 + np.sum(np.abs(placebos) >= abs(value) - 1e-12)) / (1 + len(placebos))
    lo, hi = value - np.quantile(placebos, 0.975), value - np.quantile(placebos, 0.025)
    pct = lambda v: 100 * (np.exp(v) - 1)
    return dict(att_log=value, effect_pct=pct(value), p_perm=p, n_placebo=len(placebos),
                rank=int(1 + np.sum(placebos < value)), ci95_low_pct=pct(lo), ci95_high_pct=pct(hi),
                placebo_sd_log=float(np.std(placebos)))
