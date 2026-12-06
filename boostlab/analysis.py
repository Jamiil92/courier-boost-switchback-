"""Estimation helpers: OLS with fixed effects and heteroskedasticity-robust errors."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Estimate:
    design: str
    lift_pct: float      # estimated % lift in on-time deliveries
    se_pct: float        # standard error of the lift, in % points of lift
    n_units: int         # number of randomized units used in the analysis

    @property
    def ci(self) -> tuple[float, float]:
        z = stats.norm.ppf(0.975)
        return self.lift_pct - z * self.se_pct, self.lift_pct + z * self.se_pct

    def covers(self, truth: float) -> bool:
        lo, hi = self.ci
        return lo <= truth <= hi


def ols_hc1(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and HC1 robust standard errors."""
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    meat = (X * resid[:, None] ** 2).T @ X
    cov = xtx_inv @ meat @ xtx_inv * n / max(n - k, 1)
    return beta, np.sqrt(np.diag(cov))


def treatment_effect(
    df: pd.DataFrame,
    outcome: str,
    fixed_effects: list[str],
    treat_col: str = "treat",
) -> tuple[float, float, float]:
    """Regress an outcome on treatment plus fixed effects.

    Each row is one randomized unit (for a switchback: one unit-block), so
    HC1 errors are already clustered at the level of randomization.
    Returns (effect, standard error, mean outcome in control rows).
    """
    dummies = [
        pd.get_dummies(df[c], prefix=c, drop_first=True, dtype=float)
        for c in fixed_effects
        if df[c].nunique() > 1
    ]
    X = pd.concat([pd.Series(1.0, index=df.index, name="const"),
                   df[treat_col].astype(float)] + dummies, axis=1)
    beta, se = ols_hc1(df[outcome].to_numpy(float), X.to_numpy(float))
    control_mean = df.loc[df[treat_col] == 0, outcome].mean()
    return float(beta[1]), float(se[1]), float(control_mean)
