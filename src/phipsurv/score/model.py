"""Training-only screening, elastic-net Cox tuning and frozen scoring.

Input X has samples on rows and peptide IDs on columns. Clinical columns live
in a separate DataFrame. All transformations fitted on a fold use its TRAINING
patients only. A frozen model always expects the same feature representation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv


@dataclass(frozen=True)
class ScoreSettings:
    representation: str = "binary"  # binary, continuous, raw_fold_change
    top_each: int = 30
    min_prevalence: float = 0.05
    inner_folds: int = 3
    outer_folds: int = 5
    repeats: int = 5
    seed: int = 420
    horizon_months: float = 12.0
    stability_frequency: float = 0.9
    sign_consistency: float = 0.9
    alpha_fractions: tuple[float, ...] = (0.15, 0.35, 0.55, 0.75, 0.95)
    clinical: tuple[tuple[str, str], ...] = ()  # (column, identity|log1p)

    def __post_init__(self):
        if self.representation not in {"binary", "continuous", "raw_fold_change"}:
            raise ValueError("representation must be binary, continuous, or raw_fold_change")
        if not (1 <= self.top_each and 0 <= self.min_prevalence < 0.5 and
                self.inner_folds >= 2 and self.outer_folds >= 2 and self.repeats >= 1 and
                self.horizon_months > 0 and 0 < self.stability_frequency <= 1 and
                0.5 < self.sign_consistency <= 1 and len(self.alpha_fractions) > 0 and
                all(0 < x < 1 for x in self.alpha_fractions)):
            raise ValueError("Invalid score-validation settings")
        if any(how not in {"identity", "log1p"} for _, how in self.clinical):
            raise ValueError("Clinical transforms must be identity or log1p")
        if len(set(name for name, _ in self.clinical)) != len(self.clinical):
            raise ValueError("Duplicate clinical columns")


def outcome(metadata: pd.DataFrame, time_col: str, event_col: str):
    t = pd.to_numeric(metadata[time_col], errors="coerce")
    e = metadata[event_col]
    if not np.isfinite(t.to_numpy()).all() or t.le(0).any() or not e.isin([0, 1]).all():
        raise ValueError("Survival time must be positive and event coded 1=death, 0=censored")
    return Surv.from_arrays(e.astype(bool).to_numpy(), t.to_numpy(dtype=float))


def transform_peptides(x: pd.DataFrame, settings: ScoreSettings) -> pd.DataFrame:
    if x.index.has_duplicates or x.columns.has_duplicates or x.empty:
        raise ValueError("Empty or duplicate sample/peptide IDs")
    numeric = x.apply(pd.to_numeric, errors="raise").astype(float)
    a = numeric.to_numpy()
    if np.isinf(a).any():
        raise ValueError("Infinite peptide values")
    if settings.representation == "binary":
        if not np.isfinite(a).all() or not np.isin(a, [0, 1]).all():
            raise ValueError("Binary mode requires complete 0/1 enrichment calls")
    elif settings.representation == "raw_fold_change":
        if np.any(np.isfinite(a) & (a <= 0)):
            raise ValueError("Raw fold changes must be positive; use continuous for log2 FC")
        numeric = np.log2(numeric)
    # Missing continuous values are imputed from the training partition only.
    return numeric


def transform_clinical(meta: pd.DataFrame, settings: ScoreSettings) -> pd.DataFrame:
    cols = {}
    for name, how in settings.clinical:
        if name not in meta:
            raise KeyError(f"Clinical column {name!r} absent")
        value = pd.to_numeric(meta[name], errors="coerce")
        if how == "log1p":
            if value.dropna().lt(0).any():
                raise ValueError(f"Cannot log1p negative {name}")
            value = np.log1p(value)
        cols[name] = value
    return pd.DataFrame(cols, index=meta.index, dtype=float)


def screened_indices(a: np.ndarray, y, settings: ScoreSettings) -> np.ndarray:
    """Signed univariate Cox score with Breslow treatment of tied deaths."""
    time, event = y["time"], y["event"]
    n, p = a.shape
    if settings.representation == "binary":
        prevalence = a.mean(axis=0)
        eligible = ((prevalence >= settings.min_prevalence) &
                    (prevalence <= 1 - settings.min_prevalence) &
                    (a.sum(axis=0) >= 3) & ((n - a.sum(axis=0)) >= 3))
    else:
        eligible = np.std(a, axis=0) > 1e-8
    if not eligible.any():
        raise ValueError("No nonconstant training peptides available")
    order = np.argsort(time, kind="stable")
    t, e, v = time[order], event[order], a[order]
    t_event = np.unique(t[e])
    if not len(t_event):
        raise ValueError("Training partition has no deaths")
    starts = np.searchsorted(t, t_event, side="left")
    risk_n = n - starts
    risk_sum = np.cumsum(v[::-1], axis=0)[::-1][starts]
    risk_sq = np.cumsum((v * v)[::-1], axis=0)[::-1][starts]
    codes = np.searchsorted(t_event, t[e])
    observed = np.zeros((len(t_event), p), dtype=float)
    np.add.at(observed, codes, v[e])
    d = np.bincount(codes, minlength=len(t_event))
    mean = risk_sum / risk_n[:, None]
    variance = np.maximum(0, risk_sq / risk_n[:, None] - mean * mean)
    u = (observed - d[:, None] * mean).sum(axis=0)
    information = (d[:, None] * variance).sum(axis=0)
    z = np.divide(u, np.sqrt(information), out=np.zeros(p), where=information > 1e-12)
    pos = np.flatnonzero(eligible & (z > 0))
    neg = np.flatnonzero(eligible & (z < 0))
    pos = pos[np.argsort(-z[pos], kind="stable")[:settings.top_each]]
    neg = neg[np.argsort(z[neg], kind="stable")[:settings.top_each]]
    selected = np.r_[pos, neg]
    if len(selected) < 2:
        raise ValueError("Fewer than two peptides passed the survival screen")
    return selected


def _fill(a: np.ndarray, medians: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(a), medians, a)


@dataclass
class FittedScore:
    settings: ScoreSettings
    mode: str
    peptide_features: tuple[str, ...]
    peptide_medians: np.ndarray
    clinical_features: tuple[str, ...]
    clinical_medians: np.ndarray
    scaler: StandardScaler
    estimator: object
    alpha: float | None
    mean: float
    sd: float
    cutoff: float | None
    peptide_beta: dict[str, float]


@dataclass
class StabilityScore:
    """Frozen ensemble of consistently selected peptide coefficients."""

    settings: ScoreSettings
    peptide_beta: dict[str, float]
    mean: float
    sd: float
    cutoff: float | None

    @property
    def peptide_features(self) -> tuple[str, ...]:
        return tuple(self.peptide_beta)


def _design(x: pd.DataFrame, meta: pd.DataFrame, settings: ScoreSettings, mode: str,
            fitted: FittedScore | None = None):
    if mode not in {"peptide", "clinical", "combined"}:
        raise ValueError(f"Unknown model mode: {mode}")
    clinical = (transform_clinical(meta, settings) if mode in {"clinical", "combined"}
                else pd.DataFrame(index=meta.index))
    if mode in {"clinical", "combined"} and not len(settings.clinical):
        raise ValueError("Clinical model requested without clinical variables")
    if fitted is None:
        y = outcome(meta, "__time__", "__event__")
        # Work on TRAINING values only. Missing continuous values get train medians.
        values = x.to_numpy(dtype=float)
        med = np.nanmedian(values, axis=0)
        if np.isnan(med).all():
            raise ValueError("All peptides are missing")
        med = np.where(np.isfinite(med), med, 0)
        keep = screened_indices(_fill(values, med), y, settings) if mode != "clinical" else np.array([], int)
        names = tuple(x.columns[keep])
        pm = med[keep]
        cm = np.array([clinical[col].median() for col in clinical.columns], dtype=float)
        if mode in {"clinical", "combined"} and not np.isfinite(cm).all():
            raise ValueError("A clinical column is entirely missing in training")
    else:
        names, pm = fitted.peptide_features, fitted.peptide_medians
        cm = fitted.clinical_medians
        if mode in {"peptide", "combined"}:
            missing = set(names) - set(x.columns)
            if missing:
                raise ValueError(f"Prediction panel lacks {len(missing)} selected peptides")
    parts = []
    if mode in {"peptide", "combined"}:
        a = x.loc[:, names].to_numpy(dtype=float)
        parts.append(_fill(a, pm))
    if mode in {"clinical", "combined"}:
        if clinical.isna().all().any():
            raise ValueError("Clinical prediction cannot use an entirely missing column")
        parts.append(_fill(clinical.to_numpy(dtype=float), cm))
    values = np.column_stack(parts)
    if not np.isfinite(values).all():
        raise ValueError("Input retains non-finite peptide or clinical values")
    return values, names, pm, tuple(clinical.columns), cm


def _path_position(model, fraction):
    return int(round(fraction * (len(model.alphas_) - 1)))


def _fit_once(x, meta, y, settings, mode, fraction=None):
    # Internal names keep time/status independent of user column labels.
    internal = meta.assign(__time__=y["time"], __event__=y["event"].astype(int))
    values, names, pm, cnames, cm = _design(x, internal, settings, mode)
    scaler = StandardScaler().fit(values)
    z = scaler.transform(values)
    if mode == "clinical":
        estimator = CoxPHSurvivalAnalysis(alpha=0.01).fit(z, y)
        alpha = None
        beta = {}
    else:
        penalty = np.ones(z.shape[1])
        if mode == "combined":
            penalty[len(names):] = 0  # Clinical covariates are retained.
        estimator = CoxnetSurvivalAnalysis(l1_ratio=0.5, n_alphas=40,
                                          alpha_min_ratio=0.05,
                                          penalty_factor=penalty,
                                          max_iter=100000).fit(z, y)
        if len(estimator.alphas_) < 2:
            raise ValueError("Elastic net could not fit a regularization path")
        idx = _path_position(estimator, fraction if fraction is not None else 0.55)
        alpha = float(estimator.alphas_[idx])
        beta = dict(zip(names, (estimator.coef_[:len(names), idx] /
                                scaler.scale_[:len(names)]).tolist()))
    raw = estimator.predict(z, alpha=alpha) if alpha is not None else estimator.predict(z)
    mean, sd = float(raw.mean()), float(raw.std(ddof=1))
    if not np.isfinite(sd) or sd < 1e-10:
        raise ValueError("Trained risk scores have no variance")
    normalized = (raw - mean) / sd
    median = float(np.median(normalized))
    cutoff = median if 0 < np.count_nonzero(normalized > median) < len(raw) else None
    return FittedScore(settings, mode, names, pm, cnames, cm, scaler,
                       estimator, alpha, mean, sd, cutoff, beta)


def predict_score(model: FittedScore | StabilityScore, x: pd.DataFrame,
                  meta: pd.DataFrame) -> pd.DataFrame:
    if x.index.has_duplicates or meta.index.has_duplicates or not x.index.equals(meta.index):
        raise ValueError("Peptide and clinical sample IDs must align exactly")
    if isinstance(model, StabilityScore):
        missing = set(model.peptide_features) - set(x.columns)
        if missing:
            raise ValueError(f"Prediction panel lacks {len(missing)} selected peptides")
        raw = x.loc[:, model.peptide_features].dot(pd.Series(model.peptide_beta)).to_numpy()
    else:
        values, *_ = _design(x, meta, model.settings, model.mode, fitted=model)
        z = model.scaler.transform(values)
        raw = (model.estimator.predict(z, alpha=model.alpha) if model.alpha is not None
               else model.estimator.predict(z))
    score = (raw - model.mean) / model.sd
    groups = (np.where(score > model.cutoff, "high", "low") if model.cutoff is not None
              else np.repeat("unstratifiable", len(score)))
    return pd.DataFrame({"raw_log_hazard": raw, "score": score,
                         "risk_group": groups},
                        index=x.index)


def fit_score(x: pd.DataFrame, meta: pd.DataFrame, settings: ScoreSettings,
              mode: str, time_col: str, event_col: str, seed: int):
    y = outcome(meta, time_col, event_col)
    if mode == "clinical":
        return _fit_once(x, meta, y, settings, mode)
    folds = StratifiedKFold(settings.inner_folds, shuffle=True, random_state=seed)
    score_by_fraction = np.full((settings.inner_folds, len(settings.alpha_fractions)), np.nan)
    for i, (tr, va) in enumerate(folds.split(x, y["event"])):
        # One training-only screen and Cox path per inner fold; score every path position.
        partial = _fit_once(x.iloc[tr], meta.iloc[tr], y[tr], settings, mode)
        for j, fraction in enumerate(settings.alpha_fractions):
            partial.alpha = float(partial.estimator.alphas_[_path_position(partial.estimator, fraction)])
            risk = predict_score(partial, x.iloc[va], meta.iloc[va]).raw_log_hazard.to_numpy()
            if np.std(risk) < 1e-10:
                continue
            try:
                score_by_fraction[i, j] = concordance_index_censored(
                    y["event"][va], y["time"][va], risk)[0]
            except ValueError:
                pass
    if np.isnan(score_by_fraction).all():
        raise ValueError("No evaluable inner folds")
    means = np.nanmean(score_by_fraction, axis=0)
    fraction = settings.alpha_fractions[int(np.nanargmax(means))]
    return _fit_once(x, meta, y, settings, mode, fraction)


def stability_table(coefficients: list[dict[str, float]], settings: ScoreSettings):
    """Selection frequency and sign among selected fits; absent = zero."""
    frame = pd.DataFrame(coefficients).fillna(0.0)
    if frame.empty:
        return pd.DataFrame(), pd.Series(dtype=float)
    present = frame.abs() > 1e-9
    freq = present.mean(axis=0)
    pos = frame.gt(1e-9).sum(axis=0).div(present.sum(axis=0).replace(0, np.nan))
    neg = frame.lt(-1e-9).sum(axis=0).div(present.sum(axis=0).replace(0, np.nan))
    direction = pd.concat([pos, neg], axis=1).max(axis=1)
    tab = pd.DataFrame({"selection_frequency": freq, "sign_consistency": direction,
                        "mean_beta_including_zeros": frame.mean(axis=0),
                        "positive_fraction_selected": pos,
                        "negative_fraction_selected": neg})
    tab["stable"] = ((freq >= settings.stability_frequency) &
                     (direction >= settings.sign_consistency))
    tab.index.name = "peptide"
    return tab.sort_values(["stable", "selection_frequency"], ascending=False), tab.loc[tab.stable, "mean_beta_including_zeros"]
