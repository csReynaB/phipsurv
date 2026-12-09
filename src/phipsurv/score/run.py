"""Cohort orchestration and outputs for the linear PhIP-Seq survival score."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc

from phipsurv.io.data_handler import Config, FeatureManager, MetadataHandler, OligosHandler, _read_table
from phipsurv.score.model import (ScoreSettings, StabilityScore, fit_score, outcome, predict_score,
                                 stability_table, transform_clinical, transform_peptides)


def _filter(meta: pd.DataFrame, conditions: dict) -> pd.DataFrame:
    result = meta
    for column, accepted in conditions.items():
        if column not in result:
            raise KeyError(f"Cohort filter column {column!r} absent")
        choices = accepted if isinstance(accepted, list) else [accepted]
        result = result.loc[result[column].isin(choices)]
    if result.empty:
        raise ValueError(f"No patients match cohort filters {conditions}")
    return result


def _score_options(cfg: Config):
    options = cfg.survival.get("score")
    if not isinstance(options, dict):
        raise ValueError("Set survival.score in the YAML configuration")
    clinical = options.get("clinical", {})
    if not isinstance(clinical, dict):
        raise ValueError("survival.score.clinical must map column names to transforms")
    fields = {k: options[k] for k in (
        "representation", "top_each", "min_prevalence", "inner_folds", "outer_folds",
        "repeats", "seed", "horizon_months", "stability_frequency",
        "sign_consistency") if k in options}
    fields["clinical"] = tuple((str(k), str(v)) for k, v in clinical.items())
    return options, ScoreSettings(**fields)


def _input_data(cfg: Config, settings: ScoreSettings):
    handler = MetadataHandler(cfg)
    meta = handler.get_individuals_metadata_df()
    oligos = OligosHandler(cfg)
    raw = oligos.get_oligos_df()
    if not meta.index.isin(raw.index).all():
        absent = meta.index.difference(raw.index)
        raise ValueError(f"Metadata contains {len(absent)} samples missing from peptide data")
    x, _ = FeatureManager(cfg, handler, oligos, with_oligos=True,
                          with_additional_features=False,
                          prevalence_threshold_min=0,
                          prevalence_threshold_max=100).get_features_target()
    return transform_peptides(x, settings), meta.loc[x.index], oligos


def _c(y, risk):
    try:
        return float(concordance_index_censored(y["event"], y["time"], np.asarray(risk))[0])
    except ValueError:
        return None


def metrics(reference, evaluated, scores, horizon):
    y = evaluated
    out = {"n": len(y), "events": int(y["event"].sum()),
           "c_index": _c(y, scores), "auc_horizon_months": float(horizon),
           "time_auc": None}
    try:
        auc, _ = cumulative_dynamic_auc(reference, y, np.asarray(scores, dtype=float),
                                        np.asarray([float(horizon)]))
        out["time_auc"] = float(auc[0])
    except ValueError:
        pass
    return out


def bootstrap_external(reference, target, risk, horizon, seed, n=300):
    rng = np.random.default_rng(seed)
    vals, aucs = [], []
    for _ in range(n):
        ix = rng.integers(0, len(target), size=len(target))
        if target["event"][ix].sum() < 2 or np.std(risk[ix]) < 1e-10:
            continue
        out = metrics(reference, target[ix], risk[ix], horizon)
        if out["c_index"] is not None:
            vals.append(out["c_index"])
        if out["time_auc"] is not None:
            aucs.append(out["time_auc"])
    return {"bootstrap_replicates": n,
            "c_index_95_percentile": np.percentile(vals, [2.5, 97.5]).tolist()
            if len(vals) >= n / 2 else None,
            "auc_95_percentile": np.percentile(aucs, [2.5, 97.5]).tolist()
            if len(aucs) >= n / 2 else None}


def compare_external_scores(reference, target, ours: pd.DataFrame,
                            baseline_path: Path, horizon: float, seed: int):
    """Strictly paired comparison with externally frozen phipsurv scores."""
    old = pd.read_csv(baseline_path, dtype={"sample_id": str})
    if not {"sample_id", "score"}.issubset(old.columns) or old.sample_id.duplicated().any():
        raise ValueError("Reference predictions need unique sample_id and score columns")
    old = old.set_index("sample_id")
    if set(old.index) != set(ours.index):
        raise ValueError("Reference predictions must cover exactly the external patient IDs")
    before = pd.to_numeric(old.loc[ours.index, "score"], errors="coerce").to_numpy()
    after = ours.score.to_numpy(dtype=float)
    if not np.isfinite(before).all():
        raise ValueError("Reference predictions contain non-finite scores")
    new = metrics(reference, target, after, horizon)
    prior = metrics(reference, target, before, horizon)
    rng = np.random.default_rng(seed)
    delta_c, delta_auc = [], []
    for _ in range(300):
        ix = rng.integers(0, len(target), size=len(target))
        current = metrics(reference, target[ix], after[ix], horizon)
        previous = metrics(reference, target[ix], before[ix], horizon)
        if current["c_index"] is not None and previous["c_index"] is not None:
            delta_c.append(current["c_index"] - previous["c_index"])
        if current["time_auc"] is not None and previous["time_auc"] is not None:
            delta_auc.append(current["time_auc"] - previous["time_auc"])
    return {"new": new, "phipsurv": prior,
            "delta_c_new_minus_phipsurv": new["c_index"] - prior["c_index"]
            if new["c_index"] is not None and prior["c_index"] is not None else None,
            "delta_auc_new_minus_phipsurv": new["time_auc"] - prior["time_auc"]
            if new["time_auc"] is not None and prior["time_auc"] is not None else None,
            "delta_c_95_percentile": np.percentile(delta_c, [2.5, 97.5]).tolist()
            if len(delta_c) >= 150 else None,
            "delta_auc_95_percentile": np.percentile(delta_auc, [2.5, 97.5]).tolist()
            if len(delta_auc) >= 150 else None}


def _prediction_rows(pred: pd.DataFrame, meta: pd.DataFrame, model: str,
                     time_col: str, event_col: str, repeat: int | None = None,
                     fold: int | None = None):
    rows = pred.reset_index(names="sample_id")
    rows.insert(1, "model", model)
    rows["time_months"] = meta.loc[pred.index, time_col].to_numpy()
    rows["event"] = meta.loc[pred.index, event_col].to_numpy()
    if repeat is not None:
        rows.insert(0, "repeat", repeat)
        rows.insert(1, "fold", fold)
    return rows


def exploratory_adjustment(oof: pd.DataFrame, dev: pd.DataFrame,
                           settings: ScoreSettings, options: dict,
                           tcol: str, ecol: str, out: Path) -> dict:
    if not settings.clinical:
        return {"status": "no clinical variables configured"}
    peptide = oof.loc[oof.model.eq("peptide")].groupby("sample_id").score.mean()
    score = peptide.reindex(dev.index)
    cols = transform_clinical(dev, settings)
    categorical = options.get("adjustment_categorical", [])
    for column in categorical:
        if column not in dev:
            raise KeyError(f"Adjustment column {column} absent")
        cols = cols.join(pd.get_dummies(dev[column], prefix=column, drop_first=True,
                                        dtype=float))
    cols["score"] = (score - score.mean()) / score.std(ddof=1)
    cols["time"] = dev[tcol]
    cols["event"] = dev[ecol]
    cols = cols.dropna()
    if len(cols) < 10 or cols["event"].sum() <= len(cols.columns) - 2:
        return {"status": "too few complete events for exploratory adjustment"}
    cox = CoxPHFitter(penalizer=0.01).fit(cols, duration_col="time", event_col="event")
    cox.summary.loc[:, ["coef", "exp(coef)", "exp(coef) lower 95%",
                        "exp(coef) upper 95%", "p"]].to_csv(
                            out / "exploratory_oof_adjusted_cox.csv")
    return {"status": "descriptive; selection-aware confidence intervals not available",
            "complete_patients": len(cols), "events": int(cols.event.sum())}


def leave_group_out(x: pd.DataFrame, dev: pd.DataFrame, settings: ScoreSettings,
                    column: str, modes: tuple[str, ...], tcol: str, ecol: str,
                    out: Path) -> dict:
    """Train from scratch in other centres; keep each held-out centre untouched."""
    if column not in dev or dev[column].isna().any():
        raise ValueError(f"Group holdout column {column!r} absent or incomplete")
    groups = sorted(dev[column].unique(), key=str)
    if len(groups) < 2:
        raise ValueError("Group holdout requires at least two development groups")
    predictions, rows = [], []
    for i, held in enumerate(groups):
        train = dev.loc[dev[column].ne(held)]
        test = dev.loc[dev[column].eq(held)]
        train_y, test_y = outcome(train, tcol, ecol), outcome(test, tcol, ecol)
        if min(np.bincount(train_y["event"].astype(int), minlength=2)) < settings.inner_folds:
            raise ValueError(f"Too few events/censored patients to train without {held}")
        for mode in modes:
            fitted = fit_score(x.loc[train.index], train, settings, mode, tcol, ecol,
                               settings.seed + 50000 + i)
            pred = predict_score(fitted, x.loc[test.index], test)
            result = metrics(train_y, test_y, pred.score.to_numpy(), settings.horizon_months)
            rows.append({"held_out_group": str(held), "model": mode, **result})
            scored = _prediction_rows(pred, test, mode, tcol, ecol)
            scored.insert(0, "held_out_group", str(held))
            predictions.append(scored)
    pd.concat(predictions, ignore_index=True).to_csv(out / "group_heldout_scores.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "group_heldout_metrics.csv", index=False)
    return {"column": column, "results": rows}


def fit_run(cfg: Config, out_override: Path | None = None, repeats_override: int | None = None):
    options, settings = _score_options(cfg)
    if repeats_override is not None:
        settings = ScoreSettings(**{**asdict(settings), "repeats": repeats_override})
    required = ("time_column", "event_column", "train_filters", "validation_sets", "output_dir")
    if any(field not in options for field in required):
        raise ValueError(f"survival.score requires {required}")
    tcol, ecol = options["time_column"], options["event_column"]
    out = out_override or (cfg.config_file.parent / options["output_dir"])
    out = Path(out).expanduser().resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Result directory must be empty: {out}; choose a fresh --out path")
    x, meta, oligos = _input_data(cfg, settings)
    dev = _filter(meta, options["train_filters"])
    validations = {}
    for entry in options["validation_sets"]:
        name = entry["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Validation cohort name must be a simple filename: {name!r}")
        if name in validations:
            raise ValueError(f"Duplicate validation cohort name: {name!r}")
        validations[name] = _filter(meta, entry["filters"])
    references = options.get("reference_external_scores", {})
    if not isinstance(references, dict):
        raise ValueError("reference_external_scores must map cohort names to CSV paths")
    if set(references) - set(validations):
        raise ValueError("Reference predictions named for an unknown validation cohort")
    if any(dev.index.intersection(group.index).size for group in validations.values()):
        raise ValueError("Training and external cohorts overlap")
    if any(len(group.index.intersection(other.index)) for i, group in enumerate(validations.values())
           for other in list(validations.values())[i + 1:]):
        raise ValueError("External cohorts overlap")
    y_dev = outcome(dev, tcol, ecol)
    if min(np.bincount(y_dev["event"].astype(int))) < settings.outer_folds:
        raise ValueError("Fewer development events/censored observations than outer folds")
    modes = ("peptide", "clinical", "combined") if settings.clinical else ("peptide",)
    predictions, fold_metrics, coefficients = [], [], []
    for r in range(settings.repeats):
        cv = StratifiedKFold(settings.outer_folds, shuffle=True, random_state=settings.seed + r)
        for f, (train, test) in enumerate(cv.split(dev, y_dev["event"]), 1):
            train_meta, test_meta = dev.iloc[train], dev.iloc[test]
            xt, xv = x.loc[train_meta.index], x.loc[test_meta.index]
            yt, yv = outcome(train_meta, tcol, ecol), outcome(test_meta, tcol, ecol)
            for mode in modes:
                fitted = fit_score(xt, train_meta, settings, mode, tcol, ecol,
                                   settings.seed + (r + 1) * 101 + f)
                pred = predict_score(fitted, xv, test_meta)
                predictions.append(_prediction_rows(pred, test_meta, mode, tcol, ecol, r + 1, f))
                fold_metrics.append({"repeat": r + 1, "fold": f, "model": mode,
                                     **metrics(yt, yv, pred.score.to_numpy(),
                                               settings.horizon_months)})
                if mode == "peptide":
                    coefficients.append(fitted.peptide_beta)
        print(f"Completed {r+1}/{settings.repeats} outer repetitions", flush=True)
    oof = pd.concat(predictions, ignore_index=True)
    fold_table = pd.DataFrame(fold_metrics)
    out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out / "development_heldout_scores.csv", index=False)
    fold_table.to_csv(out / "development_fold_metrics.csv", index=False)
    stability, stable_weights = stability_table(coefficients, settings)
    if cfg.lib_metadata_input is not None:
        annotation = oligos.get_oligos_metadata_df()
        keys = [c for c in ("Description", "species", "genus", "family", "order") if c in annotation]
        stability = stability.join(annotation[keys], how="left")
    stability.to_csv(out / "peptide_stability.csv")
    summary = {"representation": settings.representation,
               "settings": asdict(settings),
               "development": {"n": len(dev), "events": int(y_dev["event"].sum()),
                               "input_peptides": int(x.shape[1])},
               "outer_cv": {}, "external": {}, "stable_features": stable_weights.index.tolist()}
    for mode in modes:
        vals = fold_table.loc[fold_table.model.eq(mode), "c_index"].dropna()
        aucs = fold_table.loc[fold_table.model.eq(mode), "time_auc"].dropna()
        summary["outer_cv"][mode] = {"mean_fold_c": float(vals.mean()),
                                     "sd_fold_c": float(vals.std(ddof=1)),
                                     "n_evaluable_folds": int(len(vals)),
                                     "mean_fold_auc_at_horizon": float(aucs.mean()) if len(aucs) else None,
                                     "n_evaluable_auc_folds": int(len(aucs))}
    summary["exploratory_adjustment"] = exploratory_adjustment(
        oof, dev, settings, options, tcol, ecol, out)
    if options.get("group_holdout_column"):
        summary["group_holdout"] = leave_group_out(
            x, dev, settings, options["group_holdout_column"], modes, tcol, ecol, out)
    final = {}
    for mode in modes:
        model = fit_score(x.loc[dev.index], dev, settings, mode, tcol, ecol,
                          settings.seed + 99991)
        final[mode] = model
        joblib.dump(model, out / f"model_{mode}.joblib")
        for cohort_name, cohort in validations.items():
            y_ext = outcome(cohort, tcol, ecol)
            summary["external"].setdefault(cohort_name, {})
            try:
                pred = predict_score(model, x.loc[cohort.index], cohort)
            except ValueError as exc:
                summary["external"][cohort_name][mode] = {"not_evaluable": str(exc)}
                continue
            scores = pred.score.to_numpy()
            result = metrics(y_dev, y_ext, scores, settings.horizon_months)
            result.update(bootstrap_external(y_dev, y_ext, scores,
                                             settings.horizon_months, settings.seed + 20))
            summary["external"][cohort_name][mode] = result
            if mode == "peptide" and cohort_name in references:
                path = Path(references[cohort_name]).expanduser()
                path = path if path.is_absolute() else cfg.config_file.parent / path
                summary["external"][cohort_name]["paired_phipsurv"] = compare_external_scores(
                    y_dev, y_ext, pred, path, settings.horizon_months, settings.seed + 11)
            _prediction_rows(pred, cohort, mode, tcol, ecol).to_csv(
                out / f"external_{cohort_name}_{mode}_scores.csv", index=False)
    if len(stable_weights):
        raw_dev = x.loc[dev.index, stable_weights.index].dot(stable_weights).to_numpy()
        mu, sd = raw_dev.mean(), raw_dev.std(ddof=1)
        if sd > 1e-10:
            scaled_dev = (raw_dev - mu) / sd
            med = float(np.median(scaled_dev))
            cutoff = med if 0 < np.count_nonzero(scaled_dev > med) < len(dev) else None
            stable_model = StabilityScore(settings, stable_weights.to_dict(),
                                          float(mu), float(sd), cutoff)
            joblib.dump(stable_model, out / "model_stability.joblib")
            summary["stability_score"] = {"weights": stable_weights.to_dict(),
                                           "train_mean": float(mu), "train_sd": float(sd),
                                           "train_cutoff": cutoff,
                                           "external": {}}
            for cohort_name, cohort in validations.items():
                pred = predict_score(stable_model, x.loc[cohort.index], cohort)
                y_ext = outcome(cohort, tcol, ecol)
                result = metrics(
                    y_dev, y_ext, pred.score.to_numpy(), settings.horizon_months)
                result.update(bootstrap_external(y_dev, y_ext, pred.score.to_numpy(),
                                                 settings.horizon_months, settings.seed + 22))
                summary["stability_score"]["external"][cohort_name] = result
                _prediction_rows(pred, cohort, "stability", tcol, ecol).to_csv(
                    out / f"external_{cohort_name}_stability_scores.csv", index=False)
    # Descriptive, conditional on a fitted score. Do not interpret group
    # differences as independent antigen association tests.
    dev_prediction = predict_score(final["peptide"], x.loc[dev.index], dev)
    selected = list(final["peptide"].peptide_features)
    descriptive = x.loc[dev.index, selected].groupby(dev_prediction.risk_group).mean().T
    descriptive.index.name = "peptide"
    descriptive.to_csv(out / "selected_features_by_development_risk_group.csv")
    from phipsurv.score.plots import render_plots

    render_plots(out, fold_table, stability, dev_prediction, dev,
                 validations, settings, tcol, ecol)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def predict_new(config_path: Path, model_path: Path, input_path: Path,
                out: Path, clinical_path: Path | None = None,
                input_mode: str | None = None):
    cfg = Config(config_path, data_input=str(input_path), data_input_mode=input_mode)
    model = joblib.load(model_path)  # Only load trusted models generated by phipsurv.
    raw = OligosHandler(cfg).get_oligos_df()
    if cfg.data_input_mode == "sample-files" and cfg.sample_file_value_column is None:
        # A peptide absent from every per-patient enrichment list has a
        # measured enrichment-call value of zero, provided panel is unchanged.
        for feature in model.peptide_features:
            if feature not in raw:
                raw[feature] = 0
    x = transform_peptides(raw, model.settings)
    if clinical_path:
        meta = _read_table(clinical_path)
        if cfg.col_sample_name not in meta:
            raise KeyError(f"Missing sample column {cfg.col_sample_name}")
        meta = meta.set_index(cfg.col_sample_name, verify_integrity=True)
        meta.index = meta.index.astype(str)
        if not x.index.isin(meta.index).all():
            raise ValueError("Some prediction samples lack clinical rows")
        meta = meta.loc[x.index]
    else:
        meta = pd.DataFrame(index=x.index)
    pred = predict_score(model, x, meta)
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.reset_index(names="sample_id").to_csv(out, index=False)
    return pred
